import argparse
import csv
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch import nn

from workload.common.config import (
    DEFAULT_ENCODER,
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    FREQ_OPT_FAILURE_POWER,
    FREQ_OPT_LEVEL_BINS,
    NUM_SCENES,
    SCENE_NAMES,
)
from workload.data.generator import generate_dataset
from workload.data.loader import FeatureScaler, compute_feature_bounds, load_sequences
from workload.encoders import LSTMEncoder, VRNNEncoder
from workload.formulas import get_scene_formula
from workload.matchers.kmeans import KMeansMatcher
from workload.optimizer import online_optimization
from workload.optimizer.objective import build_scene_reference_feature
from workload.optimizer.search_space import build_candidate_grid, build_frequency_levels
from workload.train.checkpoint import load_kmeans_state, load_model_ckpt


def parse_args():
    parser = argparse.ArgumentParser(description="Build candidate table and run online_optimization().")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--scene", type=str, default="", help="optional pre-matched scene, e.g. scene1")
    parser.add_argument("--min-fps", type=float, default=60.0)
    parser.add_argument("--sample-csv", type=str, default="", help="used when scene is not provided")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--encoder-type", type=str, default=DEFAULT_ENCODER, choices=["vrnn", "lstm"])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _ensure_dataset(data_root: Path, seed: int) -> None:
    if not data_root.exists() or not any(data_root.rglob("*.csv")):
        print(f"[Info] No data found under {data_root}, generating synthetic data...")
        generate_dataset(data_root, seed=seed, overwrite=False)


def _read_csv_features(csv_path: Path) -> Tuple[List[List[float]], str]:
    rows: List[List[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line in reader:
            rows.append([float(line[name]) for name in FEATURE_NAMES])
    if not rows:
        raise ValueError(f"CSV has no rows: {csv_path}")
    true_scene = csv_path.parent.name if csv_path.parent.name in SCENE_NAMES else "unknown"
    return rows, true_scene


def _build_window(features: List[List[float]], window_size: int, scaler: FeatureScaler) -> torch.Tensor:
    seq = torch.tensor(features[-window_size:], dtype=torch.float32)
    seq = scaler.normalize(seq)
    pad_len = window_size - seq.size(0)
    if pad_len > 0:
        pad = torch.zeros((pad_len, seq.size(1)), dtype=torch.float32)
        seq = torch.cat([pad, seq], dim=0)
    return seq.unsqueeze(0)  # [1, T, 7]


def _load_encoder(
    encoder_type: str,
    ckpt_dir: Path,
    device: torch.device,
    z_dim: int,
    h_dim: int,
):
    if encoder_type == "vrnn":
        encoder = VRNNEncoder(x_dim=len(FEATURE_NAMES), z_dim=z_dim, h_dim=h_dim).to(device)
    else:
        encoder = LSTMEncoder(x_dim=len(FEATURE_NAMES), h_dim=h_dim).to(device)
    classifier = nn.Linear(encoder.embedding_dim, NUM_SCENES).to(device)

    best_path = ckpt_dir / "vrnn_best.pt"
    last_path = ckpt_dir / "vrnn_last.pt"
    if best_path.exists():
        load_model_ckpt(encoder, classifier, best_path, map_location=device)
    elif last_path.exists():
        load_model_ckpt(encoder, classifier, last_path, map_location=device)
    else:
        raise FileNotFoundError(f"No checkpoint found under {ckpt_dir}")

    encoder.eval()
    classifier.eval()
    return encoder


def _load_kmeans(ckpt_dir: Path) -> KMeansMatcher:
    state_path = ckpt_dir / "kmeans.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"KMeans state not found: {state_path}")
    state = load_kmeans_state(state_path)
    matcher = KMeansMatcher(NUM_SCENES)
    matcher.centers = state["centers"]
    matcher.cluster_labels = state.get("cluster_labels")
    return matcher


def _infer_scene_from_sample(
    sample_csv: Optional[Path],
    data_root: Path,
    sequences,
    ckpt_dir: Path,
    device: torch.device,
    encoder_type: str,
    z_dim: int,
    h_dim: int,
    window_size: int,
) -> Tuple[str, Path, str, torch.Tensor]:
    if sample_csv is not None:
        path = sample_csv
    else:
        path = next(data_root.rglob("*.csv"))
    if not path.exists():
        raise FileNotFoundError(f"sample csv not found: {path}")

    features, true_scene = _read_csv_features(path)
    low, high = compute_feature_bounds(sequences)
    scaler = FeatureScaler(low=low, high=high)
    window = _build_window(features, window_size=window_size, scaler=scaler).to(device)

    encoder = _load_encoder(encoder_type, ckpt_dir, device, z_dim, h_dim)
    matcher = _load_kmeans(ckpt_dir)

    with torch.no_grad():
        emb, _, _ = encoder(window)
    pred_scene = SCENE_NAMES[int(matcher.predict(emb).item())]
    last_feature = torch.tensor(features[-1], dtype=torch.float32)
    return pred_scene, path, true_scene, last_feature


def _resolve_scene_and_context(
    args,
    data_root: Path,
    ckpt_dir: Path,
    sequences,
    device: torch.device,
) -> Tuple[str, Optional[Path], str, torch.Tensor]:
    if args.scene:
        if args.scene not in SCENE_NAMES:
            raise ValueError(f"Invalid scene={args.scene}, expected one of {SCENE_NAMES}")
        scene = args.scene
        context_feature = build_scene_reference_feature(sequences, scene)
        return scene, None, "unknown", context_feature

    sample_csv = Path(args.sample_csv) if args.sample_csv else None
    if sample_csv is not None and not sample_csv.exists():
        print(f"[Info] sample_csv {sample_csv} not found, fallback to first CSV in {data_root}")
        sample_csv = None
    return _infer_scene_from_sample(
        sample_csv=sample_csv,
        data_root=data_root,
        sequences=sequences,
        ckpt_dir=ckpt_dir,
        device=device,
        encoder_type=args.encoder_type,
        z_dim=args.z_dim,
        h_dim=args.h_dim,
        window_size=args.window_size,
    )


def _build_candidate_table(scene: str, reference_feature: torch.Tensor, sequences) -> pd.DataFrame:
    formula = get_scene_formula(scene)
    levels = build_frequency_levels(sequences, scene=scene, bins=FREQ_OPT_LEVEL_BINS)
    candidates = build_candidate_grid(levels)

    rows = []
    for idx in range(candidates.size(0)):
        features = reference_feature.clone().float()
        features[:3] = candidates[idx]
        power_fps = formula(features)
        rows.append(
            {
                "f_cpu": float(candidates[idx, 0].item()),
                "f_gpu": float(candidates[idx, 1].item()),
                "f_ddr": float(candidates[idx, 2].item()),
                "fps": float(power_fps[1].item()),
                "power": float(power_fps[0].item()),
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    _ensure_dataset(data_root, seed=args.seed)

    sequences = load_sequences(data_root)
    if not sequences:
        raise RuntimeError(f"No CSV found under {data_root}.")

    scene, sample_path, true_scene, reference_feature = _resolve_scene_and_context(
        args=args,
        data_root=data_root,
        ckpt_dir=ckpt_dir,
        sequences=sequences,
        device=device,
    )
    if sample_path is None:
        print(f"[Scene] Using user provided scene: {scene}")
    else:
        print(f"[Scene] Matched by checkpoint: pred={scene}, true={true_scene}, sample={sample_path}")

    candidate_table = _build_candidate_table(scene, reference_feature, sequences)

    result = online_optimization(args.min_fps, candidate_table)
    print(
        f"[Best] scene={scene}, cpu={float(result['f_cpu']):.6f}, gpu={float(result['f_gpu']):.6f}, "
        f"ddr={float(result['f_ddr']):.6f}, fps={float(result['fps']):.4f}, "
        f"power={float(result['power']):.4f}"
    )
    if abs(float(result["power"]) - FREQ_OPT_FAILURE_POWER) < 1e-8:
        print("[Result] search failed.")


if __name__ == "__main__":
    main()
