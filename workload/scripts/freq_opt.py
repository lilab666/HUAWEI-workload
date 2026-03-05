import argparse
import csv
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch import nn

from workload.common.config import (
    BO_EI_XI,
    BO_UCB_KAPPA,
    DEFAULT_BO_ACQUISITION,
    DEFAULT_BO_SURROGATE,
    DEFAULT_ENCODER,
    DEFAULT_FREQ_OPT_METHOD,
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    FREQ_OPT_FPS_MARGIN,
    FREQ_OPT_INIT_POINTS,
    FREQ_OPT_LEVEL_BINS,
    FREQ_OPT_MAX_EVALS,
    FREQ_OPT_PENALTY_LAMBDA,
    NUM_SCENES,
    SCENE_NAMES,
)
from workload.data.generator import generate_dataset
from workload.data.loader import FeatureScaler, compute_feature_bounds, load_sequences
from workload.encoders import LSTMEncoder, VRNNEncoder
from workload.formulas import get_scene_formula
from workload.matchers.kmeans import KMeansMatcher
from workload.optimizer import (
    BayesOptConfig,
    BayesianDiscreteOptimizer,
    FrequencyObjective,
    build_acquisition,
    build_candidate_grid,
    build_frequency_levels,
    build_scene_reference_feature,
    build_surrogate,
)
from workload.train.checkpoint import load_kmeans_state, load_model_ckpt


def parse_args():
    parser = argparse.ArgumentParser(description="Frequency-group optimization under FPS constraint.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--scene", type=str, default="", help="optional pre-matched scene, e.g. scene1")
    parser.add_argument("--min-fps", type=float, default=60.0)
    parser.add_argument("--sample-csv", type=str, default="", help="used when scene is not provided")
    parser.add_argument("--context-source", type=str, default="scene_stat", choices=["scene_stat", "sample_last"])
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--encoder-type", type=str, default=DEFAULT_ENCODER, choices=["vrnn", "lstm"])
    parser.add_argument("--matcher-type", type=str, default="kmeans", choices=["kmeans"])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--method", type=str, default=DEFAULT_FREQ_OPT_METHOD, choices=["bayes", "grid"])
    parser.add_argument("--surrogate", type=str, default=DEFAULT_BO_SURROGATE, choices=["gp_rbf"])
    parser.add_argument("--acquisition", type=str, default=DEFAULT_BO_ACQUISITION, choices=["ei", "ucb"])
    parser.add_argument("--bo-max-evals", type=int, default=FREQ_OPT_MAX_EVALS)
    parser.add_argument("--bo-init-points", type=int, default=FREQ_OPT_INIT_POINTS)
    parser.add_argument("--bo-ei-xi", type=float, default=BO_EI_XI)
    parser.add_argument("--bo-ucb-kappa", type=float, default=BO_UCB_KAPPA)
    parser.add_argument("--freq-bins", type=int, default=FREQ_OPT_LEVEL_BINS)
    parser.add_argument("--fps-margin", type=float, default=FREQ_OPT_FPS_MARGIN)
    parser.add_argument("--penalty-lambda", type=float, default=FREQ_OPT_PENALTY_LAMBDA)
    parser.add_argument("--top-k", type=int, default=5)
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


def _grid_search(candidates: torch.Tensor, objective: FrequencyObjective):
    best = None
    history = []
    for idx in range(candidates.size(0)):
        out = objective(candidates[idx])
        rec = {
            "index": idx,
            "cpu_freq": float(candidates[idx, 0].item()),
            "gpu_freq": float(candidates[idx, 1].item()),
            "ddr_freq": float(candidates[idx, 2].item()),
            "objective": out.objective,
            "power": out.power,
            "fps": out.fps,
            "feasible": out.feasible,
            "constraint_violation": out.constraint_violation,
        }
        history.append(rec)
        if best is None:
            best = rec
            continue
        if out.feasible and not best["feasible"]:
            best = rec
            continue
        if out.feasible and best["feasible"] and out.power < best["power"]:
            best = rec
            continue
        if not out.feasible and not best["feasible"]:
            if out.constraint_violation < best["constraint_violation"]:
                best = rec
    return best, history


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

    sample_path = None
    true_scene = "unknown"
    sample_last_feature = None

    if args.scene:
        if args.scene not in SCENE_NAMES:
            raise ValueError(f"Invalid scene={args.scene}, expected one of {SCENE_NAMES}")
        scene = args.scene
        print(f"[Scene] Using user provided scene: {scene}")
    else:
        sample_csv = Path(args.sample_csv) if args.sample_csv else None
        if sample_csv is not None and not sample_csv.exists():
            print(f"[Info] sample_csv {sample_csv} not found, fallback to first CSV in {data_root}")
            sample_csv = None
        scene, sample_path, true_scene, sample_last_feature = _infer_scene_from_sample(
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
        print(f"[Scene] Matched by checkpoint: pred={scene}, true={true_scene}, sample={sample_path}")

    base_feature = build_scene_reference_feature(sequences, scene)
    if args.context_source == "sample_last" and sample_last_feature is not None:
        base_feature = sample_last_feature
        print("[Context] Using sample last-row features as optimization context.")
    else:
        print("[Context] Using scene statistics (median feature vector) as optimization context.")

    formula = get_scene_formula(scene)
    objective = FrequencyObjective(
        formula=formula,
        reference_feature=base_feature,
        min_fps=args.min_fps,
        fps_margin=args.fps_margin,
        penalty_lambda=args.penalty_lambda,
    )

    levels = build_frequency_levels(sequences, scene=scene, bins=args.freq_bins)
    candidates = build_candidate_grid(levels)
    print(
        f"[SearchSpace] cpu={levels.cpu_freq.numel()} x "
        f"gpu={levels.gpu_freq.numel()} x ddr={levels.ddr_freq.numel()} "
        f"=> {candidates.size(0)} candidates"
    )

    if args.method == "grid":
        best, history = _grid_search(candidates, objective)
        top_records = sorted(
            history,
            key=lambda rec: (
                0 if rec["feasible"] else 1,
                rec["power"] if rec["feasible"] else rec["constraint_violation"],
            ),
        )[: max(1, args.top_k)]
        print("[Optimizer] method=grid")
        print(
            f"[Best] cpu={best['cpu_freq']:.6f}, gpu={best['gpu_freq']:.6f}, ddr={best['ddr_freq']:.6f}, "
            f"fps={best['fps']:.4f}, power={best['power']:.4f}, feasible={best['feasible']}"
        )
    else:
        surrogate = build_surrogate(args.surrogate)
        acquisition = build_acquisition(
            args.acquisition,
            ei_xi=args.bo_ei_xi,
            ucb_kappa=args.bo_ucb_kappa,
        )
        bo = BayesianDiscreteOptimizer(
            surrogate=surrogate,
            acquisition=acquisition,
            config=BayesOptConfig(
                max_evals=args.bo_max_evals,
                init_points=args.bo_init_points,
                seed=args.seed,
            ),
        )
        result = bo.optimize(candidates, objective)
        best = result.best_feasible
        top_records = sorted(
            result.history,
            key=lambda rec: (
                0 if rec.feasible else 1,
                rec.power if rec.feasible else rec.constraint_violation,
            ),
        )[: max(1, args.top_k)]

        print(
            f"[Optimizer] method=bayes, surrogate={args.surrogate}, acquisition={args.acquisition}, "
            f"evals={len(result.history)}"
        )
        print(
            f"[Best] cpu={best.cpu_freq:.6f}, gpu={best.gpu_freq:.6f}, ddr={best.ddr_freq:.6f}, "
            f"fps={best.fps:.4f}, power={best.power:.4f}, feasible={best.feasible}"
        )

    print(f"[Top-{max(1, args.top_k)}]")
    for i, rec in enumerate(top_records, 1):
        if args.method == "grid":
            print(
                f"  {i:02d}. cpu={rec['cpu_freq']:.6f}, gpu={rec['gpu_freq']:.6f}, ddr={rec['ddr_freq']:.6f}, "
                f"fps={rec['fps']:.4f}, power={rec['power']:.4f}, feasible={rec['feasible']}"
            )
        else:
            print(
                f"  {i:02d}. cpu={rec.cpu_freq:.6f}, gpu={rec.gpu_freq:.6f}, ddr={rec.ddr_freq:.6f}, "
                f"fps={rec.fps:.4f}, power={rec.power:.4f}, feasible={rec.feasible}"
            )


if __name__ == "__main__":
    main()

