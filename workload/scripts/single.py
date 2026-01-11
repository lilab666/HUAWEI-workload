import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import torch
from torch import nn

from workload.common.config import (
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    NUM_SCENES,
    SCENE_NAMES,
)
from workload.data.generator import generate_dataset
from workload.data.loader import FeatureScaler, compute_feature_bounds
from workload.encoders import LSTMEncoder, VRNNEncoder
from workload.formulas import get_scene_formula
from workload.matchers.kmeans import KMeansMatcher
from workload.train.checkpoint import load_kmeans_state, load_model_ckpt


def parse_args():
    parser = argparse.ArgumentParser(description="Single-sample inference (one window).")
    parser.add_argument("--data-dir", type=str, default="data", help="root folder of CSVs")
    parser.add_argument("--sample-csv", type=str, default="", help="CSV with 7 features + power,fps")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--encoder-type", type=str, default="vrnn", choices=["vrnn", "lstm"])
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--matcher-type", type=str, default="kmeans", choices=["kmeans"])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_sample(csv_path: Path) -> Tuple[List[List[float]], Tuple[float, float], str]:
    rows: List[List[float]] = []
    with csv_path.open("r") as f:
        reader = csv.DictReader(f)
        for line in reader:
            rows.append([float(line[name]) for name in FEATURE_NAMES] + [float(line["power"]), float(line["fps"])])
    if not rows:
        raise ValueError(f"No data rows in {csv_path}")
    # split features/targets
    features = [r[: len(FEATURE_NAMES)] for r in rows]
    target = rows[-1][-2], rows[-1][-1]
    scene = csv_path.parent.name if csv_path.parent.name in SCENE_NAMES else "unknown"
    return features, target, scene


def build_window(features: List[List[float]], window_size: int, scaler: FeatureScaler) -> torch.Tensor:
    # take recent window_size rows; left-pad zeros if不足
    feats = features[-window_size:]
    feat_tensor = torch.tensor(feats, dtype=torch.float32)
    feat_norm = scaler.normalize(feat_tensor)
    pad_len = window_size - feat_norm.size(0)
    if pad_len > 0:
        pad = torch.zeros((pad_len, feat_norm.size(1)), dtype=torch.float32)
        feat_norm = torch.cat([pad, feat_norm], dim=0)
    return feat_norm.unsqueeze(0)  # [1, T, F]


def load_model(encoder_type: str, ckpt_dir: Path, device: torch.device, z_dim: int, h_dim: int):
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
    return encoder, classifier


def load_kmeans(ckpt_dir: Path) -> KMeansMatcher:
    state_path = ckpt_dir / "kmeans.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"KMeans state not found: {state_path}")
    state = load_kmeans_state(state_path)
    matcher = KMeansMatcher(NUM_SCENES)
    matcher.centers = state["centers"]
    matcher.cluster_labels = state.get("cluster_labels")
    return matcher


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ckpt_dir = Path(args.ckpt_dir)

    # ensure data exists; if sample not指定或不存在则生成并取首个
    data_root = Path(args.data_dir)
    if not data_root.exists() or not any(data_root.rglob("*.csv")):
        print(f"[Info] No data found under {data_root}, generating synthetic dataset...")
        generate_dataset(data_root, seed=args.seed, overwrite=False)

    if args.sample_csv:
        sample_path = Path(args.sample_csv)
        if not sample_path.exists():
            print(f"[Info] sample_csv {sample_path} not found, fallback to first CSV under {data_root}")
            sample_path = next(data_root.rglob("*.csv"))
    else:
        sample_path = next(data_root.rglob("*.csv"))

    print(f"[Info] Using sample: {sample_path}")

    features, target, true_scene = read_sample(sample_path)
    # 动态根据所有序列计算统一 min/max
    sequences = []
    for csv_file in data_root.rglob("*.csv"):
        feats, _, scene = read_sample(csv_file)
        seq_tensor = torch.tensor(feats, dtype=torch.float32)
        sequences.append(
            type("SeqObj", (), {"features": seq_tensor, "scene": scene, "outputs": None, "source": csv_file})
        )
    low, high = compute_feature_bounds(sequences)
    scaler = FeatureScaler(low=low, high=high)
    window = build_window(features, args.window_size, scaler).to(device)

    encoder, _ = load_model(args.encoder_type, ckpt_dir, device, args.z_dim, args.h_dim)
    matcher = load_kmeans(ckpt_dir)

    with torch.no_grad():
        emb, _, _ = encoder(window)
    scene_idx = matcher.predict(emb).item()
    scene_name = SCENE_NAMES[scene_idx]
    formula = get_scene_formula(scene_name)
    pred_power, pred_fps = formula(torch.tensor(features[-1], dtype=torch.float32)).tolist()

    true_power, true_fps = target
    mre_power = abs(pred_power - true_power) / max(true_power, 1e-8)
    mre_fps = abs(pred_fps - true_fps) / max(true_fps, 1e-8)

    print(f"Predicted scene: {scene_name} (true: {true_scene})")
    print(f"Predicted power={pred_power:.4f}, fps={pred_fps:.4f}")
    print(f"True      power={true_power:.4f}, fps={true_fps:.4f}")
    print(f"MRE       power={mre_power:.4f}, fps={mre_fps:.4f}")


if __name__ == "__main__":
    main()
