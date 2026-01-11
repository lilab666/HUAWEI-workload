import argparse
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.utils.data import DataLoader

from workload.common.config import (
    DEFAULT_MATCHER,
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    NUM_SCENES,
    SCENE_NAMES,
)
from workload.data.generator import generate_dataset
from workload.data.loader import FeatureScaler, WorkloadDataset, compute_feature_bounds, load_sequences, slice_windows
from workload.encoders import LSTMEncoder, VRNNEncoder
from workload.formulas import get_scene_formula
from workload.matchers import BruteForceMatcher, CentroidMatcher, KMeansMatcher
from workload.train.checkpoint import load_kmeans_state, load_model_ckpt, save_kmeans


def parse_args():
    parser = argparse.ArgumentParser(description="Inference-only runner (no training).")
    parser.add_argument("--data-dir", type=str, default="data", help="root folder of CSVs")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--encoder-type",
        type=str,
        default="vrnn",
        choices=["vrnn", "lstm"],
    )
    parser.add_argument(
        "--matcher-type",
        type=str,
        default=DEFAULT_MATCHER,
        choices=["brute_force", "centroid", "kmeans"],
    )
    parser.add_argument(
        "--save-matcher",
        action="store_true",
        default=True,
        help="save fitted matcher state (only applies to kmeans)",
    )
    parser.add_argument("--use-best", action="store_true", default=True, help="prefer vrnn_best.pt")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_model(ckpt_dir: Path, device: torch.device, z_dim: int, h_dim: int, encoder_type: str):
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
    matcher = KMeansMatcher(NUM_SCENES)
    state_path = ckpt_dir / "kmeans.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"KMeans state not found: {state_path}")
    state = load_kmeans_state(state_path)
    matcher.centers = state["centers"]
    matcher.cluster_labels = state.get("cluster_labels")
    return matcher


def ensure_data(data_root: Path, seed: int):
    if not data_root.exists() or not any(data_root.rglob("*.csv")):
        generate_dataset(data_root, seed=seed, overwrite=False)


def evaluate(
    matcher: KMeansMatcher,
    encoder: VRNNEncoder,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    encoder.eval()
    correct = 0
    total = 0
    power_re = 0.0
    fps_re = 0.0

    with torch.no_grad():
        for windows, labels, raw_features, targets in loader:
            embeddings, _, _ = encoder(windows.to(device))
            pred = matcher.predict(embeddings).cpu()
            correct += (pred == labels).sum().item()
            total += labels.size(0)

            predicted_outputs = []
            for idx, scene_idx in enumerate(pred.tolist()):
                formula = get_scene_formula(SCENE_NAMES[scene_idx])
                predicted_outputs.append(formula(raw_features[idx]).cpu())
            predicted_outputs = torch.stack(predicted_outputs, dim=0)
            diff = predicted_outputs - targets
            denom = targets.abs().clamp(min=1e-6)
            rel_err = diff.abs() / denom
            power_re += torch.sum(rel_err[:, 0]).item()
            fps_re += torch.sum(rel_err[:, 1]).item()

    total = max(1, total)
    return {
        "acc": correct / total,
        "power_mre": power_re / total,
        "fps_mre": fps_re / total,
    }


def embed_dataset(
    encoder: VRNNEncoder,
    loader: DataLoader,
    device: torch.device,
):
    encoder.eval()
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for windows, labels, _, _ in loader:
            embeddings, _, _ = encoder(windows.to(device))
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)
    return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)


def build_matcher(
    matcher_type: str,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    ckpt_dir: Path,
    save_state: bool = True,
) -> KMeansMatcher:
    if matcher_type == "brute_force":
        from workload.matchers import BruteForceMatcher

        return BruteForceMatcher().fit(embeddings, labels)
    if matcher_type == "centroid":
        from workload.matchers import CentroidMatcher

        return CentroidMatcher(NUM_SCENES).fit(embeddings, labels)
    if matcher_type == "kmeans":
        state_path = ckpt_dir / "kmeans.pt"
        try:
            return load_kmeans(ckpt_dir)
        except FileNotFoundError:
            matcher = KMeansMatcher(NUM_SCENES).fit(embeddings, labels)
            if save_state:
                save_kmeans(matcher, ckpt_dir)
            return matcher
    raise ValueError(f"Unsupported matcher_type {matcher_type}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Encoder={args.encoder_type}, Matcher={args.matcher_type}")

    data_root = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)

    ensure_data(data_root, seed=args.seed)
    sequences = load_sequences(data_root)
    if not sequences:
        raise RuntimeError(f"No CSV files found under {data_root}.")

    low, high = compute_feature_bounds(sequences)
    scaler = FeatureScaler(low=low, high=high)
    samples = slice_windows(sequences, args.window_size, scaler)
    dataset = WorkloadDataset(samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    encoder, classifier = load_model(ckpt_dir, device, args.z_dim, args.h_dim, args.encoder_type)
    embeddings, labels = embed_dataset(encoder, loader, device)
    matcher = build_matcher(args.matcher_type, embeddings, labels, ckpt_dir, save_state=args.save_matcher)

    metrics = evaluate(matcher, encoder, loader, device)
    print(
        f"[Eval] acc={metrics['acc']*100:.2f}%, "
        f"power_mre={metrics['power_mre']:.4f}, fps_mre={metrics['fps_mre']:.4f}"
    )


if __name__ == "__main__":
    main()
