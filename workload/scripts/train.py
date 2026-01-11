import argparse
import random
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.utils.data import DataLoader

from workload.common.config import (
    DEFAULT_LOSS,
    DEFAULT_MATCHER,
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    NUM_SCENES,
    SCENE_NAMES,
    KMEANS_ALT_ENABLE,
    KMEANS_ALT_PERIOD,
    SUPCON_LAMBDA,
    SUPCON_TEMPERATURE,
)
from workload.data.generator import generate_dataset
from workload.data.loader import (
    FeatureScaler,
    WorkloadDataset,
    compute_feature_bounds,
    load_sequences,
    slice_windows,
)
from workload.encoders import LSTMEncoder, VRNNEncoder
from workload.formulas import get_scene_formula
from workload.matchers import BruteForceMatcher, CentroidMatcher, KMeansMatcher
from workload.train.trainer import TrainingConfig, collect_embeddings, train_encoder
from workload.train.checkpoint import save_kmeans


def parse_args():
    parser = argparse.ArgumentParser(description="Huawei workload power/fps demo")
    parser.add_argument("--data-dir", type=str, default="data", help="root folder of CSVs")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--recon-weight", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encoder-type", type=str, default="vrnn", choices=["vrnn", "lstm"])
    parser.add_argument(
        "--matcher-type",
        type=str,
        default=DEFAULT_MATCHER,
        choices=["brute_force", "centroid", "kmeans"],
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default=DEFAULT_LOSS,
        choices=["ce", "supcon", "hybrid"],
    )
    parser.add_argument(
        "--supcon-temperature",
        type=float,
        default=SUPCON_TEMPERATURE,
    )
    parser.add_argument(
        "--supcon-weight",
        type=float,
        default=SUPCON_LAMBDA,
        help="weight for SupCon when loss-type=hybrid",
    )
    parser.add_argument(
        "--kmeans-alt",
        action="store_true",
        default=KMEANS_ALT_ENABLE,
        help="enable DeepCluster-style alternating KMeans pseudo labels (only for kmeans matcher)",
    )
    parser.add_argument(
        "--kmeans-alt-period",
        type=int,
        default=KMEANS_ALT_PERIOD,
        help="recompute KMeans pseudo labels every N epochs when --kmeans-alt is on",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="checkpoints",
        help="directory to save vrnn_last.pt / vrnn_best.pt / kmeans.pt",
    )
    return parser.parse_args()


def ensure_dataset(data_root: Path, seed: int) -> None:
    if not data_root.exists() or not any(data_root.rglob("*.csv")):
        generate_dataset(data_root, seed=seed, overwrite=False)


def evaluate_matchers(
    matchers: Dict[str, object],
    encoder: VRNNEncoder,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    encoder.eval()
    metrics: Dict[str, Dict[str, float]] = {
        name: {"correct": 0, "total": 0, "power_re": 0.0, "fps_re": 0.0}
        for name in matchers
    }

    with torch.no_grad():
        for windows, labels, raw_features, targets in loader:
            embeddings, _, _ = encoder(windows.to(device))
            for name, matcher in matchers.items():
                pred = matcher.predict(embeddings).cpu()
                metrics[name]["correct"] += (pred == labels).sum().item()
                metrics[name]["total"] += labels.size(0)

                predicted_outputs = []
                for idx, scene_idx in enumerate(pred.tolist()):
                    formula = get_scene_formula(SCENE_NAMES[scene_idx])
                    predicted_outputs.append(formula(raw_features[idx]).cpu())
                predicted_outputs = torch.stack(predicted_outputs, dim=0)
                diff = predicted_outputs - targets
                denom = targets.abs().clamp(min=1e-6)
                rel_err = diff.abs() / denom
                metrics[name]["power_re"] += torch.sum(rel_err[:, 0]).item()
                metrics[name]["fps_re"] += torch.sum(rel_err[:, 1]).item()

    results: Dict[str, Dict[str, float]] = {}
    for name, m in metrics.items():
        total = max(1, m["total"])
        results[name] = {
            "acc": m["correct"] / total,
            "power_mre": m["power_re"] / total,
            "fps_mre": m["fps_re"] / total,
        }
    return results


def print_metrics(tag: str, metrics: Dict[str, Dict[str, float]]) -> None:
    print(f"\n[{tag}] matcher metrics:")
    for name, m in metrics.items():
        print(
            f"  {name:12s} | acc={m['acc']*100:5.2f}% "
            f"| power_mre={m['power_mre']:.4f} | fps_mre={m['fps_mre']:.4f}"
        )


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(
        f"Encoder={args.encoder_type}, Matcher={args.matcher_type}, "
        f"Loss={args.loss_type}, KMeans-alt={'on' if args.kmeans_alt else 'off'}"
    )

    data_root = Path(args.data_dir)
    ensure_dataset(data_root, seed=args.seed)

    sequences = load_sequences(data_root)
    if not sequences:
        raise RuntimeError(f"No CSV files found under {data_root}.")

    # 按需求：训练集和测试集都使用完整数据集
    train_seq, test_seq = sequences, sequences
    low, high = compute_feature_bounds(sequences)
    scaler = FeatureScaler(low=low, high=high)
    train_samples = slice_windows(train_seq, args.window_size, scaler)
    test_samples = slice_windows(test_seq, args.window_size, scaler)

    train_dataset = WorkloadDataset(train_samples)
    test_dataset = WorkloadDataset(test_samples)

    enable_kmeans_alt = args.matcher_type == "kmeans" and args.kmeans_alt

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=not enable_kmeans_alt,
    )
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    if args.encoder_type == "vrnn":
        encoder = VRNNEncoder(
            x_dim=len(FEATURE_NAMES),
            z_dim=args.z_dim,
            h_dim=args.h_dim,
        ).to(device)
    else:
        encoder = LSTMEncoder(
            x_dim=len(FEATURE_NAMES),
            h_dim=args.h_dim,
        ).to(device)
    classifier = nn.Linear(encoder.embedding_dim, NUM_SCENES).to(device)

    train_cfg = TrainingConfig(
        num_epochs=args.epochs,
        lr=args.lr,
        recon_weight=args.recon_weight,
        kl_weight=args.kl_weight,
        loss_type=args.loss_type,
        supcon_temperature=args.supcon_temperature,
        supcon_weight=args.supcon_weight,
    )
    encoder, classifier = train_encoder(
        encoder,
        classifier,
        train_loader,
        device=device,
        config=train_cfg,
        train_eval_loader=train_eval_loader if enable_kmeans_alt else None,
        enable_kmeans_alt=enable_kmeans_alt,
        kmeans_alt_period=args.kmeans_alt_period,
        ckpt_dir=Path(args.ckpt_dir),
    )

    train_embeddings, train_labels = collect_embeddings(encoder, train_eval_loader, device)
    def _build_matcher(name: str):
        if name == "brute_force":
            return BruteForceMatcher().fit(train_embeddings, train_labels)
        if name == "centroid":
            return CentroidMatcher(NUM_SCENES).fit(train_embeddings, train_labels)
        if name == "kmeans":
            return KMeansMatcher(NUM_SCENES).fit(train_embeddings, train_labels)
        raise ValueError(f"Unsupported matcher {name}")

    matchers = {args.matcher_type: _build_matcher(args.matcher_type)}

    # persist matcher state for inference reuse (only meaningful for kmeans)
    if args.matcher_type == "kmeans":
        save_kmeans(matchers[args.matcher_type], Path(args.ckpt_dir))

    train_metrics = evaluate_matchers(matchers, encoder, train_eval_loader, device)
    test_metrics = evaluate_matchers(matchers, encoder, test_loader, device)

    print_metrics("Train", train_metrics)
    print_metrics("Test", test_metrics)

    # dump results
    result_dir = Path("result")
    result_dir.mkdir(parents=True, exist_ok=True)
    import json
    from datetime import datetime

    fname = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"enc-{args.encoder_type}_match-{args.matcher_type}_loss-{args.loss_type}_"
        f"win{args.window_size}_h{args.h_dim}_z{args.z_dim}.json"
    )
    payload = {
        "train": train_metrics,
        "test": test_metrics,
        "args": vars(args),
    }
    out_path = result_dir / fname
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Result] saved to {out_path}")


if __name__ == "__main__":
    main()
