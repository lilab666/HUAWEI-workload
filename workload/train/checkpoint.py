import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_model_ckpt(
    encoder: nn.Module,
    classifier: nn.Module,
    ckpt_dir: Path,
    tag: str,
    epoch: int,
    metric: float,
) -> Path:
    _ensure_dir(ckpt_dir)
    ckpt_path = ckpt_dir / f"vrnn_{tag}.pt"
    state = {
        "epoch": epoch,
        "metric": metric,
        "encoder": encoder.state_dict(),
        "classifier": classifier.state_dict(),
    }
    torch.save(state, ckpt_path)
    print(f"[Checkpoint] Saved {tag} to {ckpt_path} (epoch={epoch}, metric={metric:.4f})")
    return ckpt_path


def load_model_ckpt(
    encoder: nn.Module,
    classifier: nn.Module,
    ckpt_path: Path,
    map_location: Optional[torch.device] = None,
) -> Tuple[int, Optional[float]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=map_location)
    encoder.load_state_dict(state["encoder"])
    classifier.load_state_dict(state["classifier"])
    epoch = state.get("epoch", 0)
    metric = state.get("metric")
    print(f"[Checkpoint] Loaded from {ckpt_path} (epoch={epoch}, metric={metric})")
    return epoch, metric


def save_kmeans(matcher, ckpt_dir: Path, tag: str = "kmeans") -> Optional[Path]:
    """Persist fitted KMeansMatcher centers/labels for inference reuse."""
    if matcher is None or not hasattr(matcher, "centers"):
        return None
    _ensure_dir(ckpt_dir)
    path = ckpt_dir / f"{tag}.pt"
    state = {
        "centers": matcher.centers,
        "cluster_labels": getattr(matcher, "cluster_labels", None),
    }
    torch.save(state, path)
    print(f"[Checkpoint] Saved KMeans state to {path}")
    return path


def load_kmeans_state(ckpt_path: Path):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"KMeans checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path)
    print(f"[Checkpoint] Loaded KMeans state from {ckpt_path}")
    return state
