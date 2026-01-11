import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from workload.common.config import FEATURE_NAMES, GLOBAL_FEATURE_RANGES, SCENE_NAMES
from workload.common.config import FeatureRange


class FeatureScaler:
    """Min-max scaler;可使用数据集动态范围或预设范围。"""

    def __init__(
        self,
        low: torch.Tensor = None,
        high: torch.Tensor = None,
        ranges: Dict[str, FeatureRange] = GLOBAL_FEATURE_RANGES,
    ):
        if low is None or high is None:
            lows = [ranges[name].low for name in FEATURE_NAMES]
            highs = [ranges[name].high for name in FEATURE_NAMES]
            self.low = torch.tensor(lows, dtype=torch.float32)
            self.range = torch.tensor([h - l for h, l in zip(highs, lows)], dtype=torch.float32)
        else:
            self.low = low.clone().float()
            self.range = (high.float() - low.float()).clamp(min=1e-6)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        scaled = (values - self.low) / self.range
        return torch.clamp(scaled, 0.0, 1.0)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.range + self.low


@dataclass
class SequenceExample:
    scene: str
    features: torch.Tensor  # [T, 7], raw
    outputs: torch.Tensor  # [T, 2], raw power/fps from CSV
    source: Path


@dataclass
class WindowSample:
    window: torch.Tensor  # [window, 7], normalized + padded on the left
    scene_idx: int
    latest_raw_features: torch.Tensor  # [7], raw values at window end
    target_power_fps: torch.Tensor  # [2], raw targets at window end
    source: Path
    step_index: int


def read_csv_file(path: Path) -> SequenceExample:
    with path.open("r") as f:
        reader = csv.DictReader(f)
        feature_rows: List[List[float]] = []
        output_rows: List[List[float]] = []
        for line in reader:
            feature_rows.append([float(line[name]) for name in FEATURE_NAMES])
            output_rows.append([float(line["power"]), float(line["fps"])])

    features = torch.tensor(feature_rows, dtype=torch.float32)
    outputs = torch.tensor(output_rows, dtype=torch.float32)
    return SequenceExample(scene=path.parent.name, features=features, outputs=outputs, source=path)


def load_sequences(root: Path) -> List[SequenceExample]:
    root = Path(root)
    if not root.exists():
        return []
    sequences: List[SequenceExample] = []
    for scene_dir in sorted(root.iterdir()):
        if not scene_dir.is_dir():
            continue
        for csv_path in sorted(scene_dir.glob("*.csv")):
            sequences.append(read_csv_file(csv_path))
    return sequences


def split_sequences(
    sequences: List[SequenceExample],
    train_ratio: float = 0.8,
    seed: int = 0,
) -> Tuple[List[SequenceExample], List[SequenceExample]]:
    """Split by sequence (CSV) to avoid leakage across scenes."""
    import random

    rng = random.Random(seed)
    train, test = [], []
    by_scene: Dict[str, List[SequenceExample]] = {}
    for seq in sequences:
        by_scene.setdefault(seq.scene, []).append(seq)

    for items in by_scene.values():
        rng.shuffle(items)
        split = int(len(items) * train_ratio)
        train.extend(items[:split])
        test.extend(items[split:])

    return train, test


def build_scene_index() -> Dict[str, int]:
    return {scene: idx for idx, scene in enumerate(SCENE_NAMES)}


def compute_feature_bounds(sequences: List[SequenceExample]) -> Tuple[torch.Tensor, torch.Tensor]:
    """根据真实数据动态计算各特征的 min/max（跨场景统一）。"""
    if len(sequences) == 0:
        lows = torch.tensor([GLOBAL_FEATURE_RANGES[n].low for n in FEATURE_NAMES], dtype=torch.float32)
        highs = torch.tensor([GLOBAL_FEATURE_RANGES[n].high for n in FEATURE_NAMES], dtype=torch.float32)
        return lows, highs
    all_feats = torch.cat([seq.features for seq in sequences], dim=0)  # [total_T, 7]
    low = all_feats.min(dim=0).values
    high = all_feats.max(dim=0).values
    # 防止极端情况 high==low
    adjust = (high - low).clamp(min=1e-6)
    high = low + adjust
    return low, high


def slice_windows(
    sequences: List[SequenceExample],
    window_size: int,
    scaler: FeatureScaler,
) -> List[WindowSample]:
    """Create left-padded sliding windows for every time step in every sequence."""
    scene_to_idx = build_scene_index()
    samples: List[WindowSample] = []

    for seq in sequences:
        if seq.scene not in scene_to_idx:
            continue
        scene_idx = scene_to_idx[seq.scene]
        num_steps = seq.features.size(0)

        for t in range(num_steps):
            start = max(0, t - window_size + 1)
            window_raw = seq.features[start : t + 1]
            window_norm = scaler.normalize(window_raw)
            pad_len = window_size - window_norm.size(0)
            if pad_len > 0:
                pad = torch.zeros((pad_len, window_norm.size(1)), dtype=torch.float32)
                window_norm = torch.cat([pad, window_norm], dim=0)

            samples.append(
                WindowSample(
                    window=window_norm,
                    scene_idx=scene_idx,
                    latest_raw_features=seq.features[t],
                    target_power_fps=seq.outputs[t],
                    source=seq.source,
                    step_index=t,
                )
            )

    return samples


class WorkloadDataset(Dataset):
    """Dataset over padded windows; keeps scene labels and raw targets."""

    def __init__(self, samples: List[WindowSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        return s.window, s.scene_idx, s.latest_raw_features, s.target_power_fps
