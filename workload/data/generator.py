"""
Synthetic data generator for five workload scenes.

Each CSV row contains seven features followed by power/fps:
    cpu_freq, gpu_freq, ddr_freq, soc_temp, cache_hit, cpu_util, gpu_util, power, fps
Files are saved under data/{scene}/{idx}.csv.
"""

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from workload.common.config import FEATURE_NAMES, SCENE_FEATURE_RANGES, SCENE_NAMES
from workload.formulas import get_scene_formula


def _sample_initial_row(scene: str) -> List[float]:
    ranges = SCENE_FEATURE_RANGES[scene]
    values: List[float] = []
    for name in FEATURE_NAMES:
        fr = ranges[name]
        values.append(random.random() * (fr.high - fr.low) + fr.low)
    return values


def _sample_sequence(scene: str, length: int) -> List[List[float]]:
    """Generate a short, smooth sequence for one CSV file."""
    first = _sample_initial_row(scene)
    seq = [first]
    ranges = SCENE_FEATURE_RANGES[scene]

    for _ in range(1, length):
        prev = seq[-1]
        current: List[float] = []
        for idx, name in enumerate(FEATURE_NAMES):
            fr = ranges[name]
            drift = 0.05 * (fr.high - fr.low)
            val = prev[idx] + random.gauss(0.0, drift)
            current.append(max(fr.low, min(fr.high, val)))
        seq.append(current)
    return seq


def _append_outputs(scene: str, raw_features: Sequence[float]) -> List[float]:
    formula = get_scene_formula(scene)
    features_tensor = torch.tensor(raw_features, dtype=torch.float32)
    power_fps = formula(features_tensor).tolist()
    return list(raw_features) + [power_fps[0], power_fps[1]]


def _write_csv(path: Path, rows: List[List[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*FEATURE_NAMES, "power", "fps"])
        for row in rows:
            writer.writerow([f"{v:.6f}" for v in row])


def generate_dataset(
    root: Path = Path("data"),
    files_per_scene: int = 125,
    rows_per_file: int = 10,
    seed: int = 0,
    overwrite: bool = False,
) -> None:
    random.seed(seed)
    for scene in SCENE_NAMES:
        for idx in range(1, files_per_scene + 1):
            target = root / scene / f"{idx}.csv"
            if target.exists() and not overwrite:
                continue
            sequence = _sample_sequence(scene, rows_per_file)
            rows = [_append_outputs(scene, row) for row in sequence]
            _write_csv(target, rows)
    print(f"Synthetic dataset generated under: {root}")


if __name__ == "__main__":
    generate_dataset()
