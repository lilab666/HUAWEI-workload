from dataclasses import dataclass
from typing import List

import torch

from workload.common.config import FEATURE_NAMES, GLOBAL_FEATURE_RANGES
from workload.data.loader import SequenceExample
from workload.formulas.base import PowerFpsFormula


FREQ_FEATURES = ("cpu_freq", "gpu_freq", "ddr_freq")


@dataclass(frozen=True)
class FrequencyEvaluation:
    objective: float
    power: float
    fps: float
    feasible: bool
    constraint_violation: float
    features: torch.Tensor


def build_scene_reference_feature(sequences: List[SequenceExample], scene: str) -> torch.Tensor:
    """
    Build a representative [7] feature vector for a scene.
    Frequencies will be replaced during optimization.
    """
    selected = [seq.features for seq in sequences if seq.scene == scene]
    if not selected:
        selected = [seq.features for seq in sequences]

    if selected:
        merged = torch.cat(selected, dim=0)
        return merged.median(dim=0).values.float()

    # fallback: midpoint of configured global ranges
    mids = []
    for name in FEATURE_NAMES:
        rng = GLOBAL_FEATURE_RANGES[name]
        mids.append((rng.low + rng.high) * 0.5)
    return torch.tensor(mids, dtype=torch.float32)


@dataclass
class FrequencyObjective:
    formula: PowerFpsFormula
    reference_feature: torch.Tensor  # [7]
    min_fps: float
    fps_margin: float = 0.0
    penalty_lambda: float = 400.0

    def evaluate(self, freq_triplet: torch.Tensor) -> FrequencyEvaluation:
        base = self.reference_feature.detach().clone().float()
        if base.numel() != len(FEATURE_NAMES):
            raise ValueError("reference_feature must be [7].")
        if freq_triplet.numel() != 3:
            raise ValueError("freq_triplet must be [3].")

        base[0:3] = freq_triplet.float()
        power_fps = self.formula(base)
        power = float(power_fps[0].item())
        fps = float(power_fps[1].item())

        fps_target = float(self.min_fps + self.fps_margin)
        violation = max(0.0, fps_target - fps)
        objective = power + self.penalty_lambda * (violation ** 2)

        return FrequencyEvaluation(
            objective=float(objective),
            power=power,
            fps=fps,
            feasible=fps >= fps_target,
            constraint_violation=violation,
            features=base,
        )

    def __call__(self, freq_triplet: torch.Tensor) -> FrequencyEvaluation:
        return self.evaluate(freq_triplet)

