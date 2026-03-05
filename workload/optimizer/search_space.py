from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from workload.common.config import FEATURE_NAMES, GLOBAL_FEATURE_RANGES
from workload.data.loader import SequenceExample


FREQ_FEATURES: Tuple[str, str, str] = ("cpu_freq", "gpu_freq", "ddr_freq")


@dataclass(frozen=True)
class FrequencyLevels:
    cpu_freq: torch.Tensor
    gpu_freq: torch.Tensor
    ddr_freq: torch.Tensor


def _quantile_levels(
    values: torch.Tensor,
    bins: int,
    fallback_low: float,
    fallback_high: float,
) -> torch.Tensor:
    bins = max(2, int(bins))
    if values.numel() == 0:
        return torch.linspace(fallback_low, fallback_high, steps=bins)

    values = values.detach().float().cpu()
    unique = torch.unique(values).sort().values
    if unique.numel() <= bins:
        return unique

    q = torch.linspace(0.0, 1.0, steps=bins)
    quantized = torch.quantile(values, q)
    quantized = torch.round(quantized * 1e6) / 1e6
    quantized = torch.unique(quantized).sort().values
    if quantized.numel() < 2:
        return torch.linspace(float(values.min()), float(values.max()), steps=bins)
    return quantized


def build_frequency_levels(
    sequences: List[SequenceExample],
    scene: Optional[str],
    bins: int,
) -> FrequencyLevels:
    index_map = {name: FEATURE_NAMES.index(name) for name in FREQ_FEATURES}

    selected: List[torch.Tensor] = []
    for seq in sequences:
        if scene is not None and seq.scene != scene:
            continue
        selected.append(seq.features)

    if not selected:
        selected = [seq.features for seq in sequences]

    all_features = torch.cat(selected, dim=0) if selected else torch.empty((0, len(FEATURE_NAMES)))

    levels: Dict[str, torch.Tensor] = {}
    for name in FREQ_FEATURES:
        idx = index_map[name]
        levels[name] = _quantile_levels(
            all_features[:, idx] if all_features.numel() > 0 else torch.empty(0),
            bins=bins,
            fallback_low=GLOBAL_FEATURE_RANGES[name].low,
            fallback_high=GLOBAL_FEATURE_RANGES[name].high,
        )

    return FrequencyLevels(
        cpu_freq=levels["cpu_freq"],
        gpu_freq=levels["gpu_freq"],
        ddr_freq=levels["ddr_freq"],
    )


def build_candidate_grid(levels: FrequencyLevels) -> torch.Tensor:
    """Cartesian product over frequency levels: [N, 3]."""
    return torch.cartesian_prod(levels.cpu_freq, levels.gpu_freq, levels.ddr_freq).float()

