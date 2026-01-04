from abc import ABC, abstractmethod
from typing import Protocol

import torch


class PowerFpsFormula(ABC):
    """Abstract contract for computing (power, fps) from raw feature vectors."""

    @abstractmethod
    def compute(self, features: torch.Tensor) -> torch.Tensor:
        """
        features: [..., 7] ordered as
            [cpu_freq, gpu_freq, ddr_freq, soc_temp, cache_hit, cpu_util, gpu_util]
        returns: [..., 2] => [power, fps]
        """

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return self.compute(features)

