from abc import ABC, abstractmethod
from typing import Tuple

import torch


class SurrogateModel(ABC):
    @abstractmethod
    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "SurrogateModel":
        """Fit surrogate on x:[N, D], y:[N]."""

    @abstractmethod
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict mean/std on x:[M, D]."""


class AcquisitionFunction(ABC):
    @abstractmethod
    def score(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        best_value: torch.Tensor,
    ) -> torch.Tensor:
        """Return acquisition score; larger is better."""

