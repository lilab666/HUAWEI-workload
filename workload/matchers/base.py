from abc import ABC, abstractmethod

import torch


class VectorMatcher(ABC):
    @abstractmethod
    def fit(self, embeddings: torch.Tensor, scene_indices: torch.Tensor):
        """Store library/prototypes based on training embeddings."""

    @abstractmethod
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return predicted scene indices for each embedding."""
