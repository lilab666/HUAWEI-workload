from abc import ABC, abstractmethod

import torch
from torch import nn


class VectorEncoder(nn.Module, ABC):
    """Common interface for turning a windowed sequence into an embedding."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        ...

    @abstractmethod
    def forward(self, windows: torch.Tensor):
        """
        windows: [B, T, F] normalized features
        returns at least:
            embeddings: [B, embedding_dim]
        Implementations may also return auxiliary losses.
        """
        ...
