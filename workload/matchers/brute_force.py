import torch

from workload.matchers.base import VectorMatcher


class BruteForceMatcher(VectorMatcher):
    """1-NN over all stored embeddings."""

    def __init__(self):
        self.library: torch.Tensor = torch.empty(0)
        self.labels: torch.Tensor = torch.empty(0, dtype=torch.long)

    def fit(self, embeddings: torch.Tensor, scene_indices: torch.Tensor):
        self.library = embeddings.detach().cpu()
        self.labels = scene_indices.detach().cpu()
        return self

    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.library.numel() == 0:
            raise RuntimeError("Matcher not fitted.")
        queries = embeddings.detach().cpu()
        dists = torch.cdist(queries, self.library)
        idx = torch.argmin(dists, dim=1)
        return self.labels[idx]
