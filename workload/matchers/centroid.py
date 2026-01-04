import torch

from workload.matchers.base import VectorMatcher


class CentroidMatcher(VectorMatcher):
    """Distance-to-centroid matcher; one prototype per scene."""

    def __init__(self, num_scenes: int):
        self.num_scenes = num_scenes
        self.centroids: torch.Tensor = torch.empty(0)

    def fit(self, embeddings: torch.Tensor, scene_indices: torch.Tensor):
        embeddings_cpu = embeddings.detach().cpu()
        labels_cpu = scene_indices.detach().cpu()
        centroids = []
        for scene in range(self.num_scenes):
            mask = labels_cpu == scene
            if mask.any():
                centroids.append(embeddings_cpu[mask].mean(dim=0))
            else:
                centroids.append(torch.zeros_like(embeddings_cpu[0]))
        self.centroids = torch.stack(centroids, dim=0)
        return self

    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.centroids.numel() == 0:
            raise RuntimeError("Matcher not fitted.")
        queries = embeddings.detach().cpu()
        dists = torch.cdist(queries, self.centroids)
        return torch.argmin(dists, dim=1)
