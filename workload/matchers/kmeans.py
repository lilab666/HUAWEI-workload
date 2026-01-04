import torch

from workload.matchers.base import VectorMatcher


def _run_kmeans(
    embeddings: torch.Tensor,
    k: int,
    max_iter: int = 20,
    seed: int = 0,
) -> torch.Tensor:
    """Very small torch-based k-means for offline clustering."""
    rng = torch.Generator().manual_seed(seed)
    n = embeddings.size(0)
    k = max(1, min(k, n))
    perm = torch.randperm(n, generator=rng)[:k]
    centers = embeddings[perm].clone()

    for _ in range(max_iter):
        dists = torch.cdist(embeddings, centers)
        assign = torch.argmin(dists, dim=1)
        new_centers = []
        for c in range(k):
            mask = assign == c
            if mask.any():
                new_centers.append(embeddings[mask].mean(dim=0))
            else:
                new_centers.append(centers[c])
        new_centers = torch.stack(new_centers, dim=0)
        if torch.allclose(new_centers, centers, atol=1e-4):
            centers = new_centers
            break
        centers = new_centers
    return centers


class KMeansMatcher(VectorMatcher):
    """Cluster embeddings then classify by cluster majority scene."""

    def __init__(self, num_scenes: int, clusters_per_scene: int = 3, max_iter: int = 20):
        self.num_scenes = num_scenes
        self.k = num_scenes * clusters_per_scene
        self.max_iter = max_iter
        self.centers: torch.Tensor = torch.empty(0)
        self.cluster_labels: torch.Tensor = torch.empty(0, dtype=torch.long)

    def fit(self, embeddings: torch.Tensor, scene_indices: torch.Tensor):
        embeds = embeddings.detach().cpu()
        labels = scene_indices.detach().cpu()
        self.centers = _run_kmeans(embeds, k=self.k, max_iter=self.max_iter)
        actual_k = self.centers.size(0)

        # Assign majority scene to each cluster
        dists = torch.cdist(embeds, self.centers)
        assignments = torch.argmin(dists, dim=1)
        cluster_labels = torch.zeros(actual_k, dtype=torch.long)
        for c in range(actual_k):
            mask = assignments == c
            if mask.any():
                votes = labels[mask]
                counts = torch.bincount(votes, minlength=self.num_scenes)
                cluster_labels[c] = torch.argmax(counts)
            else:
                cluster_labels[c] = 0
        self.cluster_labels = cluster_labels
        return self

    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.centers.numel() == 0:
            raise RuntimeError("Matcher not fitted.")
        queries = embeddings.detach().cpu()
        dists = torch.cdist(queries, self.centers)
        cluster_idx = torch.argmin(dists, dim=1)
        return self.cluster_labels[cluster_idx]
