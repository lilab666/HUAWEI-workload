from typing import Optional, Tuple

import torch

from workload.optimizer.base import SurrogateModel


class RbfGaussianProcessSurrogate(SurrogateModel):
    """
    Lightweight GP surrogate with RBF kernel.
    Suitable for low-dimensional discrete search after [0,1] normalization.
    """

    def __init__(
        self,
        length_scale: float = 0.35,
        signal_variance: float = 1.0,
        noise: float = 1e-4,
        jitter: float = 1e-6,
    ):
        self.length_scale = float(length_scale)
        self.signal_variance = float(signal_variance)
        self.noise = float(noise)
        self.jitter = float(jitter)

        self.x_train: Optional[torch.Tensor] = None
        self.l_factor: Optional[torch.Tensor] = None
        self.alpha: Optional[torch.Tensor] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def _kernel(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1_scaled = x1 / self.length_scale
        x2_scaled = x2 / self.length_scale
        sqdist = torch.cdist(x1_scaled, x2_scaled).pow(2)
        return self.signal_variance * torch.exp(-0.5 * sqdist)

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "RbfGaussianProcessSurrogate":
        if x.ndim != 2:
            raise ValueError(f"x must be [N, D], got shape={tuple(x.shape)}")
        if y.ndim != 1:
            raise ValueError(f"y must be [N], got shape={tuple(y.shape)}")
        if x.size(0) != y.size(0):
            raise ValueError("x and y must have same first dimension")

        x_train = x.detach().float().cpu()
        y_train = y.detach().float().cpu()

        self.y_mean = float(y_train.mean().item())
        self.y_std = float(y_train.std(unbiased=False).clamp(min=1e-6).item())
        y_norm = (y_train - self.y_mean) / self.y_std

        n = x_train.size(0)
        k_xx = self._kernel(x_train, x_train)
        eye = torch.eye(n, dtype=torch.float32)
        k_xx = k_xx + (self.noise + self.jitter) * eye

        l_factor = torch.linalg.cholesky(k_xx)
        alpha = torch.cholesky_solve(y_norm.unsqueeze(1), l_factor)

        self.x_train = x_train
        self.l_factor = l_factor
        self.alpha = alpha
        return self

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.x_train is None or self.l_factor is None or self.alpha is None:
            raise RuntimeError("Surrogate must be fitted before predict().")
        if x.ndim != 2:
            raise ValueError(f"x must be [M, D], got shape={tuple(x.shape)}")

        x_test = x.detach().float().cpu()
        k_xs = self._kernel(x_test, self.x_train)  # [M, N]
        mean_norm = torch.matmul(k_xs, self.alpha).squeeze(1)  # [M]

        v = torch.linalg.solve_triangular(
            self.l_factor,
            k_xs.t(),
            upper=False,
        )  # [N, M]
        k_ss_diag = torch.full((x_test.size(0),), self.signal_variance, dtype=torch.float32)
        var_norm = (k_ss_diag - torch.sum(v * v, dim=0)).clamp(min=1e-9)

        mean = mean_norm * self.y_std + self.y_mean
        std = torch.sqrt(var_norm) * self.y_std
        return mean, std

