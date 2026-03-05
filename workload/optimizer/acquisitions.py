import math

import torch

from workload.optimizer.base import AcquisitionFunction


def _standard_normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z.pow(2)) / math.sqrt(2.0 * math.pi)


def _standard_normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


class ExpectedImprovement(AcquisitionFunction):
    """Expected Improvement for maximization of acquisition / minimization of objective."""

    def __init__(self, xi: float = 0.01, minimize: bool = True):
        self.xi = float(xi)
        self.minimize = bool(minimize)

    def score(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        best_value: torch.Tensor,
    ) -> torch.Tensor:
        sigma = std.clamp(min=1e-9)
        if self.minimize:
            improvement = best_value - mean - self.xi
        else:
            improvement = mean - best_value - self.xi
        z = improvement / sigma
        ei = improvement * _standard_normal_cdf(z) + sigma * _standard_normal_pdf(z)
        return torch.where(std > 1e-12, ei, torch.zeros_like(ei))


class UpperConfidenceBound(AcquisitionFunction):
    """UCB-style acquisition. For minimization, scores -LCB."""

    def __init__(self, kappa: float = 2.0, minimize: bool = True):
        self.kappa = float(kappa)
        self.minimize = bool(minimize)

    def score(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        best_value: torch.Tensor,
    ) -> torch.Tensor:
        del best_value
        if self.minimize:
            # maximize this score == minimize lower confidence bound
            return -(mean - self.kappa * std)
        return mean + self.kappa * std

