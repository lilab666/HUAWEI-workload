from workload.optimizer.acquisitions import ExpectedImprovement, UpperConfidenceBound
from workload.optimizer.base import AcquisitionFunction, SurrogateModel
from workload.optimizer.surrogates import RbfGaussianProcessSurrogate


def build_surrogate(name: str) -> SurrogateModel:
    key = name.lower().strip()
    if key in {"gp", "gp_rbf", "rbf_gp"}:
        return RbfGaussianProcessSurrogate()
    raise ValueError(f"Unsupported surrogate '{name}'.")


def build_acquisition(
    name: str,
    ei_xi: float = 0.01,
    ucb_kappa: float = 2.0,
) -> AcquisitionFunction:
    key = name.lower().strip()
    if key in {"ei", "expected_improvement"}:
        return ExpectedImprovement(xi=ei_xi, minimize=True)
    if key in {"ucb", "upper_confidence_bound"}:
        return UpperConfidenceBound(kappa=ucb_kappa, minimize=True)
    raise ValueError(f"Unsupported acquisition '{name}'.")

