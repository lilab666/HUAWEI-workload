from dataclasses import dataclass, field
from typing import List, Optional

import torch

from workload.optimizer.base import AcquisitionFunction, SurrogateModel
from workload.optimizer.objective import FrequencyEvaluation


@dataclass
class BayesOptConfig:
    max_evals: int = 40
    init_points: int = 10
    seed: int = 0


@dataclass(frozen=True)
class BayesOptRecord:
    index: int
    cpu_freq: float
    gpu_freq: float
    ddr_freq: float
    objective: float
    power: float
    fps: float
    feasible: bool
    constraint_violation: float


@dataclass
class BayesOptResult:
    best_record: BayesOptRecord
    best_feasible: BayesOptRecord
    history: List[BayesOptRecord] = field(default_factory=list)


class BayesianDiscreteOptimizer:
    """Bayesian optimization over a finite candidate set."""

    def __init__(
        self,
        surrogate: SurrogateModel,
        acquisition: AcquisitionFunction,
        config: BayesOptConfig,
    ):
        self.surrogate = surrogate
        self.acquisition = acquisition
        self.config = config
        self._rng = torch.Generator().manual_seed(config.seed)

    @staticmethod
    def _normalize(x: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        return (x - low) / (high - low).clamp(min=1e-9)

    def _initial_indices(self, candidates: torch.Tensor) -> List[int]:
        n = candidates.size(0)
        n_init = min(max(1, self.config.init_points), n)

        low = candidates.min(dim=0).values
        high = candidates.max(dim=0).values
        norm = self._normalize(candidates, low, high)

        picked: List[int] = []
        if n >= 1:
            picked.append(int(torch.argmin(norm.sum(dim=1)).item()))
        if n >= 2:
            picked.append(int(torch.argmax(norm.sum(dim=1)).item()))
        if n >= 3:
            mid = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)
            picked.append(int(torch.argmin(torch.sum(torch.abs(norm - mid), dim=1)).item()))

        seen = set(picked)
        for idx in torch.randperm(n, generator=self._rng).tolist():
            if idx in seen:
                continue
            picked.append(idx)
            seen.add(idx)
            if len(picked) >= n_init:
                break
        return picked[:n_init]

    @staticmethod
    def _to_record(index: int, freq: torch.Tensor, evaluation: FrequencyEvaluation) -> BayesOptRecord:
        return BayesOptRecord(
            index=index,
            cpu_freq=float(freq[0].item()),
            gpu_freq=float(freq[1].item()),
            ddr_freq=float(freq[2].item()),
            objective=float(evaluation.objective),
            power=float(evaluation.power),
            fps=float(evaluation.fps),
            feasible=bool(evaluation.feasible),
            constraint_violation=float(evaluation.constraint_violation),
        )

    def optimize(self, candidates: torch.Tensor, objective_fn) -> BayesOptResult:
        if candidates.ndim != 2 or candidates.size(1) != 3:
            raise ValueError("candidates must be [N, 3].")
        if candidates.size(0) == 0:
            raise ValueError("candidate set is empty.")

        candidates = candidates.detach().float().cpu()
        num_candidates = candidates.size(0)
        budget = min(max(1, int(self.config.max_evals)), num_candidates)

        low = candidates.min(dim=0).values
        high = candidates.max(dim=0).values

        evaluated = torch.zeros(num_candidates, dtype=torch.bool)
        history: List[BayesOptRecord] = []

        def evaluate_idx(idx: int) -> None:
            eval_out = objective_fn(candidates[idx])
            history.append(self._to_record(idx, candidates[idx], eval_out))
            evaluated[idx] = True

        for idx in self._initial_indices(candidates):
            if len(history) >= budget:
                break
            if not evaluated[idx]:
                evaluate_idx(idx)

        while len(history) < budget and (~evaluated).any():
            train_idx = torch.tensor([rec.index for rec in history], dtype=torch.long)
            x_train = self._normalize(candidates[train_idx], low, high)
            y_train = torch.tensor([rec.objective for rec in history], dtype=torch.float32)

            self.surrogate.fit(x_train, y_train)

            remain_idx = torch.arange(num_candidates, dtype=torch.long)[~evaluated]
            x_remain = self._normalize(candidates[remain_idx], low, high)
            mean, std = self.surrogate.predict(x_remain)
            best_value = y_train.min()
            scores = self.acquisition.score(mean=mean, std=std, best_value=best_value)

            next_rel_idx = int(torch.argmax(scores).item())
            next_idx = int(remain_idx[next_rel_idx].item())
            evaluate_idx(next_idx)

        best_record = min(history, key=lambda r: r.objective)
        feasible = [rec for rec in history if rec.feasible]
        if feasible:
            best_feasible = min(feasible, key=lambda r: r.power)
        else:
            best_feasible = min(history, key=lambda r: (r.constraint_violation, r.power))

        return BayesOptResult(
            best_record=best_record,
            best_feasible=best_feasible,
            history=history,
        )

