from typing import Dict, Optional, Tuple

import pandas as pd
import torch

from workload.common.config import (
    BO_EI_XI,
    BO_UCB_KAPPA,
    DEFAULT_BO_ACQUISITION,
    DEFAULT_BO_SURROGATE,
    FREQ_OPT_FAILURE_POWER,
    FREQ_OPT_FPS_MARGIN,
    FREQ_OPT_INIT_POINTS,
    FREQ_OPT_MAX_EVALS,
    FREQ_OPT_PENALTY_LAMBDA,
)
from workload.optimizer.bayes import BayesOptConfig, BayesianDiscreteOptimizer
from workload.optimizer.factory import build_acquisition, build_surrogate
from workload.optimizer.objective import FrequencyEvaluation


ONLINE_OPT_COLUMNS = ["f_cpu", "f_gpu", "f_ddr", "fps", "power"]


def _triplet_key(freq_triplet: torch.Tensor) -> Tuple[float, float, float]:
    triplet = torch.as_tensor(freq_triplet, dtype=torch.float32).view(-1)
    if triplet.numel() != 3:
        raise ValueError("frequency candidate must be a 3-dim vector.")
    return tuple(round(float(v.item()), 8) for v in triplet)


def _validate_online_data(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    missing = [col for col in ONLINE_OPT_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"data is missing required columns: {missing}")
    if len(data) == 0:
        raise ValueError("data must contain at least one candidate row.")

    frame = data.loc[:, ONLINE_OPT_COLUMNS].copy()
    frame = frame.apply(pd.to_numeric, errors="raise")
    frame = frame.reset_index(drop=True)
    if frame[["f_cpu", "f_gpu", "f_ddr"]].duplicated().any():
        raise ValueError("data contains duplicated frequency triplets.")
    return frame


def _failure_power(frame: pd.DataFrame) -> float:
    del frame
    return FREQ_OPT_FAILURE_POWER


def _select_global_best_feasible(frame: pd.DataFrame, fps_require: float) -> Optional[pd.Series]:
    feasible = frame[frame["fps"] >= (fps_require + FREQ_OPT_FPS_MARGIN)]
    if len(feasible) == 0:
        return None
    best_idx = feasible["power"].astype(float).idxmin()
    return feasible.loc[best_idx]


def online_optimization(fps_require: float, data: pd.DataFrame) -> pd.Series:
    """
    Online Bayesian optimization over a discrete candidate table.

    Args:
        fps_require: minimum required FPS.
        data: candidate DataFrame with columns:
            f_cpu, f_gpu, f_ddr, fps, power

    Returns:
        pd.Series for the selected candidate row, with extra fields:
            feasible, constraint_violation, objective, num_candidates, num_evals
    """
    if fps_require <= 0:
        raise ValueError("fps_require must be > 0.")

    frame = _validate_online_data(data)
    candidates = torch.tensor(
        frame[["f_cpu", "f_gpu", "f_ddr"]].to_numpy(),
        dtype=torch.float32,
    )

    row_lookup: Dict[Tuple[float, float, float], pd.Series] = {}
    for _, row in frame.iterrows():
        key = _triplet_key(torch.tensor([row["f_cpu"], row["f_gpu"], row["f_ddr"]]))
        row_lookup[key] = row

    def objective_fn(freq_triplet: torch.Tensor) -> FrequencyEvaluation:
        key = _triplet_key(freq_triplet)
        if key not in row_lookup:
            raise KeyError(f"candidate {key} not found in input data.")

        row = row_lookup[key]
        fps = float(row["fps"])
        power = float(row["power"])
        violation = max(0.0, fps_require + FREQ_OPT_FPS_MARGIN - fps)
        objective = power + FREQ_OPT_PENALTY_LAMBDA * (violation ** 2)

        return FrequencyEvaluation(
            objective=float(objective),
            power=power,
            fps=fps,
            feasible=fps >= (fps_require + FREQ_OPT_FPS_MARGIN),
            constraint_violation=violation,
            features=torch.tensor(
                [row["f_cpu"], row["f_gpu"], row["f_ddr"], row["fps"], row["power"]],
                dtype=torch.float32,
            ),
        )

    optimizer = BayesianDiscreteOptimizer(
        surrogate=build_surrogate(DEFAULT_BO_SURROGATE),
        acquisition=build_acquisition(
            DEFAULT_BO_ACQUISITION,
            ei_xi=BO_EI_XI,
            ucb_kappa=BO_UCB_KAPPA,
        ),
        config=BayesOptConfig(
            max_evals=min(FREQ_OPT_MAX_EVALS, len(frame)),
            init_points=min(FREQ_OPT_INIT_POINTS, len(frame)),
            seed=0,
        ),
    )
    result = optimizer.optimize(candidates, objective_fn)
    best = result.best_feasible
    best_key = _triplet_key(torch.tensor([best.cpu_freq, best.gpu_freq, best.ddr_freq]))
    global_best = _select_global_best_feasible(frame, fps_require)

    selected = row_lookup[best_key].copy()
    output = selected.loc[ONLINE_OPT_COLUMNS].copy()

    search_failed = False
    if global_best is None:
        search_failed = True
    elif (not bool(best.feasible)) or (float(best.power) > float(global_best["power"]) + 1e-8):
        search_failed = True

    if search_failed:
        output["power"] = _failure_power(frame)

    return output
