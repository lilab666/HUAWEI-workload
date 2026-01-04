from dataclasses import dataclass
from typing import Dict

import torch

from workload.common.config import FEATURE_NAMES, SCENE_NAMES
from .base import PowerFpsFormula


@dataclass(frozen=True)
class SceneCoefficients:
    # Power coefficients
    power_cpu: float
    power_gpu: float
    power_ddr: float
    power_temp: float
    power_cache: float
    power_cpu_util: float
    power_gpu_util: float
    power_bias: float
    # FPS coefficients
    fps_cpu: float
    fps_gpu: float
    fps_bias: float
    fps_temp_penalty: float = 0.0


class SceneFormula(PowerFpsFormula):
    def __init__(self, coeff: SceneCoefficients):
        self.coeff = coeff

    def compute(self, features: torch.Tensor) -> torch.Tensor:
        feat = torch.as_tensor(features, dtype=torch.float32)
        cpu_freq, gpu_freq, ddr_freq, soc_temp, cache_hit, cpu_util, gpu_util = [
            feat[..., i] for i in range(len(FEATURE_NAMES))
        ]

        c = self.coeff
        cpu_util_clamped = torch.clamp(cpu_util, min=0.05)
        gpu_util_clamped = torch.clamp(gpu_util, min=0.05)

        power = (
            c.power_bias
            + c.power_cpu * cpu_freq.pow(3)
            + c.power_gpu * gpu_freq.pow(3)
            + c.power_ddr * ddr_freq.pow(3)
            + c.power_temp * soc_temp
            + c.power_cache * (1.0 - cache_hit)
            + c.power_cpu_util * cpu_util
            + c.power_gpu_util * gpu_util
        )

        fps_inv = (
            c.fps_bias
            + c.fps_cpu / (cpu_freq * cpu_util_clamped)
            + c.fps_gpu / (gpu_freq * gpu_util_clamped)
        )

        if c.fps_temp_penalty > 0:
            fps_inv = fps_inv + c.fps_temp_penalty * torch.relu((soc_temp - 65.0) / 10.0)

        fps = 1.0 / fps_inv

        power = torch.clamp(power, 0.5, 200.0)
        fps = torch.clamp(fps, 1.0, 200.0)
        return torch.stack([power, fps], dim=-1)


SCENE_COEFFICIENTS: Dict[str, SceneCoefficients] = {
    "scene1": SceneCoefficients(
        power_cpu=1.8,
        power_gpu=0.9,
        power_ddr=1.0,
        power_temp=0.12,
        power_cache=25.0,
        power_cpu_util=6.0,
        power_gpu_util=3.5,
        power_bias=8.0,
        fps_cpu=0.012,
        fps_gpu=0.009,
        fps_bias=0.006,
    ),
    "scene2": SceneCoefficients(
        power_cpu=1.0,
        power_gpu=2.4,
        power_ddr=1.2,
        power_temp=0.10,
        power_cache=18.0,
        power_cpu_util=4.0,
        power_gpu_util=6.5,
        power_bias=9.0,
        fps_cpu=0.009,
        fps_gpu=0.014,
        fps_bias=0.006,
    ),
    "scene3": SceneCoefficients(
        power_cpu=1.4,
        power_gpu=1.4,
        power_ddr=0.9,
        power_temp=0.10,
        power_cache=20.0,
        power_cpu_util=5.0,
        power_gpu_util=5.0,
        power_bias=8.5,
        fps_cpu=0.010,
        fps_gpu=0.010,
        fps_bias=0.006,
    ),
    "scene4": SceneCoefficients(
        power_cpu=0.9,
        power_gpu=0.9,
        power_ddr=2.2,
        power_temp=0.12,
        power_cache=28.0,
        power_cpu_util=4.0,
        power_gpu_util=3.5,
        power_bias=10.0,
        fps_cpu=0.013,
        fps_gpu=0.011,
        fps_bias=0.010,
    ),
    "scene5": SceneCoefficients(
        power_cpu=1.1,
        power_gpu=1.2,
        power_ddr=0.8,
        power_temp=0.18,
        power_cache=22.0,
        power_cpu_util=4.5,
        power_gpu_util=4.5,
        power_bias=11.0,
        fps_cpu=0.012,
        fps_gpu=0.013,
        fps_bias=0.009,
        fps_temp_penalty=0.0015,
    ),
}


def get_scene_formula(scene: str) -> PowerFpsFormula:
    if scene not in SCENE_COEFFICIENTS:
        raise KeyError(f"Unsupported scene '{scene}'. Expected one of {SCENE_NAMES}.")
    return SceneFormula(SCENE_COEFFICIENTS[scene])
