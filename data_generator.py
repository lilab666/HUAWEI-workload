# data_generator.py
"""
合成数据生成器 + 归一化：
- 原始物理特征 8 个：
    f_cpu, f_gpu, f_ddr, util_cpu, util_gpu, util_bw, temp_cpu, temp_gpu
- 标签 2 个：
    power, fps

内部生成时全部用“真实物理范围”，
返回给模型时把 8 个输入特征做 min-max 归一化到 [0, 1]，
power/fps 仍然用原单位，方便以后和真实数据对齐。
"""

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset
import random


FEATURE_NAMES = [
    "f_cpu", "f_gpu", "f_ddr",
    "util_cpu", "util_gpu", "util_bw",
    "temp_cpu", "temp_gpu",
]


@dataclass
class FeatureRange:
    low: float
    high: float


# 合理的取值范围（可按需调整）
FEATURE_RANGES = {
    "f_cpu": FeatureRange(0.8, 3.0),      # GHz
    "f_gpu": FeatureRange(0.3, 1.2),      # GHz
    "f_ddr": FeatureRange(0.8, 2.1),      # GHz
    "util_cpu": FeatureRange(0.0, 1.0),   # [0,1]
    "util_gpu": FeatureRange(0.0, 1.0),
    "util_bw": FeatureRange(0.0, 1.0),
    "temp_cpu": FeatureRange(35.0, 85.0), # ℃
    "temp_gpu": FeatureRange(35.0, 90.0),
}

# ---- 归一化参数：按上面的范围做 min-max 到 [0,1] ----
_LOW = torch.tensor(
    [FEATURE_RANGES[n].low for n in FEATURE_NAMES],
    dtype=torch.float32,
)
_HIGH = torch.tensor(
    [FEATURE_RANGES[n].high for n in FEATURE_NAMES],
    dtype=torch.float32,
)
_RANGE = _HIGH - _LOW


def normalize_features(x_seq: torch.Tensor) -> torch.Tensor:
    """
    x_seq: [T, 8] 的原始物理特征
    返回：按预设范围做 min-max 归一化后的 [T, 8]，基本落在 [0,1]
    """
    # 利用 broadcast，把每个特征按自己的 low/high 做缩放
    x_norm = (x_seq - _LOW) / _RANGE
    # 理论上已经在 [0,1]，但加一点 clamp 防止数值漂出
    x_norm = torch.clamp(x_norm, 0.0, 1.0)
    return x_norm


def _sample_feature_once() -> torch.Tensor:
    """生成一个时间步的 8 维特征向量（原始物理量）"""
    values = []
    for name in FEATURE_NAMES:
        fr = FEATURE_RANGES[name]
        v = random.random() * (fr.high - fr.low) + fr.low
        values.append(v)
    return torch.tensor(values, dtype=torch.float32)


def _compute_power_and_fps(feat: torch.Tensor) -> torch.Tensor:
    """
    根据最后一个时间步的特征粗略计算 (power, fps)，只求一个“看起来合理”的关系。
    注意：这里用的是 **原始物理特征**（未归一化），
          所以后面做归一化时不要把它们传进来。
    feat: [8] = [f_cpu, f_gpu, f_ddr, util_cpu, util_gpu, util_bw, temp_cpu, temp_gpu]
    """
    f_cpu, f_gpu, f_ddr, util_cpu, util_gpu, util_bw, temp_cpu, temp_gpu = feat

    # 粗略的功耗模型（单位随便）
    power = (
            5.0
            + 4.0 * f_cpu * (0.3 + 0.7 * util_cpu)
            + 3.0 * f_gpu * (0.3 + 0.7 * util_gpu)
            + 2.0 * f_ddr * (0.3 + 0.7 * util_bw)
            + 0.05 * (temp_cpu - 40.0)
            + 0.03 * (temp_gpu - 40.0)
    )

    # 粗略的 fps 模型：主要看 GPU + 一点 CPU，温度太高略微减分
    fps = (
            20.0
            + 40.0 * f_gpu * util_gpu
            + 10.0 * f_cpu * util_cpu
            + 5.0 * f_ddr * util_bw
            - 0.15 * max(0.0, temp_gpu - 60.0)
    )

    # 加一点噪声
    power = power + 0.5 * (random.random() - 0.5)
    fps = fps + 1.0 * (random.random() - 0.5)

    # 合理裁剪
    power = max(1.0, min(power, 100.0))
    fps = max(1.0, min(fps, 240.0))

    return torch.tensor([power, fps], dtype=torch.float32)


class SyntheticWorkloadDataset(Dataset):
    """
    合成工作负载数据集（带归一化输出）
    - 每个样本是一段长度为 seq_len 的时间序列，
      可以理解为“最近 seq_len 个采样窗口”的历史。
    - 返回：
        x_seq_norm: [T, 8]  已归一化特征（给模型用）
        y: [2]               最后一个时间步的 (power, fps)，原单位
    """

    def __init__(self, num_samples: int, seq_len: int, normalize: bool = True):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.normalize = normalize

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回：
            x_seq_norm: [T, 8]   若 normalize=True，则已归一化
            y: [2]               最后一个时间步的 (power, fps)
        """
        T = self.seq_len
        # 先生成原始物理特征序列
        steps = []
        first = _sample_feature_once()
        steps.append(first)
        for t in range(1, T):
            prev = steps[-1]
            noise = torch.randn_like(prev) * torch.tensor(
                [0.1, 0.05, 0.1, 0.05, 0.05, 0.05, 1.0, 1.0]
            )
            curr = prev + noise
            # 重新裁剪到合法范围
            clamped = []
            for v, name in zip(curr, FEATURE_NAMES):
                fr = FEATURE_RANGES[name]
                clamped.append(torch.clamp(v, fr.low, fr.high))
            steps.append(torch.stack(clamped))

        x_seq_raw = torch.stack(steps, dim=0)  # [T, 8] 原始物理特征

        # 标签用最后一个时间步（原始物理特征）
        y = _compute_power_and_fps(x_seq_raw[-1])

        # 根据标志决定是否归一化后再返回
        if self.normalize:
            x_seq = normalize_features(x_seq_raw)
        else:
            x_seq = x_seq_raw

        return x_seq, y
