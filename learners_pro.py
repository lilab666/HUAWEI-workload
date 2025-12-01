# learners_pro.py
"""
统一管理 VRNN 的训练 / 学习率调整 / 模型保存与回滚。

- train_context: 主训练入口（兼容原 main.py 的调用方式）；
- adjust_learning_rate: 支持 multistep / cosine / exponential 三种策略；
- save_checkpoint / load_checkpoint: 保存 & 加载模型；
- rollback_to_best: 从 best checkpoint 回滚模型参数。

说明：
- 训练阶段既可以只训练 VRNN（无回归头），也可以联合训练 VRNN + 回归头。
- 最终上线时你只需要 VRNN，本文件里的回归头完全可以视为「训练脚手架」。
"""

import os
import math
from typing import Optional, Dict, Tuple, List

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter  # 可选
except Exception:  # 没装 tensorboard 也不报错
    SummaryWriter = None


# -----------------------------
# 工具：batch 拆分 / 方差正则
# -----------------------------
def _split_batch(batch):
    """兼容 DataLoader 返回 (x, y) 或 只有 x 的情况。"""
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        x, y = batch
        return x, y
    return batch, None


def _variance_regularization(h_last: torch.Tensor, min_std: float = 0.1) -> torch.Tensor:
    """
    一个非常轻量的「防塌缩」正则：
    - 对 batch 内每一个 latent 维度计算 std；
    - 若某个维度 std < min_std，则产生惩罚；
    - 最后对所有维度的惩罚取平均。
    """
    # h_last: [B, h_dim]
    if h_last.ndim != 2:
        return torch.tensor(0.0, device=h_last.device)

    std_per_dim = h_last.std(dim=0)  # [h_dim]
    penalty = torch.relu(min_std - std_per_dim)
    return penalty.mean()


# -----------------------------
# 学习率调整
# -----------------------------
def adjust_learning_rate(
        optimizer: torch.optim.Optimizer,
        epoch: int,
        base_lr: float,
        lr_schedule: Optional[Dict] = None,
):
    """
    通用学习率调整接口。

    支持三种模式（通过 lr_schedule['type'] 选择）：
    - "multistep"    : 多步衰减（默认）
        lr = base_lr * (gamma ** k), 其中 k 为满足 epoch >= milestone 的个数
        lr_schedule 示例: {"type": "multistep", "milestones": [10, 15], "gamma": 0.1}

    - "cosine"       : 余弦退火（无重启）
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * t / T_max))
        一般 T_max 设为总 epoch 数
        lr_schedule 示例: {"type": "cosine", "T_max": num_epochs, "min_lr": 1e-5}

    - "exponential"  : 指数衰减
        lr = base_lr * (gamma ** (epoch - 1))   # epoch 从 1 开始时，第 1 轮 lr=base_lr
        lr_schedule 示例: {"type": "exponential", "gamma": 0.95}
    """
    if lr_schedule is None:
        # 不做任何修改
        return

    mode = lr_schedule.get("type", "multistep")

    if mode == "multistep":
        milestones = lr_schedule.get("milestones", [])
        gamma = lr_schedule.get("gamma", 0.1)
        k = sum(epoch >= m for m in milestones)
        lr = base_lr * (gamma ** k)

    elif mode == "cosine":
        T_max = lr_schedule.get("T_max", None)
        min_lr = lr_schedule.get("min_lr", 0.0)
        if T_max is None or T_max <= 0:
            T_max = epoch
        t = min(epoch - 1, T_max)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t / T_max))

    elif mode == "exponential":
        gamma = lr_schedule.get("gamma", 0.95)
        lr = base_lr * (gamma ** (epoch - 1))

    else:
        # 未知模式：不改动
        return

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


# -----------------------------
# 模型保存 / 加载 / 回滚
# -----------------------------
def save_checkpoint(
        model: nn.Module,
        reg_head: Optional[nn.Module],
        optimizer: Optional[torch.optim.Optimizer],
        epoch: int,
        best_metric: Optional[float],
        ckpt_dir: str,
        tag: str = "last",
) -> str:
    """
    保存模型到 ckpt_dir/vrnn_{tag}.pt

    - tag="last"：最新一次；
    - tag="best"：当前最优（例如 sup_loss 最小）。
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"vrnn_{tag}.pt")

    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state": model.state_dict(),
    }

    if reg_head is not None:
        state["reg_head_state"] = reg_head.state_dict()

    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()

    torch.save(state, ckpt_path)
    print(f"[Checkpoint] Saved {tag} checkpoint to: {ckpt_path}")
    return ckpt_path


def load_checkpoint(
        model: nn.Module,
        reg_head: Optional[nn.Module],
        optimizer: Optional[torch.optim.Optimizer],
        ckpt_path: str,
        map_location: Optional[torch.device] = None,
) -> Tuple[int, Optional[float]]:
    """
    从 ckpt_path 加载模型 / 回归头 / optimizer。

    返回：
        start_epoch: 下次训练应该从哪个 epoch 开始（= 已训练 epoch + 1）
        best_metric: 记录在 checkpoint 里的 best_metric，可能为 None
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[Checkpoint] Loading checkpoint from: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=map_location)

    model.load_state_dict(state["model_state"])

    if reg_head is not None and "reg_head_state" in state:
        reg_head.load_state_dict(state["reg_head_state"])

    if optimizer is not None and "optimizer_state" in state:
        optimizer.load_state_dict(state["optimizer_state"])

    start_epoch = state.get("epoch", 0) + 1
    best_metric = state.get("best_metric", None)
    return start_epoch, best_metric


def rollback_to_best(
        model: nn.Module,
        reg_head: Optional[nn.Module],
        optimizer: Optional[torch.optim.Optimizer],
        ckpt_dir: str,
        device: torch.device,
) -> Tuple[int, Optional[float]]:
    """
    从 ckpt_dir 目录下的 vrnn_best.pt 回滚模型 / 回归头 / optimizer。
    若文件不存在，则什么也不做。

    返回：
        start_epoch, best_metric  （若不存在 best，则返回 (0, None)）
    """
    best_path = os.path.join(ckpt_dir, "vrnn_best.pt")
    if not os.path.isfile(best_path):
        print(f"[Rollback] No best checkpoint found at: {best_path}")
        return 0, None

    start_epoch, best_metric = load_checkpoint(
        model=model,
        reg_head=reg_head,
        optimizer=optimizer,
        ckpt_path=best_path,
        map_location=device,
    )
    print(
        f"[Rollback] Loaded best checkpoint (epoch={start_epoch-1}, "
        f"metric={best_metric}) from {best_path}"
    )
    return start_epoch, best_metric


# -----------------------------
# 主训练入口：train_context
# -----------------------------
def train_context(
        model: nn.Module,
        dataset,
        num_epochs: int = 20,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: torch.device = torch.device("cpu"),
        logger: Optional["SummaryWriter"] = None,
        reg_head: Optional[nn.Module] = None,
        lambda_sup: float = 1.0,
        # 模型 & 训练控制
        ckpt_dir: str = "checkpoints",
        lr_schedule: Optional[Dict] = None,
        beta_kl: float = 1.0,
        var_reg_weight: float = 0.0,
        # 老参数：若没有 mode_schedule，则退化为「前 pretrain_unsup_epochs 轮 unsup，后面 sup」
        pretrain_unsup_epochs: int = 0,
        # 新参数：训练模式切换数组（优先级高于 pretrain_unsup_epochs）
        # 例如：["unsup"]*5 + ["sup"]*15 + ["unsup"]*5 + ["sup"]*15
        mode_schedule: Optional[List[str]] = None,
        # 不看 sup_loss 时用于选 best 的「大数占位」
        sup_high_value: float = 1000.0,
):
    """
    VRNN 训练主过程（兼容原 main.py 的接口），支持 A+B+A+B... 迭代：
    - "unsup"：只训练 VRNN（recon + KL [+ var_reg]）
    - "sup"  ：联合训练 VRNN + reg_head（额外加 lambda_sup * sup_loss）

    模式控制逻辑：
    - 若 mode_schedule 不为 None，则按 mode_schedule[epoch-1] 决定每个 epoch 的模式；
    - 若 mode_schedule 为 None，则退化为：
        epoch <= pretrain_unsup_epochs -> "unsup"
        epoch  > pretrain_unsup_epochs -> "sup"

    best checkpoint 选择逻辑：
    - 有 reg_head 且当前 epoch 是 "sup"：用 avg_sup 作为指标；
    - 其它情况（包括所有 "unsup" epoch）：指标强制设为 sup_high_value（默认 1000），
      这样不会误把纯 unsup 的 epoch 当作 sup 表现最好的。
    """
    device = torch.device(device)
    model.to(device)
    if reg_head is not None:
        reg_head.to(device)

    # DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    # 优化器：根据是否有回归头构建参数列表
    params = list(model.parameters())
    if reg_head is not None:
        params += list(reg_head.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    mse_loss = nn.MSELoss()

    global_step = 0
    best_metric: Optional[float] = None

    for epoch in range(1, num_epochs + 1):
        # -------- 1. 决定本 epoch 的训练模式 --------
        if mode_schedule is not None and len(mode_schedule) > 0:
            # 按数组决定：超出长度时沿用最后一个模式
            if epoch <= len(mode_schedule):
                epoch_mode = mode_schedule[epoch - 1]
            else:
                epoch_mode = mode_schedule[-1]
        else:
            # 向后兼容：用 pretrain_unsup_epochs 划分一次 A/B
            epoch_mode = "unsup" if epoch <= pretrain_unsup_epochs else "sup"

        # 规范一下
        if epoch_mode not in ("unsup", "sup"):
            raise ValueError(f"Invalid epoch_mode '{epoch_mode}', must be 'unsup' or 'sup'.")

        model.train()
        if reg_head is not None:
            reg_head.train()

        # 学习率调整（如果提供了 lr_schedule）
        adjust_learning_rate(optimizer, epoch, base_lr=lr, lr_schedule=lr_schedule)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_recon = 0.0
        epoch_kld = 0.0
        epoch_sup = 0.0
        epoch_var = 0.0
        epoch_total = 0.0
        num_batches = 0

        for batch in loader:
            x_batch, y_batch = _split_batch(batch)
            x_batch = x_batch.to(device)  # [B, T, x_dim]
            seq = x_batch.permute(1, 0, 2)  # -> [T, B, x_dim]

            # 是否启用 supervised loss：
            use_sup = (
                    epoch_mode == "sup"
                    and reg_head is not None
                    and y_batch is not None
                    and lambda_sup > 0.0
            )

            if use_sup:
                y_batch = y_batch.to(device)
                recon_loss, kld_loss, h_last = model(seq, return_h=True)
                y_pred = reg_head(h_last)
                sup_loss = mse_loss(y_pred, y_batch)
            else:
                # 只做自监督：recon + KL
                recon_loss, kld_loss, h_last = model(seq, return_h=True)
                sup_loss = torch.tensor(0.0, device=device)

            # 轻量方差正则（防止所有样本的 h_last 挤在一起）
            if var_reg_weight > 0.0:
                var_reg = _variance_regularization(h_last)
            else:
                var_reg = torch.tensor(0.0, device=device)

            loss = (
                    recon_loss
                    + beta_kl * kld_loss
                    + lambda_sup * sup_loss
                    + var_reg_weight * var_reg
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            epoch_recon += recon_loss.item()
            epoch_kld += kld_loss.item()
            epoch_sup += sup_loss.item()
            epoch_var += var_reg.item()
            epoch_total += loss.item()
            num_batches += 1
            global_step += 1

            # 写入 TensorBoard（如果给了 logger）
            if logger is not None:
                logger.add_scalar("train/recon_loss", recon_loss.item(), global_step)
                logger.add_scalar("train/kld_loss", kld_loss.item(), global_step)
                logger.add_scalar("train/sup_loss", sup_loss.item(), global_step)
                logger.add_scalar("train/var_reg", var_reg.item(), global_step)
                logger.add_scalar("train/lr", current_lr, global_step)

        # -------- 2. 统计 epoch 级别指标 --------
        avg_recon = epoch_recon / max(num_batches, 1)
        avg_kld = epoch_kld / max(num_batches, 1)
        avg_sup_raw = epoch_sup / max(num_batches, 1)
        avg_var = epoch_var / max(num_batches, 1)
        avg_total = epoch_total / max(num_batches, 1)

        # 给 sup 加一个「模式感知」：
        # - 在 "sup" 模式下，用真实 avg_sup_raw；
        # - 在 "unsup" 模式下，用 sup_high_value（例如 1000）占位，
        #   这样选 best 的时候不会被这些 epoch 误伤。
        if reg_head is not None and epoch_mode == "sup":
            avg_sup = avg_sup_raw
        else:
            avg_sup = sup_high_value

        if reg_head is not None:
            print(
                f"[Epoch {epoch:03d}/{num_epochs}] "
                f"mode={epoch_mode} "
                f"lr={current_lr:.3e} "
                f"recon={avg_recon:.4f}, kld={avg_kld:.4f}, "
                f"sup={avg_sup:.4f}, var={avg_var:.4f}, total={avg_total:.4f}"
            )
        else:
            print(
                f"[Epoch {epoch:03d}/{num_epochs}] "
                f"mode={epoch_mode} "
                f"lr={current_lr:.3e} "
                f"recon={avg_recon:.4f}, kld={avg_kld:.4f}, "
                f"var={avg_var:.4f}, total={avg_total:.4f}"
            )

        # -------- 3. 保存 checkpoint（last）--------
        save_checkpoint(
            model=model,
            reg_head=reg_head,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_metric,
            ckpt_dir=ckpt_dir,
            tag="last",
        )

        # -------- 4. 选择 best checkpoint --------
        if reg_head is not None:
            # 只在 "sup" 模式下 avg_sup 才是有效指标；
            # "unsup" 模式下 avg_sup = sup_high_value，不会入选。
            metric = avg_sup if avg_sup > 0.0 else avg_total
        else:
            # 没有 reg_head，则退化为只看 total loss
            metric = avg_total

        if (best_metric is None) or (metric < best_metric):
            best_metric = metric
            save_checkpoint(
                model=model,
                reg_head=reg_head,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                ckpt_dir=ckpt_dir,
                tag="best",
            )

    print("Context training finished.")

    # -------- 5. 训练结束后：自动加载最优 sup 模型再返回 --------
    best_path = os.path.join(ckpt_dir, "vrnn_best.pt")
    if os.path.isfile(best_path):
        _, best_metric_loaded = load_checkpoint(
            model=model,
            reg_head=reg_head,
            optimizer=None,  # 这里只需要模型参数，optimizer 不重要就不管了
            ckpt_path=best_path,
            map_location=device,
        )
        print(
            f"[Post-Train] Loaded best checkpoint before return "
            f"(metric={best_metric_loaded})."
        )
    else:
        print(f"[Post-Train] No best checkpoint found at: {best_path}, keep last epoch.")

    return model
