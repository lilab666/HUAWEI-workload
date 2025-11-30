# learners_pro.py
import torch
from torch.utils.data import DataLoader
from typing import Optional

try:
    from torch.utils.tensorboard import SummaryWriter  # 可选
except Exception:  # 没装 tensorboard 也不报错
    SummaryWriter = None


def _split_batch(batch):
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        x, y = batch
        return x, y
    return batch, None


def train_context(
        model: torch.nn.Module,
        dataset: torch.utils.data.Dataset,
        num_epochs: int = 10,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: Optional[torch.device] = None,
        logger: Optional["SummaryWriter"] = None,
        reg_head: Optional[torch.nn.Module] = None,
        lambda_sup: float = 0.1,
):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    params = list(model.parameters())
    if reg_head is not None:
        reg_head.to(device)
        params += list(reg_head.parameters())

    optimizer = torch.optim.Adam(params, lr=lr)
    mse_loss = torch.nn.MSELoss()

    model.train()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    global_step = 0

    for epoch in range(num_epochs):
        epoch_recon, epoch_kld, epoch_sup, epoch_total = 0.0, 0.0, 0.0, 0.0
        num_batches = 0

        for batch in dataloader:
            x_batch, y_batch = _split_batch(batch)
            # x_batch: [B, T, x_dim]
            x_batch = x_batch.to(device)
            seq = x_batch.permute(1, 0, 2)  # [T, B, x_dim]

            if (reg_head is not None) and (y_batch is not None):
                y_batch = y_batch.to(device)  # [B, 2]

                # 同时拿到 recon/kld 和最后一步的 h
                recon_loss, kld_loss, h_last = model(seq, return_h=True)
                y_pred = reg_head(h_last)  # [B, 2]

                sup_loss = mse_loss(y_pred, y_batch)
                loss = recon_loss + kld_loss + lambda_sup * sup_loss
            else:
                recon_loss, kld_loss = model(seq)
                sup_loss = torch.tensor(0.0, device=device)
                loss = recon_loss + kld_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_recon += recon_loss.item()
            epoch_kld += kld_loss.item()
            epoch_sup += sup_loss.item()
            epoch_total += loss.item()
            num_batches += 1

            if (logger is not None) and (SummaryWriter is not None):
                logger.add_scalar("train/total_loss", loss.item(), global_step)
                logger.add_scalar("train/recon_loss", recon_loss.item(), global_step)
                logger.add_scalar("train/kld_loss", kld_loss.item(), global_step)
                if reg_head is not None and y_batch is not None:
                    logger.add_scalar("train/sup_loss", sup_loss.item(), global_step)

            global_step += 1

        avg_recon = epoch_recon / num_batches
        avg_kld = epoch_kld / num_batches
        avg_sup = epoch_sup / num_batches
        avg_total = epoch_total / num_batches

        if reg_head is not None:
            print(
                f"[Epoch {epoch+1}/{num_epochs}] "
                f"recon={avg_recon:.4f}, kld={avg_kld:.4f}, "
                f"sup={avg_sup:.4f}, total={avg_total:.4f}"
            )
        else:
            print(
                f"[Epoch {epoch+1}/{num_epochs}] "
                f"recon={avg_recon:.4f}, kld={avg_kld:.4f}, total={avg_total:.4f}"
            )

    print("Context training finished.")
    return model
