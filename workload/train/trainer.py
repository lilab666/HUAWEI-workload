from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from workload.common.config import NUM_SCENES
from workload.encoders import VectorEncoder
from workload.matchers.kmeans import KMeansMatcher
from workload.train.checkpoint import load_model_ckpt, save_model_ckpt


@dataclass
class TrainingConfig:
    num_epochs: int = 15
    lr: float = 1e-3
    recon_weight: float = 1e-3
    kl_weight: float = 1e-4
    loss_type: str = "ce"  # "ce", "supcon", "hybrid"
    supcon_temperature: float = 0.2
    supcon_weight: float = 0.5  # used when hybrid


def _supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    SupCon: https://arxiv.org/abs/2004.11362
    - normalize embedding
    - positives: same label, exclude self
    """
    device = embeddings.device
    emb_norm = torch.nn.functional.normalize(embeddings, dim=1)
    logits = torch.div(torch.matmul(emb_norm, emb_norm.t()), temperature)

    # mask to remove self-comparisons
    logits_mask = torch.ones_like(logits, device=device) - torch.eye(logits.size(0), device=device)
    labels = labels.contiguous().view(-1, 1)
    positive_mask = torch.eq(labels, labels.T).float().to(device)
    positive_mask = positive_mask * logits_mask  # drop self

    # for stability
    logits_max, _ = torch.max(logits * logits_mask, dim=1, keepdim=True)
    logits = logits - logits_max.detach()

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(torch.clamp(exp_logits.sum(dim=1, keepdim=True), min=1e-8))

    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / torch.clamp(
        positive_mask.sum(dim=1), min=1.0
    )

    # samples without positives contribute 0
    loss = -mean_log_prob_pos
    loss[positive_mask.sum(dim=1) == 0] = 0.0
    return loss.mean()


def train_encoder(
    encoder: VectorEncoder,
    classifier: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: TrainingConfig,
    train_eval_loader: Optional[DataLoader] = None,
    enable_kmeans_alt: bool = False,
    kmeans_alt_period: int = 5,
    ckpt_dir: Optional[Path] = None,
) -> Tuple[VectorEncoder, nn.Module]:
    ce_loss_fn = nn.CrossEntropyLoss()
    params = list(encoder.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=config.lr)

    pseudo_labels: Optional[torch.Tensor] = None

    best_metric: Optional[float] = None
    best_path: Optional[Path] = None

    for epoch in range(1, config.num_epochs + 1):
        encoder.train()
        classifier.train()
        epoch_loss = 0.0
        total = 0
        correct = 0

        # Recompute KMeans pseudo-labels at schedule
        if enable_kmeans_alt and train_eval_loader is not None:
            if (epoch == 1) or ((epoch - 1) % max(1, kmeans_alt_period) == 0):
                # collect embeddings in dataset order
                encoder.eval()
                with torch.no_grad():
                    all_embeds = []
                    all_labels = []
                    for windows, labels, _, _ in train_eval_loader:
                        windows = windows.to(device)
                        emb, _, _ = encoder(windows)
                        all_embeds.append(emb.cpu())
                        all_labels.append(labels)
                    embeds_tensor = torch.cat(all_embeds, dim=0)
                    labels_tensor = torch.cat(all_labels, dim=0)

                matcher = KMeansMatcher(NUM_SCENES)
                matcher.fit(embeds_tensor, labels_tensor)
                pseudo_labels = matcher.predict(embeds_tensor)
                # switch back to train mode
                encoder.train()

        pseudo_ptr = 0
        for windows, labels, _, _ in train_loader:
            windows = windows.to(device)
            labels = labels.to(device)

            if enable_kmeans_alt and pseudo_labels is not None:
                batch_size = labels.size(0)
                pseudo_batch = pseudo_labels[pseudo_ptr : pseudo_ptr + batch_size].to(device)
                pseudo_ptr += batch_size
                labels_used = pseudo_batch
            else:
                labels_used = labels

            embeddings, recon_loss, kld_loss = encoder(windows)
            logits = classifier(embeddings)

            ce_loss = ce_loss_fn(logits, labels_used)
            supcon_loss = _supervised_contrastive_loss(
                embeddings, labels_used, temperature=config.supcon_temperature
            )

            if config.loss_type == "ce":
                task_loss = ce_loss
            elif config.loss_type == "supcon":
                task_loss = supcon_loss
            elif config.loss_type == "hybrid":
                task_loss = ce_loss + config.supcon_weight * supcon_loss
            else:
                raise ValueError(f"Unsupported loss_type {config.loss_type}")

            loss = (
                task_loss
                + config.recon_weight * recon_loss
                + config.kl_weight * kld_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        pseudo_ptr = 0

        avg_loss = epoch_loss / max(1, len(train_loader))
        acc = correct / max(1, total)
        print(
            f"[Train] epoch={epoch:02d}, loss={avg_loss:.4f}, "
            f"cls_acc={acc * 100:.2f}% "
            f"(loss_type={config.loss_type})"
        )

        # checkpointing
        if ckpt_dir is not None:
            ckpt_dir = Path(ckpt_dir)
            save_model_ckpt(encoder, classifier, ckpt_dir, "last", epoch, avg_loss)
            if best_metric is None or avg_loss < best_metric:
                best_metric = avg_loss
                best_path = save_model_ckpt(encoder, classifier, ckpt_dir, "best", epoch, avg_loss)

    # load best before returning if available
    if best_path is not None:
        load_model_ckpt(encoder, classifier, best_path, map_location=device)
    return encoder, classifier


def collect_embeddings(
    encoder: VectorEncoder,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for windows, labels, _, _ in loader:
            windows = windows.to(device)
            emb, _, _ = encoder(windows)
            all_embeddings.append(emb.cpu())
            all_labels.append(labels.cpu())

    return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)
