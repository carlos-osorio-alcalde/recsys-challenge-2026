"""Training loop for SiameseRecommender."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from typing import Dict
from tqdm import tqdm

from .config import ModelConfig, TrainConfig
from .model import SiameseRecommender
from .dataset import RecommendationDataset


def train_one_epoch(
    model: SiameseRecommender,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  train", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch)
        loss = criterion(logits, batch["feedback"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * logits.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: SiameseRecommender,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in tqdm(loader, desc="  eval ", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch)
        loss = criterion(logits, batch["feedback"])
        total_loss += loss.item() * logits.size(0)
        preds = (logits > 0).float()
        correct += (preds == batch["feedback"]).sum().item()
        total += logits.size(0)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


def train(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset: RecommendationDataset,
) -> SiameseRecommender:
    torch.manual_seed(train_cfg.seed)
    device = torch.device(
        train_cfg.device if torch.cuda.is_available() else "cpu"
    )

    # Train / val split
    n_val = int(len(dataset) * train_cfg.eval_fraction)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )

    model = SiameseRecommender(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=train_cfg.learning_rate,
        total_steps=train_cfg.num_epochs * len(train_loader),
        pct_start=train_cfg.warmup_ratio,
    )

    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, train_cfg.num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:3d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)

    return model
