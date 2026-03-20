"""
src/vsl/training/trainer.py
Main training loop for DETR-VSL with mixed-precision, gradient clipping,
learning rate scheduling, and callback integration.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from vsl.training.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    TensorBoardCallback,
)
from vsl.training.losses import VSLLoss
from vsl.training.metrics import RunningMetrics, compute_metrics
from vsl.training.optimizer import build_optimizer, build_scheduler

logger = logging.getLogger(__name__)


class VSLTrainer:
    """
    Full training loop for DETRVSLModel.

    Parameters
    ----------
    model : nn.Module
    num_classes : int
    output_dir : Path
    epochs : int
    lr : float
    weight_decay : float
    backbone_lr_factor : float
    optimizer_type : str
    scheduler_type : str
    warmup_epochs : int
    grad_clip : float
    label_smoothing : float
    mixed_precision : bool
    patience : int
    monitor_metric : str
    save_top_k : int
    device : str | torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        output_dir: Path,
        epochs: int = 100,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        backbone_lr_factor: float = 0.1,
        optimizer_type: str = "adamw",
        scheduler_type: str = "cosine_with_warmup",
        warmup_epochs: int = 5,
        grad_clip: float = 0.1,
        label_smoothing: float = 0.1,
        mixed_precision: bool = True,
        patience: int = 15,
        monitor_metric: str = "val/top1_acc",
        save_top_k: int = 3,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model = model
        self.output_dir = Path(output_dir)
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.mixed_precision = mixed_precision

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        logger.info("Training on device: %s", self.device)
        self.model.to(self.device)

        # Loss
        self.criterion = VSLLoss(num_classes=num_classes, label_smoothing=label_smoothing)

        # Optimizer + scheduler
        self.optimizer = build_optimizer(
            model=model,
            lr=lr,
            weight_decay=weight_decay,
            backbone_lr_factor=backbone_lr_factor,
            optimizer_type=optimizer_type,
        )
        self.scheduler = build_scheduler(
            optimizer=self.optimizer,
            scheduler_type=scheduler_type,
            warmup_epochs=warmup_epochs,
            total_epochs=epochs,
        )

        # Gradient scaler for AMP
        self.scaler = GradScaler(enabled=mixed_precision and self.device.type == "cuda")

        # Callbacks
        ckpt_dir = self.output_dir / "checkpoints"
        self.checkpoint_cb = CheckpointCallback(
            ckpt_dir, monitor=monitor_metric, save_top_k=save_top_k
        )
        self.early_stop_cb = EarlyStoppingCallback(monitor=monitor_metric, patience=patience)
        self.tb_cb = TensorBoardCallback(self.output_dir / "tensorboard")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        """
        Run the full training loop.

        Returns
        -------
        history : dict with keys train/loss, train/top1_acc, val/loss, val/top1_acc
        """
        history: dict[str, list[float]] = {
            "train/loss": [], "train/top1_acc": [], "train/top5_acc": [],
            "val/loss": [], "val/top1_acc": [], "val/top5_acc": [],
        }

        global_step = 0
        for epoch in range(1, self.epochs + 1):
            # Training phase
            t0 = time.time()
            train_metrics = self._run_epoch(train_loader, training=True)
            val_metrics = self._run_epoch(val_loader, training=False)
            elapsed = time.time() - t0

            # Tag metrics with split prefix
            train_tagged = {f"train/{k}": v for k, v in train_metrics.items()}
            val_tagged = {f"val/{k}": v for k, v in val_metrics.items()}
            all_metrics = {**train_tagged, **val_tagged, "lr": self.scheduler.get_last_lr()[0]}

            # Log to TensorBoard
            self.tb_cb.log(all_metrics, step=epoch)
            global_step += len(train_loader)

            # Accumulate history
            for k in ["loss", "top1_acc", "top5_acc"]:
                history[f"train/{k}"].append(train_metrics.get(k, 0.0))
                history[f"val/{k}"].append(val_metrics.get(k, 0.0))

            # Rich progress line
            logger.info(
                "Epoch %03d/%03d | "
                "train loss=%.4f top1=%.3f | "
                "val loss=%.4f top1=%.3f | "
                "lr=%.2e | time=%.1fs",
                epoch, self.epochs,
                train_metrics.get("loss", 0), train_metrics.get("top1_acc", 0),
                val_metrics.get("loss", 0), val_metrics.get("top1_acc", 0),
                self.scheduler.get_last_lr()[0], elapsed,
            )

            # Step scheduler
            self.scheduler.step()

            # Checkpoint
            self.checkpoint_cb(epoch, all_metrics, self.model)

            # Early stopping
            if self.early_stop_cb(all_metrics):
                logger.info("⏹ Early stopping triggered at epoch %d", epoch)
                break

        self.tb_cb.close()
        return history

    # ------------------------------------------------------------------
    # Epoch runner
    # ------------------------------------------------------------------

    def _run_epoch(
        self, loader: DataLoader, training: bool
    ) -> dict[str, float]:
        self.model.train(training)
        rm = RunningMetrics()

        with torch.set_grad_enabled(training):
            for clips, labels in loader:
                clips = clips.to(self.device, non_blocking=True)   # (B, T, C, H, W)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(enabled=self.mixed_precision and self.device.type == "cuda"):
                    logits = self.model(clips)
                    loss = self.criterion(logits, labels)

                if training:
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                batch_size = clips.size(0)
                batch_metrics = compute_metrics(logits.detach(), labels.detach())
                batch_metrics["loss"] = loss.item()
                rm.update(batch_metrics, batch_size)

        return rm.compute()

    # ------------------------------------------------------------------
    # Class method from config
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, model: nn.Module, cfg, num_classes: int) -> "VSLTrainer":
        tr = cfg.training
        return cls(
            model=model,
            num_classes=num_classes,
            output_dir=Path(cfg.project.output_dir),
            epochs=tr.epochs,
            lr=tr.optimizer.lr,
            weight_decay=tr.optimizer.weight_decay,
            backbone_lr_factor=tr.optimizer.backbone_lr_factor,
            optimizer_type=tr.optimizer.type,
            scheduler_type=tr.scheduler.type,
            warmup_epochs=tr.scheduler.warmup_epochs,
            grad_clip=tr.grad_clip,
            label_smoothing=tr.loss.label_smoothing,
            mixed_precision=tr.mixed_precision,
            patience=tr.patience,
            monitor_metric=tr.monitor_metric,
            save_top_k=cfg.logging.save_top_k,
        )
