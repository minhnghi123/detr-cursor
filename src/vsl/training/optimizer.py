"""
src/vsl/training/optimizer.py
Optimizer and LR scheduler factories.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    backbone_lr_factor: float = 0.1,
    optimizer_type: str = "adamw",
) -> torch.optim.Optimizer:
    """
    Build an optimizer that applies a different (lower) LR to the backbone.

    Parameters
    ----------
    model : DETRVSLModel
    lr : float
        Base learning rate for non-backbone parameters.
    weight_decay : float
    backbone_lr_factor : float
        Multiplier applied to backbone LR (e.g. 0.1 × lr).
    optimizer_type : str
        'adamw' or 'sgd'

    Returns
    -------
    Optimizer
    """
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    param_groups: list[dict[str, Any]] = [
        {"params": other_params, "lr": lr},
        {"params": backbone_params, "lr": lr * backbone_lr_factor},
    ]

    if optimizer_type == "adamw":
        return AdamW(param_groups, weight_decay=weight_decay)
    elif optimizer_type == "sgd":
        return SGD(param_groups, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine_with_warmup",
    warmup_epochs: int = 5,
    total_epochs: int = 100,
    min_lr: float = 1e-6,
) -> LambdaLR | CosineAnnealingLR:
    """
    Build a learning rate scheduler.

    Supports:
    - ``cosine_with_warmup``: linear warmup then cosine annealing
    - ``cosine``: pure cosine annealing (no warmup)
    - ``step``: step decay (not recommended for DETR)

    Parameters
    ----------
    optimizer
    scheduler_type : str
    warmup_epochs : int
    total_epochs : int
    min_lr : float

    Returns
    -------
    LR Scheduler
    """
    if scheduler_type == "cosine_with_warmup":
        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return (epoch + 1) / max(warmup_epochs, 1)
            progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
            return max(min_lr, 0.5 * (1 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda=lr_lambda)

    elif scheduler_type == "cosine":
        return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=min_lr)

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")
