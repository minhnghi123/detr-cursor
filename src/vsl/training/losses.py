"""
src/vsl/training/losses.py
Loss functions for DETR-VSL training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VSLLoss(nn.Module):
    """
    Cross-entropy loss with optional label smoothing for VSL classification.

    Parameters
    ----------
    num_classes : int
    label_smoothing : float
        Fraction of probability mass distributed uniformly across classes.
        0.0 = standard cross-entropy; recommended range 0.05–0.15.
    """

    def __init__(self, num_classes: int, label_smoothing: float = 0.1) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, num_classes)
        targets : (B,) long tensor

        Returns
        -------
        Scalar loss
        """
        return self.ce(logits, targets)
