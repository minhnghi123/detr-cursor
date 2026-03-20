"""
src/vsl/evaluation/evaluator.py
Model evaluation on the test set.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vsl.training.metrics import RunningMetrics, compute_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Runs a trained model on a DataLoader and computes full test metrics.

    Parameters
    ----------
    model : nn.Module
    device : torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """
        Evaluate on a DataLoader.

        Returns
        -------
        dict with ``loss``, ``top1_acc``, ``top5_acc``
        """
        self.model.eval()
        rm = RunningMetrics()
        all_preds: list[int] = []
        all_targets: list[int] = []

        with torch.no_grad():
            for clips, labels in loader:
                clips = clips.to(self.device)
                labels = labels.to(self.device)
                logits = self.model(clips)

                batch_metrics = compute_metrics(logits, labels)
                rm.update(batch_metrics, clips.size(0))

                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_targets.extend(labels.cpu().tolist())

        metrics = rm.compute()
        logger.info(
            "Test results → top1=%.4f | top5=%.4f",
            metrics.get("top1_acc", 0), metrics.get("top5_acc", 0),
        )
        return metrics

    @staticmethod
    def load_checkpoint(model: nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
        """Load model weights from a checkpoint file in-place."""
        ckpt = torch.load(checkpoint_path, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        epoch = ckpt.get("epoch", "?")
        monitor = ckpt.get("monitor_value", "?")
        logger.info("Loaded checkpoint from epoch %s (metric=%.4f)", epoch, float(monitor) if isinstance(monitor, (int, float)) else 0)
