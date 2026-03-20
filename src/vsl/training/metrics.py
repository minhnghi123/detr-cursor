"""
src/vsl/training/metrics.py
Evaluation metrics for VSL sign classification.
"""

from __future__ import annotations

import torch


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    """
    Compute top-k accuracy over a batch.

    Parameters
    ----------
    logits : (B, num_classes)
    targets : (B,)
    k : int

    Returns
    -------
    float in [0, 1]
    """
    with torch.no_grad():
        top_k = logits.topk(k, dim=1).indices  # (B, k)
        targets_exp = targets.unsqueeze(1).expand_as(top_k)
        correct = top_k.eq(targets_exp).any(dim=1).sum().item()
    return correct / targets.size(0)


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """
    Compute all classification metrics for a batch.

    Returns
    -------
    dict with keys: ``top1_acc``, ``top5_acc``
    """
    return {
        "top1_acc": top_k_accuracy(logits, targets, k=1),
        "top5_acc": top_k_accuracy(logits, targets, k=min(5, logits.size(1))),
    }


class RunningMetrics:
    """
    Accumulates per-step metrics and yields per-epoch averages.

    Usage
    -----
    >>> rm = RunningMetrics()
    >>> rm.update({"loss": 0.5, "top1_acc": 0.8}, batch_size=32)
    >>> epoch_stats = rm.compute()
    """

    def __init__(self) -> None:
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, metrics: dict[str, float], batch_size: int = 1) -> None:
        for k, v in metrics.items():
            self._sums[k] = self._sums.get(k, 0.0) + float(v) * batch_size
            self._counts[k] = self._counts.get(k, 0) + batch_size

    def compute(self) -> dict[str, float]:
        return {k: self._sums[k] / max(self._counts[k], 1) for k in self._sums}

    def reset(self) -> None:
        self._sums.clear()
        self._counts.clear()
