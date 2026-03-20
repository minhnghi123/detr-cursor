"""
src/vsl/training/callbacks.py
Training callbacks: checkpointing, early stopping, TensorBoard logging.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class CheckpointCallback:
    """
    Saves model checkpoints when a monitored metric improves.

    Keeps only the best ``save_top_k`` checkpoints on disk.

    Parameters
    ----------
    checkpoint_dir : Path
    monitor : str
        Metric key to watch, e.g. ``val/top1_acc``.
    mode : str
        ``'max'`` (higher is better) or ``'min'`` (lower is better).
    save_top_k : int
        Number of best checkpoints to keep.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        monitor: str = "val/top1_acc",
        mode: str = "max",
        save_top_k: int = 3,
    ) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self._history: list[tuple[float, Path]] = []
        self._best = float("-inf") if mode == "max" else float("inf")

    def __call__(self, epoch: int, metrics: dict[str, float], model: torch.nn.Module) -> bool:
        """
        Save checkpoint if metric improved.

        Returns
        -------
        bool — True if this is the new best.
        """
        value = metrics.get(self.monitor, None)
        if value is None:
            return False

        is_better = (value > self._best) if self.mode == "max" else (value < self._best)
        if not is_better:
            return False

        self._best = value
        ckpt_path = self.dir / f"epoch_{epoch:04d}_{self.monitor.replace('/', '_')}_{value:.4f}.pth"

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metrics": metrics,
                "monitor_value": value,
            },
            ckpt_path,
        )
        logger.info("✅ Checkpoint saved: %s (%.4f)", ckpt_path.name, value)

        # Maintain top-k on disk
        self._history.append((value, ckpt_path))
        self._history.sort(key=lambda x: x[0], reverse=(self.mode == "max"))
        while len(self._history) > self.save_top_k:
            _, old_path = self._history.pop()
            if old_path.exists():
                old_path.unlink()
                logger.debug("Removed old checkpoint: %s", old_path.name)

        # Always keep a symlink ``best.pth`` pointing to the current best
        best_link = self.dir / "best.pth"
        if best_link.exists() or best_link.is_symlink():
            best_link.unlink()
        shutil.copy2(ckpt_path, best_link)

        return True


class EarlyStoppingCallback:
    """
    Stops training when monitored metric fails to improve for ``patience`` epochs.

    Parameters
    ----------
    monitor : str
    patience : int
    mode : str — 'max' or 'min'
    """

    def __init__(
        self,
        monitor: str = "val/top1_acc",
        patience: int = 15,
        mode: str = "max",
    ) -> None:
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self._best = float("-inf") if mode == "max" else float("inf")
        self._counter = 0

    def __call__(self, metrics: dict[str, float]) -> bool:
        """
        Returns
        -------
        bool — True if training should stop.
        """
        value = metrics.get(self.monitor, None)
        if value is None:
            return False

        is_better = (value > self._best) if self.mode == "max" else (value < self._best)
        if is_better:
            self._best = value
            self._counter = 0
        else:
            self._counter += 1
            logger.info(
                "EarlyStopping: no improvement for %d/%d epochs", self._counter, self.patience
            )

        return self._counter >= self.patience


class TensorBoardCallback:
    """Logs scalar metrics to TensorBoard."""

    def __init__(self, log_dir: str | Path) -> None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer: Optional[object] = SummaryWriter(str(log_dir))
            logger.info("TensorBoard logging → %s", log_dir)
        except ImportError:
            self.writer = None
            logger.warning("TensorBoard not available. Install tensorboard for logging.")

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self.writer is None:
            return
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, global_step=step)  # type: ignore[attr-defined]

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()  # type: ignore[attr-defined]
