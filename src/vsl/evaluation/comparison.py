"""
src/vsl/evaluation/comparison.py
Compare all 3 backbone architectures: accuracy, FPS, parameters, model size.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vsl.evaluation.evaluator import Evaluator
from vsl.training.metrics import RunningMetrics, compute_metrics

logger = logging.getLogger(__name__)


def measure_inference_speed(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 8,
    n_frames: int = 16,
    img_size: int = 224,
    n_warmup: int = 5,
    n_runs: int = 20,
) -> float:
    """
    Measure average inference FPS for a model.

    Returns
    -------
    float — frames (clips) per second
    """
    model.eval()
    dummy = torch.randn(batch_size, n_frames, 3, img_size, img_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    clips_per_sec = (n_runs * batch_size) / elapsed
    return clips_per_sec


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Estimate on-disk model size in MB (float32 weights)."""
    n_params = sum(p.numel() for p in model.parameters())
    return n_params * 4 / (1024 ** 2)


def run_backbone_comparison(
    backbone_models: dict[str, nn.Module],
    test_loader: DataLoader,
    device: torch.device,
    n_frames: int = 16,
    img_size: int = 224,
    output_dir: Path | None = None,
) -> list[dict]:
    """
    Evaluate multiple backbone variants and return a comparison table.

    Parameters
    ----------
    backbone_models : dict mapping backbone_name → model (already loaded with weights)
    test_loader : DataLoader for the test set
    device : torch.device
    output_dir : optional Path to save CSVs and plots

    Returns
    -------
    list of result dicts, one per backbone
    """
    results = []

    for name, model in backbone_models.items():
        logger.info("Evaluating backbone: %s …", name)
        evaluator = Evaluator(model, device=device)
        test_metrics = evaluator.evaluate(test_loader)
        fps = measure_inference_speed(model, device, n_frames=n_frames, img_size=img_size)
        n_params = count_parameters(model)
        size_mb = model_size_mb(model)

        result = {
            "backbone": name,
            "top1_acc": round(test_metrics.get("top1_acc", 0.0) * 100, 2),
            "top5_acc": round(test_metrics.get("top5_acc", 0.0) * 100, 2),
            "fps": round(fps, 1),
            "params_M": round(n_params / 1_000_000, 2),
            "size_mb": round(size_mb, 1),
        }
        results.append(result)
        logger.info(
            "  %s → top1=%.2f%% | fps=%.1f | %.2fM params | %.1f MB",
            name, result["top1_acc"], fps, result["params_M"], size_mb,
        )

    if output_dir:
        _save_comparison(results, output_dir)

    return results


def _save_comparison(results: list[dict], output_dir: Path) -> None:
    """Save results as CSV and bar plot."""
    import csv
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison_report.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    logger.info("Comparison CSV → %s", csv_path)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    names = [r["backbone"] for r in results]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    axes[0].bar(names, [r["top1_acc"] for r in results], color=colors)
    axes[0].set_title("Top-1 Accuracy (%)")
    axes[0].set_ylim(0, 100)

    axes[1].bar(names, [r["fps"] for r in results], color=colors)
    axes[1].set_title("Inference Speed (FPS)")

    axes[2].bar(names, [r["params_M"] for r in results], color=colors)
    axes[2].set_title("Trainable Parameters (M)")

    plt.suptitle("DETR-VSL Backbone Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plot_path = output_dir / "comparison_report.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    logger.info("Comparison plot → %s", plot_path)
