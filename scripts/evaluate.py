"""
scripts/evaluate.py
Evaluate a trained DETR-VSL checkpoint on the test set.

Usage
-----
    uv run python scripts/evaluate.py \\
        --config configs/resnet50.yaml \\
        --checkpoint outputs/resnet50/checkpoints/best.pth \\
        --encoder outputs/resnet50/label_encoder.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from omegaconf import OmegaConf

from vsl.data.datamodule import VSLDataModule
from vsl.data.label_encoder import LabelEncoder
from vsl.evaluation.evaluator import Evaluator
from vsl.models.detr_vsl import DETRVSLModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DETR-VSL checkpoint on test set")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder", required=True, help="Path to saved label_encoder.json")
    args = parser.parse_args()

    base_cfg = OmegaConf.load("configs/base.yaml")
    cfg = OmegaConf.merge(base_cfg, OmegaConf.load(args.config))

    encoder = LabelEncoder.load(args.encoder)
    model = DETRVSLModel.from_config(cfg, num_classes=encoder.num_classes)

    evaluator = Evaluator(model)
    Evaluator.load_checkpoint(model, args.checkpoint, evaluator.device)

    dm = VSLDataModule.from_config(cfg)
    dm.label_encoder = encoder
    dm.setup()

    metrics = evaluator.evaluate(dm.test_dataloader())
    print("\n── Test Results ──────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<15} {v:.4f}")
    print("─────────────────────────────────────────")


if __name__ == "__main__":
    main()
