"""
scripts/train.py
CLI entry point for training a DETR-VSL model.

Usage
-----
    uv run python scripts/train.py --config configs/resnet50.yaml
    uv run python scripts/train.py --config configs/resnet50.yaml training.epochs=2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow importing vsl package from the src/ layout
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from omegaconf import OmegaConf

from vsl.data.datamodule import VSLDataModule
from vsl.models.detr_vsl import DETRVSLModel
from vsl.training.trainer import VSLTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DETR-VSL model")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dot-notation overrides, e.g. training.epochs=5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load base config, then overlay backbone-specific, then CLI overrides
    base_cfg = OmegaConf.load("configs/base.yaml")
    specific_cfg = OmegaConf.load(args.config)
    cli_cfg = OmegaConf.from_dotlist(args.overrides)
    cfg = OmegaConf.merge(base_cfg, specific_cfg, cli_cfg)

    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    # Data
    dm = VSLDataModule.from_config(cfg)
    dm.setup()

    # Save label encoder alongside the model output
    output_dir = Path(cfg.project.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = output_dir / "label_encoder.json"
    dm.label_encoder.save(encoder_path)
    logger.info("Label encoder saved → %s (%d classes)", encoder_path, dm.num_classes)

    # Model
    model = DETRVSLModel.from_config(cfg, num_classes=dm.num_classes)
    params = model.count_parameters()
    logger.info("Model: %s | total params: %sM", cfg.model.backbone,
                f"{params['total']/1e6:.2f}")

    # Trainer
    trainer = VSLTrainer.from_config(model, cfg, num_classes=dm.num_classes)
    history = trainer.fit(dm.train_dataloader(), dm.val_dataloader())

    logger.info(
        "Training complete. Best val top-1: %.4f",
        max(history.get("val/top1_acc", [0.0])),
    )


if __name__ == "__main__":
    main()
