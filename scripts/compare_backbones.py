"""
scripts/compare_backbones.py
Run and compare all 3 backbone models side-by-side on the test set.

Requires pre-trained checkpoints for each backbone to exist. 

Usage
-----
    uv run python scripts/compare_backbones.py \\
        --resnet-ckpt   outputs/resnet50/checkpoints/best.pth \\
        --mobilenet-ckpt outputs/mobilenetv3/checkpoints/best.pth \\
        --efficientnet-ckpt outputs/efficientnet_b4/checkpoints/best.pth \\
        --encoder outputs/resnet50/label_encoder.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from omegaconf import OmegaConf

from vsl.data.datamodule import VSLDataModule
from vsl.data.label_encoder import LabelEncoder
from vsl.evaluation.comparison import run_backbone_comparison
from vsl.evaluation.evaluator import Evaluator
from vsl.models.detr_vsl import DETRVSLModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_model(config_path: str, checkpoint_path: str, encoder: LabelEncoder, device: torch.device):
    base_cfg = OmegaConf.load("configs/base.yaml")
    cfg = OmegaConf.merge(base_cfg, OmegaConf.load(config_path))
    model = DETRVSLModel.from_config(cfg, num_classes=encoder.num_classes)
    Evaluator.load_checkpoint(model, checkpoint_path, device)
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resnet-ckpt", required=True)
    parser.add_argument("--mobilenet-ckpt", required=True)
    parser.add_argument("--efficientnet-ckpt", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output-dir", default="outputs/comparison")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = LabelEncoder.load(args.encoder)

    resnet_model, resnet_cfg = load_model("configs/resnet50.yaml", args.resnet_ckpt, encoder, device)
    mobile_model, _ = load_model("configs/mobilenetv3.yaml", args.mobilenet_ckpt, encoder, device)
    effnet_model, _ = load_model("configs/efficientnet_b4.yaml", args.efficientnet_ckpt, encoder, device)

    # Use resnet config for data (they share label_csv path)
    dm = VSLDataModule.from_config(resnet_cfg)
    dm.label_encoder = encoder
    dm.setup()
    test_loader = dm.test_dataloader()

    backbone_models = {
        "ResNet-50": resnet_model,
        "MobileNetV3-L": mobile_model,
        "EfficientNet-B4": effnet_model,
    }

    results = run_backbone_comparison(
        backbone_models=backbone_models,
        test_loader=test_loader,
        device=device,
        n_frames=resnet_cfg.data.n_frames,
        output_dir=Path(args.output_dir),
    )

    print("\n── Backbone Comparison ───────────────────────────────────────")
    print(f"{'Backbone':<18} {'Top-1 %':>8} {'Top-5 %':>8} {'FPS':>7} {'Params M':>10} {'Size MB':>9}")
    print("─" * 65)
    for r in results:
        print(f"{r['backbone']:<18} {r['top1_acc']:>8.2f} {r['top5_acc']:>8.2f} {r['fps']:>7.1f} {r['params_M']:>10.2f} {r['size_mb']:>9.1f}")
    print("─" * 65)


if __name__ == "__main__":
    main()
