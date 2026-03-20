"""
scripts/predict.py
Predict VSL sign from a video file or webcam (single shot).

Usage
-----
    uv run python scripts/predict.py \\
        --video Dataset/Videos/D0001N.mp4 \\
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

from vsl.inference.predictor import VSLPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict VSL sign from video")
    parser.add_argument("--video", required=True, help="Path to .mp4 video")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pth path")
    parser.add_argument("--encoder", required=True, help="label_encoder.json path")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    base_cfg = OmegaConf.load("configs/base.yaml")
    cfg = OmegaConf.merge(base_cfg, OmegaConf.load(args.config))

    predictor = VSLPredictor.from_checkpoint(
        checkpoint_path=args.checkpoint,
        encoder_path=args.encoder,
        model_cfg=cfg,
        n_frames=cfg.data.n_frames,
        img_size=cfg.data.img_size,
        confidence_threshold=args.threshold,
    )

    result = predictor.predict(args.video)

    print("\n── Prediction ────────────────────────────")
    print(f"  Video      : {Path(args.video).name}")
    print(f"  Label      : {result['label']}")
    print(f"  Confidence : {result['confidence']:.4f}  {'✅' if result['above_threshold'] else '⚠️'}")
    print("\n  Top-5:")
    for i, (lbl, conf) in enumerate(result["top5"], 1):
        print(f"    {i}. {lbl:<40} {conf:.4f}")
    print("─────────────────────────────────────────")


if __name__ == "__main__":
    main()
