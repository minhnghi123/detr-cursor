"""
scripts/realtime.py
Live webcam Vietnamese Sign Language recognition.

Usage
-----
    uv run python scripts/realtime.py \\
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
from vsl.inference.realtime import RealTimeVSLRecognizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time VSL recognition via webcam")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--smoothing", type=int, default=5)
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

    recognizer = RealTimeVSLRecognizer(
        predictor=predictor,
        n_frames=cfg.data.n_frames,
        camera_index=args.camera,
        smoothing_window=args.smoothing,
    )
    recognizer.run()


if __name__ == "__main__":
    main()
