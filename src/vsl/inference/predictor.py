"""
src/vsl/inference/predictor.py
Predict VSL signs from video files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from vsl.data.label_encoder import LabelEncoder
from vsl.data.transforms import get_val_transforms
from vsl.data.video_utils import extract_frames
from vsl.models.detr_vsl import DETRVSLModel

logger = logging.getLogger(__name__)


class VSLPredictor:
    """
    Load a trained DETRVSLModel checkpoint and predict VSL signs from video.

    Parameters
    ----------
    model : DETRVSLModel
    label_encoder : LabelEncoder
    device : torch.device | None
    n_frames : int
    img_size : int
    confidence_threshold : float
    """

    def __init__(
        self,
        model: DETRVSLModel,
        label_encoder: LabelEncoder,
        device: Optional[torch.device] = None,
        n_frames: int = 16,
        img_size: int = 224,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.label_encoder = label_encoder
        self.n_frames = n_frames
        self.img_size = img_size
        self.threshold = confidence_threshold
        self.transform = get_val_transforms(img_size)

    def predict(self, video_path: str | Path) -> dict:
        """
        Predict the most likely VSL sign from a video file.

        Parameters
        ----------
        video_path : str | Path

        Returns
        -------
        dict with keys:
            - ``label``      — predicted Vietnamese sign label
            - ``confidence`` — softmax probability of the top prediction
            - ``top5``       — list of (label, confidence) for top-5 predictions
            - ``above_threshold`` — True if confidence >= threshold
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        clip_tensor = self._preprocess(video_path)  # (1, T, C, H, W)

        with torch.no_grad():
            logits = self.model(clip_tensor)  # (1, num_classes)
            probs = F.softmax(logits, dim=-1)[0]  # (num_classes,)

        top5 = probs.topk(min(5, len(probs)))
        top5_results = [
            (self.label_encoder.decode(int(i)), float(p))
            for p, i in zip(top5.values, top5.indices)
        ]

        top_label, top_conf = top5_results[0]

        return {
            "label": top_label,
            "confidence": top_conf,
            "top5": top5_results,
            "above_threshold": top_conf >= self.threshold,
        }

    def _preprocess(self, video_path: Path) -> torch.Tensor:
        frames = extract_frames(video_path, n_frames=self.n_frames, img_size=self.img_size)
        tensors = [self.transform(frames[t]) for t in range(self.n_frames)]
        clip = torch.stack(tensors, dim=0).unsqueeze(0)  # (1, T, C, H, W)
        return clip.to(self.device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        encoder_path: str | Path,
        model_cfg,
        n_frames: int = 16,
        img_size: int = 224,
        confidence_threshold: float = 0.5,
        device: Optional[str] = None,
    ) -> "VSLPredictor":
        """Load predictor from a checkpoint file and saved label encoder."""
        encoder = LabelEncoder.load(encoder_path)
        model = DETRVSLModel.from_config(model_cfg, num_classes=encoder.num_classes)
        _device = torch.device(
            device if device and device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(checkpoint_path, map_location=_device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        return cls(
            model=model,
            label_encoder=encoder,
            device=_device,
            n_frames=n_frames,
            img_size=img_size,
            confidence_threshold=confidence_threshold,
        )
