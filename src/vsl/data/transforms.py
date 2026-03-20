"""
src/vsl/data/transforms.py
Data augmentation pipelines for training and validation/test splits.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_train_transforms(img_size: int = 224) -> Callable:
    """
    Build the training augmentation pipeline for a *single* RGB frame.

    Applied independently to each frame in the temporal sequence so that
    spatial diversity is introduced while temporal structure is preserved.
    Colour-jitter parameters are mild to avoid pushing features out of
    the pre-trained ImageNet distribution.
    """
    return T.Compose(
        [
            T.ToPILImage(),
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            T.RandomGrayscale(p=0.05),
            T.ToTensor(),
            _imagenet_normalize(),
        ]
    )


def get_val_transforms(img_size: int = 224) -> Callable:
    """
    Build the deterministic validation/test pipeline for a *single* RGB frame.
    Uses centre-crop only — no randomness.
    """
    return T.Compose(
        [
            T.ToPILImage(),
            T.Resize(int(img_size * 1.143)),   # resize slightly larger then centre-crop
            T.CenterCrop(img_size),
            T.ToTensor(),
            _imagenet_normalize(),
        ]
    )


def apply_video_transforms(
    frames: np.ndarray,
    transform: Callable,
    consistent_flip: bool = True,
) -> torch.Tensor:
    """
    Apply a per-frame transform to a video clip (T, H, W, C) numpy array.

    Parameters
    ----------
    frames : (T, H, W, C) uint8 numpy array in RGB order
    transform : per-frame Callable → Tensor (C, H, W)
    consistent_flip :
        If True, re-use the same random horizontal flip decision for every
        frame in the clip (keeps temporal consistency).

    Returns
    -------
    Tensor of shape (T, C, H, W)
    """
    t = frames.shape[0]

    # Pre-decide a consistent flip flag so all frames flip the same way
    do_flip = consistent_flip and (torch.rand(1).item() > 0.5)

    processed: list[torch.Tensor] = []
    for i in range(t):
        frame_np = frames[i]  # (H, W, C) uint8
        tensor = transform(frame_np)  # (C, H, W) float32 normalised
        if do_flip and consistent_flip:
            tensor = TF.hflip(tensor)
        processed.append(tensor)

    return torch.stack(processed, dim=0)  # (T, C, H, W)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _imagenet_normalize() -> T.Normalize:
    """Standard ImageNet mean/std normalisation."""
    return T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
