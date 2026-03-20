"""tests/test_transforms.py -- Augmentation pipeline shape and type checks."""

from __future__ import annotations

import numpy as np
import torch
import pytest

from vsl.data.transforms import get_train_transforms, get_val_transforms, apply_video_transforms


IMG_SIZE = 64  # Small for speed


class TestTransforms:
    def _fake_frame(self, h=128, w=128) -> np.ndarray:
        return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    def test_train_transform_output_dtype(self):
        tf = get_train_transforms(IMG_SIZE)
        frame = self._fake_frame()
        out = tf(frame)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, IMG_SIZE, IMG_SIZE)
        assert out.dtype == torch.float32

    def test_val_transform_output_shape(self):
        tf = get_val_transforms(IMG_SIZE)
        frame = self._fake_frame()
        out = tf(frame)
        assert out.shape == (3, IMG_SIZE, IMG_SIZE)

    def test_transforms_produce_float(self):
        """Both train and val transforms should produce float32 tensors."""
        for tf in [get_train_transforms(IMG_SIZE), get_val_transforms(IMG_SIZE)]:
            out = tf(self._fake_frame())
            assert out.dtype == torch.float32

    def test_val_transform_normalized(self):
        """After ImageNet normalisation, values should NOT be in raw [0,1] range for any image."""
        tf = get_val_transforms(IMG_SIZE)
        # Use a fully white frame: (255, 255, 255)
        white_frame = np.full((128, 128, 3), 255, dtype=np.uint8)
        out = tf(white_frame)
        # 255/255 = 1.0; subtract mean [0.485, 0.456, 0.406] -> all positive
        # but at least one channel should differ from raw 1.0
        assert not torch.allclose(out, torch.ones_like(out)), "Normalization not applied"

    def test_apply_video_transforms(self):
        tf = get_val_transforms(IMG_SIZE)
        frames = np.random.randint(0, 255, (8, 128, 128, 3), dtype=np.uint8)
        clip = apply_video_transforms(frames, tf, consistent_flip=False)
        assert clip.shape == (8, 3, IMG_SIZE, IMG_SIZE)
