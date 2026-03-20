"""tests/test_model.py — Forward pass shape tests for all 3 backbones."""

from __future__ import annotations

import pytest
import torch

from vsl.models.detr_vsl import DETRVSLModel


NUM_CLASSES = 10
BATCH = 2
T = 4       # Reduced for fast tests
H = W = 64  # Small spatial size for fast tests


def _make_model(backbone: str) -> DETRVSLModel:
    return DETRVSLModel(
        num_classes=NUM_CLASSES,
        backbone_name=backbone,
        pretrained=False,          # Don't download weights in CI
        d_model=64,                # Smaller than prod for speed
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_queries=1,
        dim_feedforward=128,
        n_frames=T,
    )


def _dummy_clip(batch: int = BATCH) -> torch.Tensor:
    return torch.randn(batch, T, 3, H, W)


class TestDETRVSLForwardPass:
    @pytest.mark.parametrize("backbone", ["resnet50", "mobilenetv3_large"])
    def test_output_shape(self, backbone: str):
        model = _make_model(backbone)
        model.eval()
        with torch.no_grad():
            clip = _dummy_clip()
            logits = model(clip)
        assert logits.shape == (BATCH, NUM_CLASSES), (
            f"Expected ({BATCH}, {NUM_CLASSES}), got {logits.shape}"
        )

    @pytest.mark.parametrize("backbone", ["resnet50"])
    def test_single_item(self, backbone: str):
        model = _make_model(backbone)
        model.eval()
        with torch.no_grad():
            clip = _dummy_clip(batch=1)
            logits = model(clip)
        assert logits.shape == (1, NUM_CLASSES)

    def test_parameter_count_dict(self):
        model = _make_model("resnet50")
        params = model.count_parameters()
        assert "backbone" in params
        assert "total" in params
        assert params["total"] > 0

    def test_no_nan_outputs(self):
        model = _make_model("resnet50")
        model.eval()
        with torch.no_grad():
            logits = model(_dummy_clip())
        assert not torch.isnan(logits).any(), "NaN in output logits"
        assert not torch.isinf(logits).any(), "Inf in output logits"
