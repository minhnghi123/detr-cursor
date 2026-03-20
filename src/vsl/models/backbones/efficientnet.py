"""
src/vsl/models/backbones/efficientnet.py
EfficientNet-B4 backbone wrapper for the DETR-VSL model (via timm).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B4 feature extractor loaded via ``timm``.

    Returns the last convolutional feature map before global pooling.
    Output channels: **1792**.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet-1k pretrained weights from timm hub when True.
    """

    OUT_CHANNELS: int = 1792

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "timm is required for EfficientNet backbone. "
                "Install via: uv add timm"
            ) from e

        self.body = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            features_only=True,   # return intermediate feature maps
            out_indices=(4,),     # stage 4 — last feature stage, 1792 ch
        )

    @property
    def out_channels(self) -> int:
        return self.OUT_CHANNELS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor (B, C, H, W)

        Returns
        -------
        Tensor (B, 1792, H/32, W/32)
        """
        features = self.body(x)  # list of feature maps, we requested index 4
        return features[-1]
