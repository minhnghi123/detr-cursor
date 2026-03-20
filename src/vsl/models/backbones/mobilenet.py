"""
src/vsl/models/backbones/mobilenet.py
MobileNetV3-Large backbone wrapper for the DETR-VSL model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V3_Large_Weights


class MobileNetBackbone(nn.Module):
    """
    MobileNetV3-Large feature extractor.

    Uses all feature layers up to (but not including) the classifier.
    The final adaptive-average-pool is removed so we keep a spatial map.
    Output channels: **960**.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet-1k pretrained weights when True.
    """

    OUT_CHANNELS: int = 960

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.mobilenet_v3_large(weights=weights)

        # ``features`` contains all MBConv blocks; the last block outputs 960 channels
        self.body = base.features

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
        Tensor (B, 960, H/32, W/32)
        """
        return self.body(x)
