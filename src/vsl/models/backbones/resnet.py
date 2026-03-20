"""
src/vsl/models/backbones/resnet.py
ResNet-50 backbone wrapper for the DETR-VSL model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


class ResNetBackbone(nn.Module):
    """
    ResNet-50 feature extractor.

    Returns the spatial feature map from ``layer4`` (stride-32 w.r.t. input).
    Output channels: **2048**.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet-1k pretrained weights when True.
    """

    OUT_CHANNELS: int = 2048

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.resnet50(weights=weights)

        # Remove global average pool and FC — keep spatial feature map
        self.body = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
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
        Tensor (B, 2048, H/32, W/32)
        """
        return self.body(x)
