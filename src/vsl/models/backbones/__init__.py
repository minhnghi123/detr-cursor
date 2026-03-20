"""
src/vsl/models/backbones/__init__.py
Factory for creating backbone feature extractors by name.
"""

from __future__ import annotations

from vsl.models.backbones.efficientnet import EfficientNetBackbone
from vsl.models.backbones.mobilenet import MobileNetBackbone
from vsl.models.backbones.resnet import ResNetBackbone

_REGISTRY: dict[str, type] = {
    "resnet50": ResNetBackbone,
    "mobilenetv3_large": MobileNetBackbone,
    "efficientnet_b4": EfficientNetBackbone,
}


def get_backbone(name: str, pretrained: bool = True) -> ResNetBackbone | MobileNetBackbone | EfficientNetBackbone:
    """
    Instantiate a backbone by name.

    Parameters
    ----------
    name : str
        One of ``resnet50``, ``mobilenetv3_large``, ``efficientnet_b4``.
    pretrained : bool
        Whether to load ImageNet pretrained weights.

    Returns
    -------
    A backbone module with a ``forward(x) -> (feature_map, out_channels)`` interface.
    """
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown backbone '{name}'. Available: {list(_REGISTRY)}")
    return _REGISTRY[name](pretrained=pretrained)


__all__ = ["get_backbone", "ResNetBackbone", "MobileNetBackbone", "EfficientNetBackbone"]
