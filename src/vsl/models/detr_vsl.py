"""
src/vsl/models/detr_vsl.py
Main DETR-VSL model: backbone -> projection -> encoder -> decoder -> head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from vsl.models.backbones import get_backbone
from vsl.models.heads.classifier import ClassificationHead
from vsl.models.transformer.decoder import TransformerDecoder
from vsl.models.transformer.encoder import TransformerEncoder
from vsl.models.transformer.positional_encoding import (
    SinusoidalPositionalEncoding2D,
    SinusoidalPositionalEncoding1D,
    LearnedPositionalEncoding1D,
)


class DETRVSLModel(nn.Module):
    """
    End-to-end DETR model adapted for Vietnamese Sign Language video classification.

    Pipeline
    --------
    1. **Backbone** -- Extracts spatial features per frame: (B*T, C_bb, H', W').
    2. **Input Projection** -- 1x1 conv maps backbone channels to d_model.
    3. **Positional Encoding** -- 2-D spatial sine-cos PE + 1-D temporal PE.
    4. **Transformer Encoder** -- Self-attention over (T * H' * W') tokens.
    5. **Transformer Decoder** -- Learnable sign queries attend to encoder memory.
    6. **Classification Head** -- Linear projection to num_classes logits.

    Parameters
    ----------
    num_classes : int
    backbone_name : str
    pretrained : bool
    d_model : int
    nhead : int
    num_encoder_layers : int
    num_decoder_layers : int
    num_queries : int  -- 1 for single-sign classification
    dim_feedforward : int
    dropout : float
    normalize_before : bool
    n_frames : int  -- temporal depth (T)
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_queries: int = 1,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        normalize_before: bool = False,
        n_frames: int = 16,
        temporal_pe: str = "sinusoidal",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_frames = n_frames

        # ---- Backbone -------------------------------------------------------
        self.backbone = get_backbone(backbone_name, pretrained=pretrained)
        backbone_channels = self.backbone.out_channels

        # ---- Input projection: backbone_channels -> d_model ------------------
        self.input_proj = nn.Sequential(
            nn.Conv2d(backbone_channels, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )

        # ---- Positional Encodings -------------------------------------------
        self.spatial_pe = SinusoidalPositionalEncoding2D(d_model)
        if temporal_pe == "learned":
            self.temporal_pe: nn.Module = LearnedPositionalEncoding1D(d_model, max_len=n_frames)
        else:
            self.temporal_pe = SinusoidalPositionalEncoding1D(d_model)

        # ---- Transformer Encoder/Decoder ------------------------------------
        self.encoder = TransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            normalize_before=normalize_before,
        )
        self.decoder = TransformerDecoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            num_queries=num_queries,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            normalize_before=normalize_before,
        )

        # ---- Classification Head --------------------------------------------
        self.head = ClassificationHead(d_model=d_model, num_classes=num_classes, dropout=dropout)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        clip : (B, T, C, H, W)  -- batch of video clips

        Returns
        -------
        logits : (B, num_classes)
        """
        B, T, C, H, W = clip.shape

        # 1. Reshape to (B*T, C, H, W) for backbone — use reshape (handles non-contiguous)
        frames = clip.reshape(B * T, C, H, W)

        # 2. Backbone feature extraction -> (B*T, C_bb, H', W')
        feat = self.backbone(frames)
        _, C_bb, Hp, Wp = feat.shape

        # 3. Project to d_model -> (B*T, d_model, H', W')
        proj = self.input_proj(feat)  # (B*T, d_model, H', W')

        # 4. Build positional encodings
        # Spatial: (1, H'*W', d_model)
        spa_pos = self.spatial_pe(proj)

        # Temporal: (1, T, d_model)
        tmp_pos = self.temporal_pe(T, feat.device)

        # 5. Flatten spatial dims -> (B*T, S, d_model) where S = H'*W'
        tokens = proj.flatten(2).permute(0, 2, 1).contiguous()  # (B*T, S, d_model)
        S = Hp * Wp

        # 6. Add frame-wise temporal PE — index each frame's representation
        #    tmp_pos shape: (1, T, d_model)
        #    Expand to (B, T, d_model), reshape to (B*T, d_model)
        tmp_pos_per_frame = tmp_pos.expand(B, -1, -1).reshape(B * T, self.d_model)
        # Broadcast over spatial positions: (B*T, 1, d_model) -> (B*T, S, d_model)
        tokens = tokens + tmp_pos_per_frame.unsqueeze(1)

        # 7. Merge temporal into sequence: (B*T, S, d_model) -> (B, T*S, d_model)
        tokens = tokens.reshape(B, T * S, self.d_model)

        # 8. Tile spatial PE across T frames -> (1, T*S, d_model)
        #    spa_pos: (1, S, d_model) -> repeat T times along dim 1
        spa_pos_tiled = spa_pos.repeat(1, T, 1)  # (1, T*S, d_model)

        # 9. Transformer encoder
        encoded = self.encoder(tokens, pos=spa_pos_tiled)  # (B, T*S, d_model)

        # 10. Transformer decoder (sign queries attend to encoder output)
        decoded = self.decoder(encoded, pos=spa_pos_tiled)  # (B, Q, d_model)

        # 11. Classification head
        logits = self.head(decoded)  # (B, num_classes)
        return logits

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict[str, int]:
        """Return parameter counts per sub-module."""
        def _count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters() if p.requires_grad)

        return {
            "backbone": _count(self.backbone),
            "input_proj": _count(self.input_proj),
            "encoder": _count(self.encoder),
            "decoder": _count(self.decoder),
            "head": _count(self.head),
            "total": _count(self),
        }

    @classmethod
    def from_config(cls, cfg: DictConfig, num_classes: int) -> "DETRVSLModel":
        """Construct model from OmegaConf DictConfig."""
        t_cfg = cfg.model.transformer
        return cls(
            num_classes=num_classes,
            backbone_name=cfg.model.backbone,
            pretrained=cfg.model.pretrained,
            d_model=t_cfg.d_model,
            nhead=t_cfg.nhead,
            num_encoder_layers=t_cfg.num_encoder_layers,
            num_decoder_layers=t_cfg.num_decoder_layers,
            num_queries=cfg.model.num_queries,
            dim_feedforward=t_cfg.dim_feedforward,
            dropout=t_cfg.dropout,
            normalize_before=t_cfg.normalize_before,
            n_frames=cfg.data.n_frames,
            temporal_pe=cfg.model.pos_encoding.temporal,
        )
