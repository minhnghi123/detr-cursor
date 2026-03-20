"""
src/vsl/models/transformer/encoder.py
Standard Transformer Encoder stack for the DETR-VSL model.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TransformerEncoderLayer(nn.Module):
    """One layer of the Transformer Encoder: self-attn + FFN."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _build_ffn(d_model, dim_feedforward, dropout, activation)
        self.dropout = nn.Dropout(dropout)
        self.normalize_before = normalize_before

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        src : (B, S, d_model)
        src_key_padding_mask : (B, S) boolean mask
        pos : (1, S, d_model) positional encoding added to q and k

        Returns
        -------
        (B, S, d_model)
        """
        if self.normalize_before:
            return self._forward_pre(src, src_key_padding_mask, pos)
        return self._forward_post(src, src_key_padding_mask, pos)

    def _forward_post(self, src, mask, pos):
        q = k = src + (pos if pos is not None else 0)
        attn_out, _ = self.self_attn(q, k, src, key_padding_mask=mask)
        src = self.norm1(src + self.dropout(attn_out))
        src = self.norm2(src + self.dropout(self.ffn(src)))
        return src

    def _forward_pre(self, src, mask, pos):
        src2 = self.norm1(src)
        q = k = src2 + (pos if pos is not None else 0)
        attn_out, _ = self.self_attn(q, k, src2, key_padding_mask=mask)
        src = src + self.dropout(attn_out)
        src2 = self.norm2(src)
        src = src + self.dropout(self.ffn(src2))
        return src


class TransformerEncoder(nn.Module):
    """
    Stack of ``num_layers`` encoder layers.

    Encodes a sequence of (T * H * W) spatial-temporal tokens extracted from
    the backbone feature maps.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    normalize_before=normalize_before,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model) if normalize_before else nn.Identity()

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        src : (B, S, d_model)  — S = T * H * W flattened tokens
        pos : (1, S, d_model)  — positional encoding

        Returns
        -------
        (B, S, d_model)
        """
        out = src
        for layer in self.layers:
            out = layer(out, src_key_padding_mask, pos)
        return self.norm(out)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _build_ffn(d_model: int, dim_feedforward: int, dropout: float, activation: str) -> nn.Sequential:
    act_fn = nn.ReLU() if activation == "relu" else nn.GELU()
    return nn.Sequential(
        nn.Linear(d_model, dim_feedforward),
        act_fn,
        nn.Dropout(dropout),
        nn.Linear(dim_feedforward, d_model),
        nn.Dropout(dropout),
    )
