"""
src/vsl/models/transformer/positional_encoding.py
Spatial and temporal positional encodings for the DETR-VSL transformer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding2D(nn.Module):
    """
    2-D sinusoidal positional encoding for spatial feature maps.

    Given an (H, W) feature map, produces a (H*W, d_model) additive encoding
    following the original DETR paper's sine-cosine scheme.
    """

    def __init__(self, d_model: int, temperature: float = 10_000.0) -> None:
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for 2D sinusoidal PE"
        self.d_model = d_model
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C, H, W) feature map  [only H, W are used for shape]

        Returns
        -------
        pos : (1, H*W, d_model) positional encoding (broadcastable over batch)
        """
        B, C, H, W = x.shape
        device = x.device

        dim_h = self.d_model // 2
        dim_w = self.d_model - dim_h

        omega_h = torch.arange(dim_h // 2, device=device).float()
        omega_h = self.temperature ** (2 * omega_h / dim_h)

        omega_w = torch.arange(dim_w // 2, device=device).float()
        omega_w = self.temperature ** (2 * omega_w / dim_w)

        y_pos = torch.arange(H, device=device).float().unsqueeze(1) / omega_h
        x_pos = torch.arange(W, device=device).float().unsqueeze(1) / omega_w

        # Each axis: [sin, cos] interleaved
        y_enc = torch.stack([y_pos.sin(), y_pos.cos()], dim=-1).flatten(1)  # (H, dim_h)
        x_enc = torch.stack([x_pos.sin(), x_pos.cos()], dim=-1).flatten(1)  # (W, dim_w)

        # Broadcast over grid
        y_grid = y_enc.unsqueeze(1).expand(H, W, -1)  # (H, W, dim_h)
        x_grid = x_enc.unsqueeze(0).expand(H, W, -1)  # (H, W, dim_w)

        pos = torch.cat([y_grid, x_grid], dim=-1)  # (H, W, d_model)
        pos = pos.view(1, H * W, self.d_model)  # (1, H*W, d_model)
        return pos


class LearnedPositionalEncoding1D(nn.Module):
    """
    Learned 1-D positional encoding for sequence length up to ``max_len``.
    Used for temporal positions (frame indices).
    """

    def __init__(self, d_model: int, max_len: int = 32) -> None:
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
        nn.init.trunc_normal_(self.pe.weight, std=0.02)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Returns
        -------
        (1, seq_len, d_model)
        """
        positions = torch.arange(seq_len, device=device)
        return self.pe(positions).unsqueeze(0)


class SinusoidalPositionalEncoding1D(nn.Module):
    """Sinusoidal 1-D PE; no learnable parameters."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Returns (1, seq_len, d_model)."""
        pos = torch.arange(seq_len, device=device).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, self.d_model, 2, device=device).float()
            * (-math.log(10_000.0) / self.d_model)
        )
        pe = torch.zeros(seq_len, self.d_model, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)
