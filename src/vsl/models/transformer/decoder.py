"""
src/vsl/models/transformer/decoder.py
Transformer Decoder for the DETR-VSL model (cross-attention on sign queries).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vsl.models.transformer.encoder import _build_ffn


class TransformerDecoderLayer(nn.Module):
    """
    One Transformer Decoder layer:
    self-attn on queries → cross-attn with encoder memory → FFN.
    """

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
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = _build_ffn(d_model, dim_feedforward, dropout, activation)
        self.dropout = nn.Dropout(dropout)
        self.normalize_before = normalize_before

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        tgt : (B, Q, d_model)  — Q learnable sign queries
        memory : (B, S, d_model)  — encoder output
        pos : (1, S, d_model)  — spatial-temporal PE of memory
        query_pos : (1, Q, d_model)  — PE added to queries (optional)

        Returns
        -------
        (B, Q, d_model)
        """
        if self.normalize_before:
            return self._forward_pre(tgt, memory, pos, query_pos)
        return self._forward_post(tgt, memory, pos, query_pos)

    def _forward_post(self, tgt, memory, pos, qpos):
        # Self-attention on queries
        q = k = tgt + (qpos if qpos is not None else 0)
        attn, _ = self.self_attn(q, k, tgt)
        tgt = self.norm1(tgt + self.dropout(attn))

        # Cross-attention: queries attend to encoder memory
        q = tgt + (qpos if qpos is not None else 0)
        k = memory + (pos if pos is not None else 0)
        attn, _ = self.cross_attn(q, k, memory)
        tgt = self.norm2(tgt + self.dropout(attn))

        # FFN
        tgt = self.norm3(tgt + self.dropout(self.ffn(tgt)))
        return tgt

    def _forward_pre(self, tgt, memory, pos, qpos):
        tgt2 = self.norm1(tgt)
        q = k = tgt2 + (qpos if qpos is not None else 0)
        attn, _ = self.self_attn(q, k, tgt2)
        tgt = tgt + self.dropout(attn)

        tgt2 = self.norm2(tgt)
        q = tgt2 + (qpos if qpos is not None else 0)
        k = memory + (pos if pos is not None else 0)
        attn, _ = self.cross_attn(q, k, memory)
        tgt = tgt + self.dropout(attn)

        tgt2 = self.norm3(tgt)
        tgt = tgt + self.dropout(self.ffn(tgt2))
        return tgt


class TransformerDecoder(nn.Module):
    """
    Stack of ``num_layers`` decoder layers with learnable sign-query embeddings.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        num_queries: int = 1,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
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
        self.norm = nn.LayerNorm(d_model)

        # Learnable sign-query embeddings: (num_queries, d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)

    def forward(
        self,
        memory: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        memory : (B, S, d_model)  — transformer encoder output
        pos : (1, S, d_model)  — positional encoding for memory tokens

        Returns
        -------
        (B, Q, d_model)  — Q decoder outputs (one per query)
        """
        B = memory.size(0)
        # Initialise query targets to zeros; query_pos = learnable embedding
        query_pos = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # (B, Q, d)
        tgt = torch.zeros_like(query_pos)

        for layer in self.layers:
            tgt = layer(tgt, memory, pos=pos, query_pos=query_pos)

        return self.norm(tgt)
