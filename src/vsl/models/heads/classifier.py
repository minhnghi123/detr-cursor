"""
src/vsl/models/heads/classifier.py
Classification head mapping decoder output → class logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """
    Linear projection from transformer decoder output to class logits.

    For ``num_queries == 1`` (single-sign classification), we take the first
    (and only) query output and project to ``num_classes``.

    Parameters
    ----------
    d_model : int
        Input dimension (d_model of the transformer decoder).
    num_classes : int
        Number of VSL sign classes.
    dropout : float
        Dropout before the linear projection.
    """

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, num_classes)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, decoder_out: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        decoder_out : (B, Q, d_model)  — Q decoder query outputs

        Returns
        -------
        logits : (B, num_classes)  — use first query for classification
        """
        # Take the first query output (index 0) for classification
        feat = decoder_out[:, 0, :]        # (B, d_model)
        feat = self.norm(feat)
        feat = self.drop(feat)
        return self.proj(feat)             # (B, num_classes)
