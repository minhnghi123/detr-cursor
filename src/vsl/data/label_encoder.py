"""
src/vsl/data/label_encoder.py
Maps raw Vietnamese VSL label strings ↔ integer class indices.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


class LabelEncoder:
    """
    Bidirectional mapping between string labels and integer indices.

    Example
    -------
    >>> enc = LabelEncoder()
    >>> enc.fit(["địa chỉ", "tỉnh", "nhân viên"])
    >>> enc.encode("tỉnh")
    1
    >>> enc.decode(2)
    'nhân viên'
    """

    def __init__(self) -> None:
        self._label2idx: dict[str, int] = {}
        self._idx2label: dict[int, str] = {}
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, labels: Iterable[str]) -> "LabelEncoder":
        """
        Build the vocabulary from an iterable of label strings.
        Sorts lexicographically for reproducibility.
        """
        unique = sorted(set(labels))
        self._label2idx = {lbl: idx for idx, lbl in enumerate(unique)}
        self._idx2label = {idx: lbl for lbl, idx in self._label2idx.items()}
        self._fitted = True
        logger.info("LabelEncoder fitted: %d unique classes", len(unique))
        return self

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------

    def encode(self, label: str) -> int:
        """Convert a label string to its integer index."""
        self._check_fitted()
        if label not in self._label2idx:
            raise KeyError(f"Unknown label: '{label}'. Call fit() with all labels first.")
        return self._label2idx[label]

    def encode_batch(self, labels: Iterable[str]) -> list[int]:
        """Encode a list of label strings."""
        return [self.encode(lbl) for lbl in labels]

    def decode(self, idx: int) -> str:
        """Convert an integer index back to its label string."""
        self._check_fitted()
        if idx not in self._idx2label:
            raise KeyError(f"Unknown index: {idx}")
        return self._idx2label[idx]

    def decode_batch(self, indices: Iterable[int]) -> list[str]:
        """Decode a list of integer indices."""
        return [self.decode(i) for i in indices]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        """Total number of unique classes."""
        self._check_fitted()
        return len(self._label2idx)

    @property
    def classes(self) -> list[str]:
        """Sorted list of all class label strings."""
        self._check_fitted()
        return [self._idx2label[i] for i in range(len(self._idx2label))]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save encoder mapping to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "label2idx": self._label2idx,
            "num_classes": self.num_classes,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("LabelEncoder saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "LabelEncoder":
        """Load encoder mapping from a JSON file."""
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        enc = cls()
        enc._label2idx = payload["label2idx"]
        enc._idx2label = {int(v): k for k, v in enc._label2idx.items()}
        enc._fitted = True
        logger.info("LabelEncoder loaded from %s (%d classes)", path, enc.num_classes)
        return enc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("LabelEncoder is not fitted. Call fit() first.")

    def __repr__(self) -> str:
        status = f"{self.num_classes} classes" if self._fitted else "unfitted"
        return f"LabelEncoder({status})"
