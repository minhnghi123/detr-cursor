"""
src/vsl/data/dataset.py
PyTorch Dataset for the Vietnamese Sign Language (VSL) video corpus.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from vsl.data.label_encoder import LabelEncoder
from vsl.data.video_utils import extract_frames

logger = logging.getLogger(__name__)


class VSLDataset(Dataset):
    """
    Dataset that loads VSL video clips and returns (frames_tensor, label_idx).

    Parameters
    ----------
    records : pd.DataFrame
        Must have columns ``video`` (filename) and ``label`` (raw string).
    video_dir : Path
        Root directory containing ``.mp4`` files.
    label_encoder : LabelEncoder
        Pre-fitted encoder used to map label strings → ints.
    transform : Callable | None
        Per-frame transform applied to each (H, W, 3) uint8 frame.
        Should return a (C, H, W) float32 Tensor.
    n_frames : int
        Number of frames to sample per clip.
    img_size : int
        Spatial size (H = W) after resizing inside ``extract_frames``.
    cache_dir : Path | None
        If provided, extracted frame arrays are cached on disk as pickle
        files for faster subsequent loads.
    """

    def __init__(
        self,
        records: pd.DataFrame,
        video_dir: Path,
        label_encoder: LabelEncoder,
        transform: Optional[Callable] = None,
        n_frames: int = 16,
        img_size: int = 224,
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.records = records.reset_index(drop=True)
        self.video_dir = Path(video_dir)
        self.label_encoder = label_encoder
        self.transform = transform
        self.n_frames = n_frames
        self.img_size = img_size
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.records.iloc[idx]
        video_name: str = row["video"]
        label_str: str = row["label"]
        label_idx: int = self.label_encoder.encode(label_str)

        frames = self._load_frames(video_name)

        if self.transform is not None:
            # Apply transform to each frame independently, stack → (T, C, H, W)
            tensors = [self.transform(frames[t]) for t in range(self.n_frames)]
            clip_tensor = torch.stack(tensors, dim=0)  # (T, C, H, W)
        else:
            # Raw: convert to float32 (T, C, H, W) in [0, 1]
            clip_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

        return clip_tensor, label_idx

    # ------------------------------------------------------------------
    # Frame loading (with disk cache)
    # ------------------------------------------------------------------

    def _load_frames(self, video_name: str) -> np.ndarray:
        """
        Load frames from cache if available, otherwise extract and cache.
        Returns (T, H, W, 3) uint8 numpy array.
        """
        if self.cache_dir is not None:
            cache_path = self._cache_path(video_name)
            if cache_path.exists():
                with open(cache_path, "rb") as f:
                    return pickle.load(f)

        video_path = self.video_dir / video_name
        frames = extract_frames(video_path, n_frames=self.n_frames, img_size=self.img_size)

        if self.cache_dir is not None:
            with open(self._cache_path(video_name), "wb") as f:
                pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)

        return frames

    def _cache_path(self, video_name: str) -> Path:
        """
        Deterministic cache file path based on video name + params.
        Hash encodes (video_name, n_frames, img_size) to avoid stale caches.
        """
        key = f"{video_name}|{self.n_frames}|{self.img_size}"
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        stem = Path(video_name).stem
        return self.cache_dir / f"{stem}_{digest}.pkl"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def class_names(self) -> list[str]:
        return self.label_encoder.classes

    def __repr__(self) -> str:
        return (
            f"VSLDataset(n={len(self)}, n_frames={self.n_frames}, "
            f"img_size={self.img_size}, classes={self.label_encoder.num_classes})"
        )


# ---------------------------------------------------------------------------
# Label CSV loader
# ---------------------------------------------------------------------------


def load_label_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Read and normalise the VSL label CSV.

    Expected columns: ``ID``, ``VIDEO``, ``LABEL``.
    Returns a DataFrame with lower-cased column names and stripped strings.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]
    df["video"] = df["video"].str.strip()
    df["label"] = df["label"].str.strip()
    # Drop rows with missing video or label
    df = df.dropna(subset=["video", "label"]).reset_index(drop=True)
    logger.info("Loaded label CSV: %d records from %s", len(df), csv_path.name)
    return df
