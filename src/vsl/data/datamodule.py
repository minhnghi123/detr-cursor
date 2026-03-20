"""
src/vsl/data/datamodule.py
Orchestrates train/val/test splits and DataLoader construction for VSL data.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from vsl.data.dataset import VSLDataset, load_label_csv
from vsl.data.label_encoder import LabelEncoder
from vsl.data.transforms import get_train_transforms, get_val_transforms

logger = logging.getLogger(__name__)


class VSLDataModule:
    """
    High-level data manager that:

    1. Reads and parses ``label.csv``.
    2. Groups B/N/T regional variants of the same sign ID together.
    3. Performs a stratified 70 / 15 / 15 train / val / test split
       at the *sign-ID* level (prevents data leakage between splits).
    4. Constructs ``VSLDataset`` instances with the appropriate transforms.
    5. Returns ``DataLoader``s ready for training.

    Parameters
    ----------
    video_dir : str | Path
    label_csv : str | Path
    n_frames : int
    img_size : int
    train_ratio : float
    val_ratio : float
    batch_size : int
    num_workers : int
    cache_dir : str | Path | None
    seed : int
    pin_memory : bool
    drop_last : bool
    """

    def __init__(
        self,
        video_dir: str | Path,
        label_csv: str | Path,
        n_frames: int = 16,
        img_size: int = 224,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        batch_size: int = 8,
        num_workers: int = 4,
        cache_dir: str | Path | None = None,
        seed: int = 42,
        pin_memory: bool = True,
        drop_last: bool = True,
    ) -> None:
        self.video_dir = Path(video_dir)
        self.label_csv = Path(label_csv)
        self.n_frames = n_frames
        self.img_size = img_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.seed = seed
        self.pin_memory = pin_memory
        self.drop_last = drop_last

        # Populated by setup()
        self.label_encoder: LabelEncoder | None = None
        self._train_ds: VSLDataset | None = None
        self._val_ds: VSLDataset | None = None
        self._test_ds: VSLDataset | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Read CSV, fit encoder, split data, build datasets."""
        df = load_label_csv(self.label_csv)

        # Fit label encoder on all labels
        self.label_encoder = LabelEncoder().fit(df["label"].tolist())

        # Parse base sign ID from video filename (strips B/N/T suffix)
        df["sign_id"] = df["video"].apply(_extract_sign_id)

        # Split at sign-ID level (group all regional variants together)
        train_df, val_df, test_df = self._stratified_split(df)

        train_tf = get_train_transforms(self.img_size)
        val_tf = get_val_transforms(self.img_size)

        common_kwargs = dict(
            video_dir=self.video_dir,
            label_encoder=self.label_encoder,
            n_frames=self.n_frames,
            img_size=self.img_size,
            cache_dir=self.cache_dir,
        )

        self._train_ds = VSLDataset(train_df, transform=train_tf, **common_kwargs)
        self._val_ds = VSLDataset(val_df, transform=val_tf, **common_kwargs)
        self._test_ds = VSLDataset(test_df, transform=val_tf, **common_kwargs)

        logger.info(
            "Dataset splits — train: %d | val: %d | test: %d",
            len(train_df), len(val_df), len(test_df),
        )

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        self._ensure_setup()
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        self._ensure_setup()
        return DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        self._ensure_setup()
        return DataLoader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        self._ensure_setup()
        return self.label_encoder.num_classes  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _stratified_split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split at the sign-ID level so that B/N/T variants of the same sign
        always land in the same split bucket.

        Uses a deterministic shuffle based on ``self.seed``.
        """
        # Group records by sign_id
        grouped = df.groupby("sign_id")
        sign_ids = sorted(grouped.groups.keys())

        # Shuffle sign IDs reproducibly
        import random
        rng = random.Random(self.seed)
        rng.shuffle(sign_ids)

        n = len(sign_ids)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        train_ids = set(sign_ids[:n_train])
        val_ids = set(sign_ids[n_train : n_train + n_val])
        # test_ids = everything else

        train_df = df[df["sign_id"].isin(train_ids)].copy()
        val_df = df[df["sign_id"].isin(val_ids)].copy()
        test_df = df[~df["sign_id"].isin(train_ids | val_ids)].copy()

        return train_df, val_df, test_df

    def _ensure_setup(self) -> None:
        if self._train_ds is None:
            raise RuntimeError("Call datamodule.setup() before accessing DataLoaders.")

    @classmethod
    def from_config(cls, cfg) -> "VSLDataModule":  # type: ignore[return]
        """Convenience constructor from an OmegaConf DictConfig."""
        return cls(
            video_dir=cfg.data.video_dir,
            label_csv=cfg.data.label_file,
            n_frames=cfg.data.n_frames,
            img_size=cfg.data.img_size,
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            cache_dir=cfg.data.cache_dir,
            seed=cfg.project.seed,
            pin_memory=cfg.data.get("pin_memory", True),
            drop_last=cfg.data.get("drop_last", True),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Matches optional suffix B, N, or T (case-insensitive) before the extension
_REGIONAL_SUFFIX_RE = re.compile(r"^(.+?)([BNT])?(\.\w+)$", re.IGNORECASE)


def _extract_sign_id(filename: str) -> str:
    """
    Extract the base sign identifier, stripping regional (B/N/T) suffixes.

    Examples
    --------
    >>> _extract_sign_id("D0001B.mp4")
    'D0001'
    >>> _extract_sign_id("W00004N.mp4")
    'W00004'
    >>> _extract_sign_id("D0002.mp4")
    'D0002'
    """
    stem = Path(filename).stem  # e.g. "D0001B"
    match = re.match(r"^(.*?)(B|N|T)$", stem, re.IGNORECASE)
    if match:
        return match.group(1)
    return stem
