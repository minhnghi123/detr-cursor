"""tests/test_dataset.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from vsl.data.label_encoder import LabelEncoder
from vsl.data.dataset import VSLDataset, load_label_csv
from vsl.data.datamodule import _extract_sign_id
from vsl.data.video_utils import _uniform_sample_indices


# ── LabelEncoder tests ────────────────────────────────────────────────────────

class TestLabelEncoder:
    def test_fit_and_encode(self):
        enc = LabelEncoder().fit(["địa chỉ", "tỉnh", "nhân viên"])
        assert enc.num_classes == 3
        assert enc.encode("tỉnh") == 1  # sorted: "nhân viên"=0, "tỉnh"=1, "địa chỉ"=2
        # (lexicographic; just check roundtrip)
        for lbl in ["địa chỉ", "tỉnh", "nhân viên"]:
            assert enc.decode(enc.encode(lbl)) == lbl

    def test_unknown_label_raises(self):
        enc = LabelEncoder().fit(["a", "b"])
        with pytest.raises(KeyError):
            enc.encode("unknown")

    def test_save_load(self, tmp_path: Path):
        enc = LabelEncoder().fit(["xin chào", "cảm ơn"])
        enc.save(tmp_path / "enc.json")
        enc2 = LabelEncoder.load(tmp_path / "enc.json")
        assert enc2.num_classes == 2
        assert enc2.classes == enc.classes


# ── Sign-ID extraction ────────────────────────────────────────────────────────

class TestSignIdExtraction:
    @pytest.mark.parametrize("filename, expected", [
        ("D0001B.mp4", "D0001"),
        ("D0001N.mp4", "D0001"),
        ("D0001T.mp4", "D0001"),
        ("D0002.mp4",  "D0002"),
        ("W00004N.mp4", "W00004"),
        ("W00009B.mp4", "W00009"),
    ])
    def test_extract(self, filename, expected):
        assert _extract_sign_id(filename) == expected


# ── Uniform sampling ─────────────────────────────────────────────────────────

class TestUniformSampling:
    def test_always_n_indices(self):
        for n in [1, 4, 8, 16, 32]:
            indices = _uniform_sample_indices(100, n)
            assert len(indices) == n

    def test_first_and_last(self):
        idx = _uniform_sample_indices(total=100, n=4)
        assert idx[0] == 0
        assert idx[-1] == 99

    def test_single(self):
        assert _uniform_sample_indices(10, 1) == [5]


# ── VSLDataset (uses pre-built fake data, no real videos) ─────────────────────

class TestVSLDataset:
    def _make_fake_dataset(self, tmp_path, n_classes=3, n_samples=6):
        """Create a VSLDataset with stubbed __getitem__ so no video IO is needed."""
        labels = [f"sign_{i}" for i in range(n_classes)]
        records = pd.DataFrame({
            "video": [f"vid_{i}.mp4" for i in range(n_samples)],
            "label": [labels[i % n_classes] for i in range(n_samples)],
        })
        enc = LabelEncoder().fit(labels)
        ds = VSLDataset(records, video_dir=tmp_path, label_encoder=enc, n_frames=4, img_size=32)
        # Monkey-patch _load_frames to return random data (no real video)
        ds._load_frames = lambda name: np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8)
        return ds

    def test_len(self, tmp_path):
        ds = self._make_fake_dataset(tmp_path, n_samples=6)
        assert len(ds) == 6

    def test_getitem_shapes(self, tmp_path):
        import torch
        ds = self._make_fake_dataset(tmp_path)
        clip, label = ds[0]
        assert clip.shape == (4, 3, 32, 32)   # (T, C, H, W) float32 in [0,1]
        assert isinstance(label, int)
