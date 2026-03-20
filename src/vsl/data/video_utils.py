"""
src/vsl/data/video_utils.py
Low-level video reading and frame extraction utilities.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract_frames(
    video_path: str | Path,
    n_frames: int = 16,
    img_size: int = 224,
) -> np.ndarray:
    """
    Extract ``n_frames`` uniformly-spaced frames from a video file.

    Parameters
    ----------
    video_path:
        Absolute path to an ``.mp4`` (or any OpenCV-supported) video file.
    n_frames:
        Number of frames to sample.  If the video has fewer frames than
        ``n_frames``, frames are repeated to fill the tensor.
    img_size:
        Each frame is resized to ``(img_size, img_size)`` in BGR→RGB order.

    Returns
    -------
    np.ndarray
        Shape ``(n_frames, img_size, img_size, 3)``, dtype ``uint8``, RGB.

    Raises
    ------
    FileNotFoundError
        If ``video_path`` does not exist.
    RuntimeError
        If OpenCV cannot open the video file.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {video_path}")

    # Uniformly sample frame indices
    indices = _uniform_sample_indices(total_frames, n_frames)

    frames: list[np.ndarray] = []
    prev_idx = -1
    for idx in indices:
        if idx != prev_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            prev_idx = idx
        ret, frame = cap.read()
        if not ret:
            # Fall back: reuse last successfully read frame
            if frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((img_size, img_size, 3), dtype=np.uint8))
            logger.warning("Failed to read frame %d from %s", idx, video_path.name)
            continue

        # BGR → RGB, then resize
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        frames.append(frame_resized)

    cap.release()

    # Safety: pad/trim to exactly n_frames
    while len(frames) < n_frames:
        frames.append(frames[-1].copy())
    frames = frames[:n_frames]

    return np.stack(frames, axis=0)  # (T, H, W, 3)


def get_video_metadata(video_path: str | Path) -> dict:
    """Return basic metadata (fps, total_frames, duration_s, width, height)."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    meta["duration_s"] = meta["total_frames"] / max(meta["fps"], 1.0)
    cap.release()
    return meta


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _uniform_sample_indices(total: int, n: int) -> list[int]:
    """
    Return ``n`` indices uniformly covering ``[0, total-1]``.
    Uses linspace so endpoints are always included.
    """
    if n == 1:
        return [total // 2]
    step = (total - 1) / (n - 1)
    return [round(step * i) for i in range(n)]
