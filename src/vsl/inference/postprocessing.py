"""
src/vsl/inference/postprocessing.py
Temporal smoothing and confidence-based postprocessing for real-time VSL.
"""

from __future__ import annotations

from collections import deque


class TemporalSmoother:
    """
    Majority-vote smoother over a sliding window of predictions.

    Parameters
    ----------
    window_size : int
        Number of recent predictions to consider.
    """

    def __init__(self, window_size: int = 5) -> None:
        self.window: deque[str] = deque(maxlen=window_size)

    def update(self, label: str) -> str:
        """Add a new prediction and return the majority-vote label."""
        self.window.append(label)
        return max(set(self.window), key=lambda x: list(self.window).count(x))

    def reset(self) -> None:
        self.window.clear()
