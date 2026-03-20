"""
src/vsl/inference/realtime.py
Real-time webcam Vietnamese Sign Language recognition.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from vsl.inference.postprocessing import TemporalSmoother
from vsl.inference.predictor import VSLPredictor

logger = logging.getLogger(__name__)


class RealTimeVSLRecognizer:
    """
    Captures webcam frames, batches them into a sliding-window clip,
    runs the DETR-VSL model, and overlays the prediction on screen.

    Parameters
    ----------
    predictor : VSLPredictor
    n_frames : int — clip length fed to the model
    camera_index : int — OpenCV camera index
    smoothing_window : int — temporal majority-vote window
    fps_target : int — target FPS (model inference rate)
    """

    def __init__(
        self,
        predictor: VSLPredictor,
        n_frames: int = 16,
        camera_index: int = 0,
        smoothing_window: int = 5,
        fps_target: int = 10,
    ) -> None:
        self.predictor = predictor
        self.n_frames = n_frames
        self.camera_index = camera_index
        self.smoother = TemporalSmoother(smoothing_window)
        self.frame_interval = 1.0 / fps_target

    def run(self) -> None:
        """Start the real-time recognition loop. Press 'q' to quit."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        frame_buffer: deque[np.ndarray] = deque(maxlen=self.n_frames)
        current_label = "—"
        current_conf = 0.0
        last_inference = 0.0

        logger.info("Real-time VSL recognition started. Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Resize and buffer
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (self.predictor.img_size, self.predictor.img_size))
                frame_buffer.append(resized)

                now = time.time()
                # Run inference when buffer is full and enough time has elapsed
                if len(frame_buffer) == self.n_frames and (now - last_inference) >= self.frame_interval:
                    frames_np = np.stack(list(frame_buffer), axis=0)  # (T, H, W, 3)
                    result = self._infer_from_frames(frames_np)
                    smoothed = self.smoother.update(result["label"])
                    current_label = smoothed
                    current_conf = result["confidence"]
                    last_inference = now

                # Overlay on original frame
                display = frame.copy()
                self._draw_overlay(display, current_label, current_conf)
                cv2.imshow("DETR-VSL Real-Time Recognition", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Real-time VSL recognition stopped.")

    def _infer_from_frames(self, frames_np: np.ndarray) -> dict:
        """Run model inference on a pre-loaded numpy frame buffer."""
        transform = self.predictor.transform
        tensors = [transform(frames_np[t]) for t in range(self.n_frames)]
        clip = torch.stack(tensors, dim=0).unsqueeze(0).to(self.predictor.device)

        with torch.no_grad():
            import torch.nn.functional as F
            logits = self.predictor.model(clip)
            probs = F.softmax(logits, dim=-1)[0]

        top = probs.argmax().item()
        return {
            "label": self.predictor.label_encoder.decode(int(top)),
            "confidence": float(probs[top]),
        }

    @staticmethod
    def _draw_overlay(frame: np.ndarray, label: str, confidence: float) -> None:
        """Draw the prediction label + confidence bar onto the frame."""
        h, w = frame.shape[:2]

        # Background bar
        cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)

        # Label text (using Latin approximation for display — full Unicode needs PIL)
        conf_pct = int(confidence * 100)
        text = f"{label}  ({conf_pct}%)"
        cv2.putText(
            frame, text, (15, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA,
        )

        # Confidence bar
        bar_w = int((w - 30) * confidence)
        bar_color = (0, 200, 0) if confidence >= 0.6 else (0, 140, 255)
        cv2.rectangle(frame, (15, h - 15), (15 + bar_w, h - 8), bar_color, -1)
