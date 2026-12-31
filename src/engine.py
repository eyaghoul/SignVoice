"""Temporal sign segmentation and recognition."""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch

try:
    from .config import (
        COOLDOWN_FRAMES,
        MIN_CONFIDENCE,
        PREDICTION_HISTORY_SIZE,
        SLIDE_STEP,
        WINDOW_SIZE,
    )
except ImportError:
    from config import (
        COOLDOWN_FRAMES,
        MIN_CONFIDENCE,
        PREDICTION_HISTORY_SIZE,
        SLIDE_STEP,
        WINDOW_SIZE,
    )

try:
    from .features import prepare_tensor
except ImportError:
    from features import prepare_tensor


class RecognitionEngine:
    def __init__(
        self,
        model: torch.nn.Module,
        classes: list[str] | tuple[str, ...],
        *,
        window_size: int = WINDOW_SIZE,
        slide_step: int = SLIDE_STEP,
        min_confidence: float = MIN_CONFIDENCE,
        stability_size: int = PREDICTION_HISTORY_SIZE,
        cooldown_frames: int = COOLDOWN_FRAMES,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.classes = list(classes)
        self.window_size = window_size
        self.slide_step = slide_step
        self.min_confidence = min_confidence
        self.stability_size = stability_size
        self.cooldown_frames = cooldown_frames
        self.device = torch.device(device)
        self.frame_buffer: list[np.ndarray] = []
        self.prediction_history: deque[str] = deque(maxlen=stability_size)
        self.cooldown = 0
        self.last_confirmed: str | None = None

    def reset(self) -> None:
        self.frame_buffer.clear()
        self.prediction_history.clear()
        self.cooldown = 0
        self.last_confirmed = None

    def predict_window(self, sequence: np.ndarray) -> dict:
        tensor = prepare_tensor(sequence, n_frames=self.window_size).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        top_index = int(np.argmax(probabilities))
        top_indices = np.argsort(probabilities)[::-1][:3]
        return {
            "word": self.classes[top_index],
            "confidence": float(probabilities[top_index]),
            "top3": [
                (self.classes[index], float(probabilities[index]))
                for index in top_indices
            ],
            "probabilities": probabilities,
        }

    def _stable_sign(self) -> str | None:
        if len(self.prediction_history) < self.stability_size:
            return None
        sign, count = Counter(self.prediction_history).most_common(1)[0]
        if not sign or sign not in self.classes:
            return None
        if count / self.stability_size < 0.6:
            return None
        return sign

    def add_frame(self, landmark_vector: np.ndarray) -> dict | None:
        self.frame_buffer.append(np.asarray(landmark_vector, dtype=np.float32))
        if len(self.frame_buffer) < self.window_size:
            return None

        sequence = np.asarray(self.frame_buffer[-self.window_size:])
        prediction = self.predict_window(sequence)

        if prediction["confidence"] >= self.min_confidence:
            self.prediction_history.append(prediction["word"])
        else:
            self.prediction_history.append("")

        del self.frame_buffer[: self.slide_step]
        if self.cooldown > 0:
            self.cooldown -= 1
            return None

        stable_sign = self._stable_sign()
        if stable_sign is None or stable_sign == self.last_confirmed:
            return None
        self.last_confirmed = stable_sign
        self.cooldown = self.cooldown_frames
        self.prediction_history.clear()
        return prediction


def iter_video_frames(video_path: str | Path) -> Iterator[tuple[np.ndarray, int]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or fps > 240:
        fps = 25.0
    frame_duration_ms = max(1, int(1000.0 / fps))
    timestamp_ms = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            yield frame, timestamp_ms
            timestamp_ms += frame_duration_ms
    finally:
        capture.release()
