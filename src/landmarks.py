"""MediaPipe landmark extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

try:
    from .config import (
        FEATURE_DIM,
        HOLISTIC_MODEL_PATH,
        MEDIAPIPE_MIN_FACE_CONFIDENCE,
        MEDIAPIPE_MIN_HAND_CONFIDENCE,
        MEDIAPIPE_MIN_POSE_CONFIDENCE,
    )
except ImportError:
    from config import (
        FEATURE_DIM,
        HOLISTIC_MODEL_PATH,
        MEDIAPIPE_MIN_FACE_CONFIDENCE,
        MEDIAPIPE_MIN_HAND_CONFIDENCE,
        MEDIAPIPE_MIN_POSE_CONFIDENCE,
    )


BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def _landmarks_to_vector(landmarks, expected_count: int) -> np.ndarray:
    if not landmarks or len(landmarks) != expected_count:
        return np.zeros(expected_count * 3, dtype=np.float32)
    return np.asarray(
        [[float(point.x), float(point.y), float(point.z)] for point in landmarks],
        dtype=np.float32,
    ).reshape(expected_count * 3)


def landmark_result_to_vector(left_hand, right_hand, pose) -> np.ndarray:
    vector = np.concatenate((
        _landmarks_to_vector(left_hand, 21),
        _landmarks_to_vector(right_hand, 21),
        _landmarks_to_vector(pose, 33),
    )).astype(np.float32)
    if vector.shape[0] != FEATURE_DIM:
        raise RuntimeError(
            f"Unexpected landmark dimension {vector.shape[0]}, expected {FEATURE_DIM}"
        )
    return vector


class LandmarkExtractor:
    def __init__(
        self,
        model_path: str | Path = HOLISTIC_MODEL_PATH,
        running_mode: RunningMode = RunningMode.VIDEO,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe Holistic model not found at {self.model_path}"
            )
        options = HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=running_mode,
            min_face_detection_confidence=MEDIAPIPE_MIN_FACE_CONFIDENCE,
            min_pose_detection_confidence=MEDIAPIPE_MIN_POSE_CONFIDENCE,
            min_hand_landmarks_confidence=MEDIAPIPE_MIN_HAND_CONFIDENCE,
        )
        self.landmarker = HolisticLandmarker.create_from_options(options)

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def detect_and_extract(self, frame_bgr: np.ndarray, timestamp_ms: int):
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("frame_bgr must be a non-empty image")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        vector = landmark_result_to_vector(
            getattr(result, "left_hand_landmarks", None),
            getattr(result, "right_hand_landmarks", None),
            getattr(result, "pose_landmarks", None),
        )
        return vector, result


def draw_landmarks(frame_bgr: np.ndarray, result: object) -> np.ndarray:
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    for landmarks, color in (
        (getattr(result, "left_hand_landmarks", None), (0, 220, 0)),
        (getattr(result, "right_hand_landmarks", None), (0, 150, 255)),
        (getattr(result, "pose_landmarks", None), (220, 50, 180)),
    ):
        if not landmarks:
            continue
        for landmark in landmarks:
            cv2.circle(
                annotated,
                (int(float(landmark.x) * width), int(float(landmark.y) * height)),
                3,
                color,
                -1,
            )
    return annotated
