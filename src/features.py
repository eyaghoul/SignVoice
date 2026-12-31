"""Feature preprocessing for MediaPipe landmark sequences."""

from __future__ import annotations

import numpy as np
import torch

try:
    from .config import FEATURE_DIM, N_FRAMES
except ImportError:
    from config import FEATURE_DIM, N_FRAMES


def resample_sequence(sequence: np.ndarray | list[np.ndarray], n_frames: int = N_FRAMES) -> np.ndarray:
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")

    array = np.asarray(sequence, dtype=np.float32)
    if array.size == 0:
        return np.zeros((n_frames, FEATURE_DIM), dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, FEATURE_DIM)
    if array.ndim != 2 or array.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected (frames, {FEATURE_DIM}), got {array.shape}")
    if array.shape[0] == n_frames:
        return array.copy()

    source = np.linspace(0.0, 1.0, array.shape[0], dtype=np.float32)
    target = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    return np.asarray(
        np.column_stack([
            np.interp(target, source, array[:, index])
            for index in range(FEATURE_DIM)
        ]),
        dtype=np.float32,
    )


def normalize_sequence(sequence: np.ndarray | list[np.ndarray]) -> np.ndarray:
    array = np.asarray(sequence, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, FEATURE_DIM)

    points = array.reshape(array.shape[0], -1, 3).copy()
    pose_start = 42
    for frame_points in points:
        valid = np.any(frame_points != 0.0, axis=1)
        if not np.any(valid):
            continue

        valid_xy = frame_points[valid, :2]
        pose_points = frame_points[pose_start:]
        pose_valid = np.any(pose_points != 0.0, axis=1)
        center = (
            np.mean(pose_points[pose_valid, :2], axis=0)
            if np.any(pose_valid)
            else np.mean(valid_xy, axis=0)
        )
        frame_points[valid, :2] -= center

        scale = float(np.ptp(valid_xy, axis=0).max())
        if np.any(pose_valid) and pose_points.shape[0] > 12:
            left = pose_points[11, :2]
            right = pose_points[12, :2]
            if np.any(left) and np.any(right):
                shoulder_scale = float(np.linalg.norm(left - right))
                if shoulder_scale > 1e-6:
                    scale = shoulder_scale
        if scale > 1e-6:
            frame_points[valid, :2] /= scale

    return np.nan_to_num(
        points.reshape(array.shape).astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def prepare_sequence(
    sequence: np.ndarray | list[np.ndarray],
    n_frames: int = N_FRAMES,
    normalize: bool = True,
) -> np.ndarray:
    resampled = resample_sequence(sequence, n_frames=n_frames)
    if normalize:
        resampled = normalize_sequence(resampled)
    return np.nan_to_num(resampled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def prepare_tensor(
    sequence: np.ndarray | list[np.ndarray],
    n_frames: int = N_FRAMES,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    array = prepare_sequence(sequence, n_frames=n_frames)
    return torch.from_numpy(array).unsqueeze(0).to(device=device, dtype=torch.float32)
