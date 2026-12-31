"""
extract_features.py
-------------------
Runs MediaPipe HolisticLandmarker on every downloaded video and saves
the keypoint sequence as a .npy file under data/processed/landmarks/.

Output per video:
  - Shape: (N_FRAMES, FEATURE_DIM)
  - N_FRAMES = 30  (fixed via uniform sampling)
  - FEATURE_DIM = 225
      left_hand : 21 landmarks × 3 (x, y, z) = 63
      right_hand: 21 landmarks × 3             = 63
      pose      : 33 landmarks × 3             = 99
      total = 225

After processing all videos, writes:
  data/processed/features_index.json

NOTE on MediaPipe 1.5.0 VIDEO mode:
  The HolisticLandmarker in VIDEO mode requires timestamps to be
  monotonically increasing for the lifetime of the object. We therefore
  use ONE shared landmarker across all videos and maintain a global
  timestamp counter, advancing it by at least 1 second between videos.
"""

import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "raw" / "videos"
LANDMARK_DIR = ROOT / "data" / "processed" / "landmarks"
METADATA_PATH = ROOT / "data" / "processed" / "selected_metadata.json"
REPORT_PATH = ROOT / "data" / "processed" / "download_report.json"
INDEX_PATH = ROOT / "data" / "processed" / "features_index.json"
MODEL_PATH = ROOT / "models" / "holistic_landmarker.task"

LANDMARK_DIR.mkdir(parents=True, exist_ok=True)

# ── constants ──────────────────────────────────────────────────────────────────
N_FRAMES = 30          # fixed temporal length after resampling
N_LEFT = 21 * 3        # 63
N_RIGHT = 21 * 3       # 63
N_POSE = 33 * 3        # 99
FEATURE_DIM = N_LEFT + N_RIGHT + N_POSE   # 225

# ── mediapipe setup ────────────────────────────────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def build_landmarker() -> HolisticLandmarker:
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        min_face_detection_confidence=0.3,
        min_pose_detection_confidence=0.3,
        min_hand_landmarks_confidence=0.3,
    )
    return HolisticLandmarker.create_from_options(options)


# ── feature helpers ────────────────────────────────────────────────────────────
def landmarks_to_array(result) -> np.ndarray:
    """
    Flatten a HolisticLandmarkerResult into a float32 vector of FEATURE_DIM.

    In mediapipe 1.5.0 Tasks API:
      - left_hand_landmarks  → list[NormalizedLandmark] len=21, or []
      - right_hand_landmarks → list[NormalizedLandmark] len=21, or []
      - pose_landmarks       → list[NormalizedLandmark] len=33, or []
    Each NormalizedLandmark has .x, .y, .z attributes.
    """
    def hand_to_vec(lm_list, expected=21):
        if lm_list and len(lm_list) == expected:
            return np.array([[l.x, l.y, l.z] for l in lm_list],
                            dtype=np.float32).flatten()
        return np.zeros(expected * 3, dtype=np.float32)

    left = hand_to_vec(result.left_hand_landmarks, 21)
    right = hand_to_vec(result.right_hand_landmarks, 21)
    pose = hand_to_vec(result.pose_landmarks, 33)
    return np.concatenate([left, right, pose])


def normalize_sequence(frames: list) -> np.ndarray:
    """Resample variable-length list of frame vectors to exactly N_FRAMES."""
    n = len(frames)
    if n == 0:
        return np.zeros((N_FRAMES, FEATURE_DIM), dtype=np.float32)
    arr = np.stack(frames)   # (n, FEATURE_DIM)
    if n == N_FRAMES:
        return arr
    indices = np.linspace(0, n - 1, N_FRAMES).astype(int)
    return arr[indices]


# ── per-video extraction ───────────────────────────────────────────────────────
def extract_video(
    video_path: Path,
    landmarker: HolisticLandmarker,
    global_ts_ms: int,
) -> tuple[np.ndarray | None, int]:
    """
    Extract keypoint sequence from one video.

    Parameters
    ----------
    video_path   : path to the .mp4 file
    landmarker   : shared HolisticLandmarker instance (VIDEO mode)
    global_ts_ms : current global timestamp in ms (must keep increasing)

    Returns
    -------
    (sequence, next_global_ts_ms)
      sequence is ndarray (N_FRAMES, FEATURE_DIM) or None on failure.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, global_ts_ms + 60_000

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240:
        fps = 25.0
    frame_step_ms = max(1, int(1000.0 / fps))

    frames_data = []
    local_frame = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = global_ts_ms + local_frame * frame_step_ms
            result = landmarker.detect_for_video(mp_image, ts)

            frames_data.append(landmarks_to_array(result))
            local_frame += 1
    finally:
        cap.release()

    # Advance global clock past this video + 1-second gap
    next_ts = global_ts_ms + local_frame * frame_step_ms + 1_000

    if len(frames_data) < 2:
        return None, next_ts

    return normalize_sequence(frames_data), next_ts


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    # Load metadata and download report (WLASL videos)
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    with open(REPORT_PATH, encoding="utf-8") as f:
        report = json.load(f)

    downloaded_ids = set(str(v) for v in report["successful"])
    to_process = [m for m in metadata if str(m["video_id"]) in downloaded_ids]

    # Also pick up self-recorded videos from data/raw/videos/recorded/<sign>/
    with open(ROOT / "data" / "selected_words.json", encoding="utf-8-sig") as f:
        selected_words = json.load(f)

    recorded_dir = VIDEO_DIR / "recorded"
    if recorded_dir.exists():
        for sign, label in selected_words.items():
            sign_dir = recorded_dir / sign
            if not sign_dir.exists():
                continue
            for mp4 in sorted(sign_dir.glob("*.mp4")):
                # Use filename stem as video_id with "rec_" prefix
                vid_id = f"rec_{mp4.stem}"
                to_process.append({
                    "video_id": vid_id,
                    "word":     sign,
                    "label":    label,
                    "split":    "train",   # own recordings always go to train
                    "_path":    mp4,       # direct path, skip VIDEO_DIR lookup
                })

    print(f"Videos to process : {len(to_process)}")
    print(f"Output directory  : {LANDMARK_DIR}\n")

    features_index = {}
    success = 0
    skipped = 0
    failed = 0
    global_ts_ms = 0  # ever-increasing timestamp across the whole session

    with build_landmarker() as landmarker:
        for i, entry in enumerate(to_process, 1):
            vid_id = str(entry["video_id"])
            word = entry["word"]
            label = entry["label"]
            split = entry["split"]
            out_path = LANDMARK_DIR / f"{vid_id}.npy"

            if out_path.exists():
                features_index[vid_id] = {
                    "word": word, "label": label,
                    "split": split,
                    "file": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                    "source": "recorded" if vid_id.startswith("rec_") else "wlasl",
                }
                skipped += 1
                global_ts_ms += 60_000   # advance clock even for skipped videos
                print(f"[{i:3}/{len(to_process)}] SKIP  {vid_id}  ({word})")
                continue

            video_path = entry.get("_path") or VIDEO_DIR / f"{vid_id}.mp4"
            if not video_path.exists():
                failed += 1
                global_ts_ms += 60_000
                print(f"[{i:3}/{len(to_process)}] MISS  {vid_id}  ({word})")
                continue

            try:
                seq, global_ts_ms = extract_video(
                    video_path, landmarker, global_ts_ms
                )
            except Exception as e:
                failed += 1
                global_ts_ms += 60_000
                print(f"[{i:3}/{len(to_process)}] ERR   {vid_id}  ({word}) — {e}")
                continue

            if seq is None:
                failed += 1
                print(f"[{i:3}/{len(to_process)}] FAIL  {vid_id}  ({word}) — no frames")
                continue

            np.save(out_path, seq)
            features_index[vid_id] = {
                "word": word, "label": label,
                "split": split,
                "file": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                "source": "recorded" if vid_id.startswith("rec_") else "wlasl",
            }
            success += 1
            print(f"[{i:3}/{len(to_process)}] OK    {vid_id}  ({word})  {seq.shape}")

    # Save index
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(features_index, f, indent=4)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Extracted : {success}")
    print(f"Skipped   : {skipped}  (already done)")
    print(f"Failed    : {failed}")
    print(f"Index     : {INDEX_PATH}")

    from collections import Counter
    counts = Counter(v["word"] for v in features_index.values())
    print("\nSamples per class:")
    for word, count in sorted(counts.items()):
        print(f"  {word:12} {count}")


if __name__ == "__main__":
    main()
