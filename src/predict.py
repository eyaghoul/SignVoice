"""
predict.py
----------
Inference module shared by the Streamlit app and standalone scripts.

Loads the trained SignGRU model and MediaPipe HolisticLandmarker,
exposes predict_video() for file inference and run_webcam() for live mode.
"""

import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import load_checkpoint  # noqa: E402

MODEL_PATH    = ROOT / "models" / "best_model.pth"
HOLISTIC_MODEL = ROOT / "models" / "holistic_landmarker.task"

# ── feature constants (must match extract_features.py) ────────────────────────
N_FRAMES    = 30
FEATURE_DIM = 225

# ── mediapipe setup ────────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HolisticLandmarker    = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
RunningMode           = mp.tasks.vision.RunningMode


def _build_holistic(mode: RunningMode) -> HolisticLandmarker:
    opts = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HOLISTIC_MODEL)),
        running_mode=mode,
        min_face_detection_confidence=0.3,
        min_pose_detection_confidence=0.3,
        min_hand_landmarks_confidence=0.3,
    )
    return HolisticLandmarker.create_from_options(opts)


# ── load model ────────────────────────────────────────────────────────────────
def load_model(device: str = "cpu"):
    """Return (model, classes). Raises FileNotFoundError if checkpoint missing."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run  python src/train.py  first."
        )
    return load_checkpoint(MODEL_PATH, device=device)


# ── keypoint helpers ───────────────────────────────────────────────────────────
def _result_to_vec(result) -> np.ndarray:
    """Convert one HolisticLandmarkerResult to a (225,) float32 vector."""
    def hand_vec(lm_list, n=21):
        if lm_list and len(lm_list) == n:
            return np.array([[l.x, l.y, l.z] for l in lm_list],
                            dtype=np.float32).flatten()
        return np.zeros(n * 3, dtype=np.float32)

    left  = hand_vec(result.left_hand_landmarks,  21)
    right = hand_vec(result.right_hand_landmarks, 21)
    pose  = hand_vec(result.pose_landmarks,       33)
    return np.concatenate([left, right, pose])


def _normalize_seq(frames: list) -> np.ndarray:
    n = len(frames)
    if n == 0:
        return np.zeros((N_FRAMES, FEATURE_DIM), dtype=np.float32)
    arr = np.stack(frames)
    idx = np.linspace(0, n - 1, N_FRAMES).astype(int)
    return arr[idx].astype(np.float32)


def _run_inference(seq: np.ndarray, model, classes: list[str]) -> dict:
    x = torch.from_numpy(seq).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    top_idx = int(np.argmax(probs))
    top3 = sorted(enumerate(probs), key=lambda t: t[1], reverse=True)[:3]
    return {
        "word":       classes[top_idx],
        "label":      top_idx,
        "confidence": float(probs[top_idx]),
        "top3":       [(classes[i], float(p)) for i, p in top3],
        "probs":      probs,
    }


# ── landmark drawing ──────────────────────────────────────────────────────────
def _draw_landmarks(frame: np.ndarray, result) -> np.ndarray:
    """Return a copy of frame with hand and pose dots drawn."""
    h, w = frame.shape[:2]
    out = frame.copy()

    def dots(lm_list, color, r=4):
        if not lm_list:
            return
        for lm in lm_list:
            cv2.circle(out, (int(lm.x * w), int(lm.y * h)), r, color, -1)

    dots(result.left_hand_landmarks,  (0, 230, 0))     # green
    dots(result.right_hand_landmarks, (0, 140, 255))   # orange
    dots(result.pose_landmarks,       (220, 50, 180))  # purple

    return out


def _draw_overlay(frame: np.ndarray, prediction: str,
                  confidence: float, history: list[str]) -> np.ndarray:
    """Draw a semi-transparent top bar with prediction + history."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    conf_pct = int(confidence * 100)
    color = (0, 230, 120) if confidence >= 0.25 else (0, 180, 220)
    cv2.putText(frame, f"{prediction}  {conf_pct}%",
                (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.7, color, 3, cv2.LINE_AA)

    if history:
        hist_txt = "  >  ".join(history[-5:])
        cv2.putText(frame, hist_txt,
                    (15, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (180, 180, 180), 1, cv2.LINE_AA)
    return frame


# ── video-file inference ───────────────────────────────────────────────────────
def predict_video(video_path: str | Path, model, classes: list[str],
                  device: str = "cpu", global_ts_offset: int = 0) -> dict:
    """
    Run inference on a video file. Returns a result dict:
        word, label, confidence, top3, probs, annotated_frames, n_frames
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step_ms  = max(1, int(1000.0 / fps))
    frames_data = []
    annotated   = []
    local_frame = 0

    with _build_holistic(RunningMode.VIDEO) as lm:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts     = global_ts_offset + local_frame * step_ms
            result = lm.detect_for_video(img, ts)
            frames_data.append(_result_to_vec(result))
            # Only keep up to 90 annotated frames to limit RAM usage
            if len(annotated) < 90:
                annotated.append(_draw_landmarks(frame, result))
            local_frame += 1

    cap.release()

    if len(frames_data) < 2:
        return {"word": "unknown", "label": -1, "confidence": 0.0,
                "top3": [], "probs": np.zeros(len(classes)),
                "annotated_frames": annotated, "n_frames": local_frame}

    seq = _normalize_seq(frames_data)
    res = _run_inference(seq, model, classes)
    res["annotated_frames"] = annotated
    res["n_frames"]         = local_frame
    return res


# ── live webcam inference ──────────────────────────────────────────────────────
def run_webcam(model, classes: list[str], device: str = "cpu",
               window_size: int = N_FRAMES, min_confidence: float = 0.25,
               record_dir: Path | None = None):
    """
    Real-time sign recognition from webcam.

    Parameters
    ----------
    record_dir : if set, saves each recognised clip as an MP4 there
                 (useful for collecting your own training data)
    Press Q to quit.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    # Use actual wall-clock time for timestamps (avoids drift)
    start_wall = time.monotonic()

    buffer:     list[np.ndarray] = []
    raw_buffer: list[np.ndarray] = []   # kept for recording
    prediction  = "---"
    confidence  = 0.0
    history:    list[str] = []
    cooldown    = 0        # frames to skip after a confirmed sign

    # Optional video writer
    writer = None
    if record_dir:
        Path(record_dir).mkdir(parents=True, exist_ok=True)

    with _build_holistic(RunningMode.VIDEO) as lm:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Wall-clock timestamp in ms (guarantees monotonic increase)
            ts_ms = int((time.monotonic() - start_wall) * 1000)

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lm.detect_for_video(img, ts_ms)

            vec = _result_to_vec(result)
            buffer.append(vec)
            raw_buffer.append(frame.copy())

            # Keep buffers to 2× window to avoid unbounded growth
            if len(buffer) > window_size * 2:
                buffer.pop(0)
                raw_buffer.pop(0)

            if cooldown > 0:
                cooldown -= 1
            elif len(buffer) >= window_size:
                seq       = _normalize_seq(buffer[-window_size:])
                res       = _run_inference(seq, model, classes)
                confidence = res["confidence"]
                if confidence >= min_confidence:
                    new_word = res["word"]
                    prediction = new_word
                    # Only log if different from last or after a gap
                    if not history or history[-1] != new_word:
                        history.append(new_word)
                        if len(history) > 6:
                            history.pop(0)
                        # Save clip if recording
                        if record_dir and writer is None:
                            fname = Path(record_dir) / f"{new_word}_{int(time.time())}.mp4"
                            h2, w2 = frame.shape[:2]
                            writer = cv2.VideoWriter(
                                str(fname),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                30, (w2, h2)
                            )
                        cooldown = window_size // 2
                else:
                    prediction = "---"

            # Write raw frames if recording
            if writer is not None:
                writer.write(frame)
                # Stop after ~3 seconds
                if len(raw_buffer) >= 90:
                    writer.release()
                    writer = None
                    raw_buffer.clear()

            # Annotate and display
            annotated = _draw_landmarks(frame, result)
            annotated = _draw_overlay(annotated, prediction, confidence, history)

            # Progress bar: how full is the buffer vs window_size
            bar_w   = int(frame.shape[1] * min(len(buffer) / window_size, 1.0))
            cv2.rectangle(annotated, (0, 95), (bar_w, 100), (0, 200, 100), -1)

            cv2.imshow("Sign Language Recognition  [Q = quit]", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    model, classes = load_model()
    if len(sys.argv) > 1:
        path   = sys.argv[1]
        result = predict_video(path, model, classes)
        print(f"\nPrediction : {result['word']}  ({result['confidence']:.1%})")
        print("Top 3:")
        for word, prob in result["top3"]:
            print(f"  {word:12} {prob:.1%}")
    else:
        run_webcam(model, classes)
