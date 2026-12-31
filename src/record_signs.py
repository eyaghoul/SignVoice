"""
record_signs.py
---------------
Records your own sign language videos from webcam for each sign class.
Videos are saved to data/raw/videos/recorded/<sign>/<timestamp>.mp4

After recording, run:
    python src/extract_features.py   (re-extracts all features incl. yours)
    python src/train.py              (retrains with your data)

Controls during recording:
    SPACE  — start/stop recording a clip
    N      — skip to next sign
    P      — go to previous sign
    R      — replay the last saved clip
    Q      — quit

Usage:
    python src/record_signs.py
    python src/record_signs.py --sign book      # record only one sign
    python src/record_signs.py --clips 10       # record 10 clips per sign (default 8)
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT      = Path(__file__).resolve().parent.parent
OUT_DIR   = ROOT / "data" / "raw" / "videos" / "recorded"
WORDS_PATH = ROOT / "data" / "selected_words.json"

SIGNS = list(json.loads(WORDS_PATH.read_text(encoding="utf-8-sig")).keys())

# Recording config
FPS       = 30
WIDTH     = 640
HEIGHT    = 480
FOURCC    = cv2.VideoWriter_fourcc(*"mp4v")
COUNTDOWN = 3        # seconds of countdown before recording starts
CLIP_SECS = 3        # seconds per clip


def count_existing(sign: str) -> int:
    sign_dir = OUT_DIR / sign
    return len(list(sign_dir.glob("*.mp4"))) if sign_dir.exists() else 0


def draw_ui(frame: np.ndarray, sign: str, sign_idx: int, n_signs: int,
            n_saved: int, target: int, state: str, countdown: int = 0,
            progress: float = 0.0) -> np.ndarray:
    """Overlay UI onto frame."""
    h, w = frame.shape[:2]
    out = frame.copy()

    # Dark top bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 115), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)

    # Sign name
    cv2.putText(out, sign.upper(), (15, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 230, 230), 3, cv2.LINE_AA)

    # Progress counter
    counter_color = (0, 220, 100) if n_saved >= target else (255, 200, 0)
    cv2.putText(out, f"{n_saved}/{target} clips",
                (w - 180, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                counter_color, 2, cv2.LINE_AA)

    # Sign index
    cv2.putText(out, f"Sign {sign_idx+1}/{n_signs}",
                (w - 180, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (160, 160, 160), 1, cv2.LINE_AA)

    # State / instructions
    if state == "idle":
        msg = "SPACE=record  N=next  P=prev  Q=quit"
        color = (180, 180, 180)
    elif state == "countdown":
        msg = f"Get ready... {countdown}"
        color = (0, 200, 255)
    elif state == "recording":
        msg = "RECORDING..."
        color = (0, 60, 255)
    elif state == "saved":
        msg = "Saved!"
        color = (0, 220, 100)
    else:
        msg = state
        color = (180, 180, 180)

    cv2.putText(out, msg, (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # Recording progress bar at bottom
    if state == "recording" and progress > 0:
        bar_w = int(w * progress)
        cv2.rectangle(out, (0, h - 8), (w, h), (40, 40, 40), -1)
        cv2.rectangle(out, (0, h - 8), (bar_w, h), (0, 60, 255), -1)

    # Red dot when recording
    if state == "recording":
        cv2.circle(out, (w - 25, 25), 10, (0, 0, 230), -1)

    return out


def record_sign(cap: cv2.VideoCapture, sign: str,
                sign_idx: int, n_signs: int, target_clips: int) -> str:
    """
    Interactive recording loop for one sign.
    Returns 'next', 'prev', or 'quit'.
    """
    sign_dir = OUT_DIR / sign
    sign_dir.mkdir(parents=True, exist_ok=True)

    while True:
        n_saved = count_existing(sign)

        # Idle — wait for SPACE / navigation
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)   # mirror like a selfie
            ui = draw_ui(frame, sign, sign_idx, n_signs,
                         n_saved, target_clips, "idle")
            cv2.imshow("Sign Recorder", ui)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                break
            elif key == ord("n") or key == ord("N"):
                return "next"
            elif key == ord("p") or key == ord("P"):
                return "prev"
            elif key == ord("q") or key == ord("Q"):
                return "quit"

        # Countdown
        t_start = time.monotonic()
        while True:
            elapsed = time.monotonic() - t_start
            remaining = COUNTDOWN - int(elapsed)
            if elapsed >= COUNTDOWN:
                break
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            ui = draw_ui(frame, sign, sign_idx, n_signs,
                         n_saved, target_clips, "countdown",
                         countdown=max(remaining, 1))
            cv2.imshow("Sign Recorder", ui)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return "quit"

        # Record clip
        fname = sign_dir / f"{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(fname), FOURCC, FPS, (WIDTH, HEIGHT))
        t_start = time.monotonic()
        total_frames = int(CLIP_SECS * FPS)

        for fi in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            # Resize to exactly WIDTH × HEIGHT in case camera returns different size
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            writer.write(frame)
            progress = (fi + 1) / total_frames
            ui = draw_ui(frame, sign, sign_idx, n_signs,
                         n_saved, target_clips, "recording",
                         progress=progress)
            cv2.imshow("Sign Recorder", ui)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                writer.release()
                fname.unlink(missing_ok=True)
                return "quit"

        writer.release()
        n_saved += 1
        print(f"  Saved: {fname.name}  ({n_saved}/{target_clips})")

        # Show "saved" flash
        t_flash = time.monotonic()
        while time.monotonic() - t_flash < 0.8:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            ui = draw_ui(frame, sign, sign_idx, n_signs,
                         n_saved, target_clips, "saved")
            cv2.imshow("Sign Recorder", ui)
            cv2.waitKey(1)

        # Auto-advance when target reached
        if n_saved >= target_clips:
            print(f"  [{sign}] target reached ({target_clips} clips). Moving to next sign.")
            return "next"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sign",  default=None,
                        help="Record only this one sign")
    parser.add_argument("--clips", type=int, default=8,
                        help="Target clips per sign (default 8)")
    args = parser.parse_args()

    signs = [args.sign] if args.sign else SIGNS
    for s in signs:
        if s not in SIGNS:
            print(f"Unknown sign '{s}'. Available: {SIGNS}")
            return

    print(f"\nRecording {args.clips} clips for: {signs}")
    print(f"Output: {OUT_DIR}\n")
    print("Controls:  SPACE=record  N=next sign  P=prev sign  Q=quit\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        print("Cannot open camera.")
        return

    idx = 0
    while 0 <= idx < len(signs):
        sign = signs[idx]
        existing = count_existing(sign)
        print(f"\n--- {sign.upper()} ({existing}/{args.clips} already recorded) ---")

        result = record_sign(cap, sign, idx, len(signs), args.clips)

        if result == "next":
            idx += 1
        elif result == "prev":
            idx = max(0, idx - 1)
        elif result == "quit":
            print("\nRecording stopped.")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Summary
    print("\n========== RECORDING SUMMARY ==========")
    total = 0
    for s in SIGNS:
        n = count_existing(s)
        total += n
        status = "OK" if n >= args.clips else f"only {n}/{args.clips}"
        print(f"  {s:12} {n:3} clips  {status}")
    print(f"\nTotal recorded: {total}")
    print(f"Saved to: {OUT_DIR}")
    print("\nNext steps:")
    print("  python src/extract_features.py   <- re-extract all features")
    print("  python src/train.py              <- retrain with your data")


if __name__ == "__main__":
    main()
