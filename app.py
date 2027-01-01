"""SignVoice — Every sign, spoken."""

import os
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from src.config import CLASSES, EXPORTS_DIR, MODEL_PATH, SIGN_HINTS
from src.landmarks import LandmarkExtractor
from src.model import load_checkpoint
from src.features import prepare_tensor
from src.predict import predict_video
from src.sentence import SentenceBuilder

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="SignVoice", page_icon="🤟", layout="wide")

st.markdown("""
<style>
    .main, .block-container { background: #0a1628; padding: 2rem; }
    .signvoice-banner {
        background: linear-gradient(135deg, #dc2626 0%, #2563eb 100%);
        padding: 2rem; border-radius: 15px; text-align: center; margin-bottom: 2rem;
    }
    .banner-title {
        font-size: 3.5rem; font-weight: 800; color: #fbbf24; margin: 0;
        text-shadow: 3px 3px 6px rgba(0,0,0,.4);
    }
    .banner-tagline { font-size: 1.3rem; color: white; margin-top: .5rem; font-style: italic; }
    .step-cards { display: flex; gap: 1rem; margin-bottom: 2rem; }
    .step-card {
        flex: 1; background: #1e293b; padding: 1.5rem; border-radius: 12px;
        border: 2px solid #334155; text-align: center;
    }
    .step-number { font-size: 2rem; font-weight: 700; color: #fbbf24; }
    .step-text { color: #e2e8f0; font-size: .95rem; margin-top: .5rem; }
    .result-card {
        background: #1e293b; padding: 2rem; border-radius: 15px;
        border: 3px solid #334155; margin-bottom: 1rem;
    }
    .result-heading { color: #fbbf24; font-size: 1.3rem; font-weight: 700; text-align: center; margin-bottom: 1rem; }
    .result-word { font-size: 4.5rem; font-weight: 800; color: white; text-align: center; margin: 1rem 0; }
    .conf-bar-bg { background: #334155; height: 30px; border-radius: 20px; overflow: hidden; margin: 1rem 0; }
    .conf-bar {
        height: 100%; background: linear-gradient(90deg, #dc2626 0%, #2563eb 100%);
        display: flex; align-items: center; justify-content: center; color: white; font-weight: 700;
    }
    .sentence-box {
        background: #1e293b; border: 2px solid #2563eb; border-radius: 12px;
        padding: 1.2rem; margin-top: 1rem; color: white; font-size: 1.2rem; text-align: center;
    }
    .stButton > button {
        background: #dc2626 !important; color: white !important;
        border: none !important; font-weight: 600 !important;
    }
    [data-testid="stSidebar"] { background-color: #0f172a; }
    h1, h2, h3, h4, h5, h6 { color: #fbbf24 !important; }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── session state ──────────────────────────────────────────────────────────────
for key, default in [
    ("history", []),
    ("sound_enabled", True),
    ("camera_running", False),
    ("last_prediction", None),
    ("sentence_words", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── helpers ────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_sentence_builder():
    return SentenceBuilder(use_llm=True)


def speak(text: str):
    safe = text.replace("'", "\\'").replace('"', '\\"')
    st.components.v1.html(f"""
    <script>
    if ('speechSynthesis' in window) {{
        window.speechSynthesis.cancel();
        var u = new SpeechSynthesisUtterance("{safe}");
        u.lang = 'en-US';
        window.speechSynthesis.speak(u);
    }}
    </script>""", height=0)


def export_txt() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = EXPORTS_DIR / f"signvoice_{ts}.txt"
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "\n".join(
            f"{h['time']}\t{h['word']}\t{h['confidence']:.1%}"
            for h in st.session_state.history
        ),
        encoding="utf-8",
    )
    return p


def run_prediction(gesture_frames: list) -> dict | None:
    if len(gesture_frames) < 10:
        return None
    sequence = np.array(gesture_frames, dtype=np.float32)
    tensor = prepare_tensor(sequence, n_frames=30)
    with torch.no_grad():
        probs = torch.softmax(
            st.session_state.model(tensor), dim=1
        )[0].cpu().numpy()
    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [(st.session_state.classes[i], float(probs[i])) for i in top_idx]
    word, confidence = top3[0]
    return {"word": word, "confidence": confidence, "top3": top3}


def record_prediction(pred: dict):
    """Add prediction to history and sentence builder."""
    entry = {**pred, "time": datetime.now().strftime("%H:%M:%S")}
    st.session_state.history.append(entry)
    st.session_state.sentence_words.append(pred["word"])
    if st.session_state.sound_enabled:
        speak(pred["word"])


def show_result(pred: dict, min_conf: float, source: str,
                mode: str = "Translate", practice_target: str = None):
    st.markdown(f"""
    <div class="result-card">
        <div class="result-heading">DETECTED SIGN</div>
        <div class="result-word">{pred['word'].upper()}</div>
    </div>""", unsafe_allow_html=True)

    pct = int(pred["confidence"] * 100)
    st.markdown(f"""
    <div class="conf-bar-bg">
        <div class="conf-bar" style="width:{pct}%">{pct}%</div>
    </div>""", unsafe_allow_html=True)

    if pred.get("top3"):
        st.write("**Top 3 predictions:**")
        for i, (w, c) in enumerate(pred["top3"][:3], 1):
            st.write(f"{i}. **{w.upper()}** — {c:.1%}")

    hint = SIGN_HINTS.get(pred["word"])
    if hint:
        st.caption(f"💡 {hint}")

    if st.button("🔊 Repeat", key="repeat_once"):
        speak(pred["word"])

    if source == "Camera" and mode == "Practice" and practice_target:
        if pred["word"] == practice_target:
            st.success("✅ Well done! Sign recognised correctly.")
        else:
            st.warning(f"Expected **{practice_target.upper()}**, got **{pred['word'].upper()}**. Try again!")
            hint = SIGN_HINTS.get(practice_target)
            if hint:
                st.info(f"Hint: {hint}")


# ── load model (once) ──────────────────────────────────────────────────────────
if not MODEL_PATH.is_file():
    st.error(f"⚠️ Model not found at `{MODEL_PATH}`. Run `python src/train.py` first.")
    st.stop()

if "model" not in st.session_state:
    with st.spinner("Loading model…"):
        model, classes = load_checkpoint(MODEL_PATH)
        model.eval()
        st.session_state.model = model
        st.session_state.classes = classes

# ── banner ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="signvoice-banner">
    <div class="banner-title">🤟 SignVoice</div>
    <div class="banner-tagline">Every sign, spoken.</div>
</div>
<div class="step-cards">
    <div class="step-card">
        <div class="step-number">1</div>
        <div class="step-text">Keep hands down to start</div>
    </div>
    <div class="step-card">
        <div class="step-number">2</div>
        <div class="step-text">Raise hands and sign</div>
    </div>
    <div class="step-card">
        <div class="step-number">3</div>
        <div class="step-text">Lower hands to predict</div>
    </div>
</div>""", unsafe_allow_html=True)

# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    source = st.radio("Input source", ["Camera", "Video File"])

    mode = "Translate"
    practice_target = None
    if source == "Camera":
        mode = st.radio("Mode", ["Translate", "Practice"])
        if mode == "Practice":
            practice_target = st.selectbox("Sign to practice:", list(CLASSES))

    min_confidence = st.slider("Min confidence", 0.0, 1.0, 0.25, 0.05)
    sound_enabled  = st.checkbox("🔊 Sound", value=st.session_state.sound_enabled)
    st.session_state.sound_enabled = sound_enabled

    if st.button("🔉 Test Sound"):
        speak("SignVoice ready")

    if st.button("🗑️ Clear history"):
        st.session_state.history        = []
        st.session_state.last_prediction = None
        st.session_state.sentence_words  = []
        st.rerun()

    st.markdown("---")
    st.markdown(f"**{len(CLASSES)} signs available:**")
    st.caption(", ".join(CLASSES))

    st.markdown("---")
    st.markdown("### 📖 Sign Reference")
    selected_ref = st.selectbox("Look up a sign:", ["—"] + list(CLASSES), label_visibility="collapsed")
    if selected_ref and selected_ref != "—":
        hint = SIGN_HINTS.get(selected_ref, "No description available.")
        st.info(f"**{selected_ref.upper()}**\n\n{hint}")

# ── CAMERA MODE ────────────────────────────────────────────────────────────────
if source == "Camera":
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("#### 📷 Camera Feed")
        b1, b2 = st.columns(2)
        start = b1.button("▶️ Start", use_container_width=True)
        stop  = b2.button("⏹️ Stop",  use_container_width=True)

        if start:
            st.session_state.camera_running = True
            st.session_state.last_prediction = None
        if stop:
            st.session_state.camera_running = False

        video_ph = st.empty()

        if st.session_state.camera_running:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

            extractor  = LandmarkExtractor()
            frame_idx  = 0
            gesture_frames  = []
            hands_down_count = 0
            is_recording = False

            st.info("✋ Raise hands to begin signing → Lower hands to get prediction")

            try:
                while st.session_state.camera_running:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    timestamp_ms = int(frame_idx * 1000 / fps)
                    vector, result = extractor.detect_and_extract(frame, timestamp_ms)

                    annotated = frame.copy()
                    h, w = annotated.shape[:2]

                    # Draw landmarks
                    for lm_list, color in [
                        (getattr(result, "left_hand_landmarks",  None), (0, 230, 0)),
                        (getattr(result, "right_hand_landmarks", None), (0, 140, 255)),
                        (getattr(result, "pose_landmarks",       None), (220, 50, 180)),
                    ]:
                        if lm_list:
                            for lm in lm_list:
                                cx, cy = int(lm.x * w), int(lm.y * h)
                                cv2.circle(annotated, (cx, cy), 5, color, -1)
                                cv2.circle(annotated, (cx, cy), 6, (255, 255, 255), 1)

                    annotated = cv2.flip(annotated, 1)

                    has_hands = (np.any(vector[:63] != 0) or np.any(vector[63:126] != 0))

                    if has_hands:
                        hands_down_count = 0
                        if not is_recording:
                            is_recording = True
                            gesture_frames = []
                        gesture_frames.append(vector.copy())
                        cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (0, 200, 100), 6)
                        if len(gesture_frames) >= 90:
                            is_recording = False
                            pred = run_prediction(gesture_frames)
                            if pred and pred["confidence"] >= min_confidence:
                                st.session_state.last_prediction = pred
                                record_prediction(pred)
                            gesture_frames = []
                    else:
                        if is_recording:
                            hands_down_count += 1
                            gesture_frames.append(vector.copy())
                            if hands_down_count >= 10:
                                is_recording = False
                                pred = run_prediction(gesture_frames)
                                if pred and pred["confidence"] >= min_confidence:
                                    st.session_state.last_prediction = pred
                                    record_prediction(pred)
                                gesture_frames   = []
                                hands_down_count = 0

                    # Status bar
                    if is_recording:
                        status_text  = f"RECORDING  {len(gesture_frames)} frames"
                        status_color = (0, 200, 100)
                    elif has_hands:
                        status_text  = "HANDS DETECTED"
                        status_color = (0, 191, 255)
                    else:
                        status_text  = "Waiting for hands..."
                        status_color = (160, 160, 160)

                    cv2.rectangle(annotated, (0, 0), (w, 50), (10, 22, 40), -1)
                    cv2.putText(annotated, status_text, (10, 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

                    # Last prediction overlay
                    if st.session_state.last_prediction:
                        p = st.session_state.last_prediction
                        cv2.putText(annotated, p["word"].upper(),
                                    (10, h - 55), cv2.FONT_HERSHEY_SIMPLEX,
                                    2.0, (36, 191, 251), 4)
                        cv2.putText(annotated, f"{p['confidence']:.0%}",
                                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0, (0, 230, 120), 2)

                    video_ph.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB", use_container_width=True,
                    )
                    frame_idx += 1

            finally:
                cap.release()
                extractor.close()
            st.success("Camera stopped.")
        else:
            video_ph.info("Press ▶️ **Start** to open the camera.")

    with col2:
        st.markdown("#### 🎯 Result")
        if st.session_state.last_prediction:
            show_result(
                st.session_state.last_prediction,
                min_confidence, source, mode, practice_target,
            )
        else:
            st.info("Sign something to see the prediction here.")

# ── VIDEO FILE MODE ────────────────────────────────────────────────────────────
elif source == "Video File":
    st.markdown("#### 📁 Upload a Video")
    uploaded = st.file_uploader(
        "Drop a video file here", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded:
        tmp_path = None
        try:
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            col1, col2 = st.columns([3, 2])
            frame_ph = col1.empty()
            prog_ph  = col1.progress(0.0)

            with st.spinner("Extracting landmarks and running inference…"):
                result = predict_video(
                    tmp_path,
                    st.session_state.model,
                    st.session_state.classes,
                )

            frames = result.get("annotated_frames", [])
            for i, frame in enumerate(frames):
                frame_ph.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    channels="RGB", use_container_width=True,
                )
                prog_ph.progress((i + 1) / max(len(frames), 1))

            pred = {
                "word":       result["word"],
                "confidence": result["confidence"],
                "top3":       result["top3"],
                "time":       datetime.now().strftime("%H:%M:%S"),
            }
            st.session_state.last_prediction = pred
            record_prediction(pred)

            with col2:
                st.markdown("#### 🎯 Result")
                show_result(pred, min_confidence, source)

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

# ── SENTENCE BUILDER ───────────────────────────────────────────────────────────
if st.session_state.sentence_words:
    st.markdown("---")
    st.markdown("#### 💬 Sentence Builder")

    col_s1, col_s2, col_s3 = st.columns([4, 1, 1])
    sentence_builder = get_sentence_builder()
    sentence = sentence_builder.build(st.session_state.sentence_words)

    with col_s1:
        signs_display = "  →  ".join(w.upper() for w in st.session_state.sentence_words[-8:])
        st.markdown(f'<div class="sentence-box">📝 {sentence}</div>', unsafe_allow_html=True)
        st.caption(f"Signs: {signs_display}")

    with col_s2:
        if st.button("🔊 Speak"):
            speak(sentence)

    with col_s3:
        if st.button("↩️ Undo"):
            if st.session_state.sentence_words:
                st.session_state.sentence_words.pop()
            st.rerun()

# ── HISTORY ────────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("#### 📜 Session History")

    col_h1, col_h2 = st.columns([4, 1])
    with col_h1:
        for item in reversed(st.session_state.history[-10:]):
            conf_color = "🟢" if item["confidence"] >= 0.6 else "🟡" if item["confidence"] >= 0.35 else "🔴"
            st.write(f"{conf_color} `{item['time']}` — **{item['word'].upper()}** ({item['confidence']:.0%})")
    with col_h2:
        if st.button("💾 Save"):
            p = export_txt()
            st.success(f"Saved: {p.name}")
