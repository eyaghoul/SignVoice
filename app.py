"""SignVoice — Every sign, spoken."""

import base64
import os
import tempfile

# Limit OpenBLAS and PyTorch threads before any numpy/torch import
# to prevent memory allocation failures on low-RAM machines.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import base64
import tempfile
import time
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

# ── page config + logo ─────────────────────────────────────────────────────────
# Put your image at:  assets/logo.png   (png / jpg / svg all work)
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"

# Use the logo as the browser tab icon too (when present)
if LOGO_PATH.is_file():
    st.set_page_config(
        page_title="SignVoice",
        page_icon=str(LOGO_PATH),
        layout="wide",
    )
else:
    st.set_page_config(page_title="SignVoice", page_icon=None, layout="wide")

st.markdown("""
<style>
    /* ── base ── */
    .main, .block-container { background: #F5EFE6; padding: 2rem; }
    body, .stApp { background: #F5EFE6; }

    /* ── banner ── */
    .signvoice-banner {
        background: linear-gradient(135deg, #6F4E37 0%, #B87945 100%);
        padding: 2rem; border-radius: 16px; text-align: center; margin-bottom: 2rem;
        border: 1px solid #6F4E37;
    }
    .banner-title { display: none; }
    .banner-tagline {
        font-size: 1.6rem; color: #FFF9F0; margin-top: .8rem; font-style: italic;
        font-weight: 500;
    }
    .banner-logo {
        display: block; margin: 0 auto .5rem auto;
        height: 160px; width: auto;
        border-radius: 14px;
        filter: drop-shadow(0 2px 6px rgba(0,0,0,.25));
    }

    /* ── step cards ── */
    .step-cards { display: flex; gap: 1rem; margin-bottom: 2rem; }
    .step-card {
        flex: 1; background: #FFF9F0; padding: 1.5rem; border-radius: 12px;
        border: 1px solid #D8BFA3; text-align: center;
        box-shadow: 0 2px 6px rgba(111,78,55,.12);
    }
    .step-number { font-size: 2rem; font-weight: 700; color: #B87945; }
    .step-text { color: #6F4E37; font-size: .95rem; margin-top: .5rem; }

    /* ── result card ── */
    .result-card {
        background: #FFF9F0; padding: 2rem; border-radius: 15px;
        border: 2px solid #D8BFA3; margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(111,78,55,.10);
    }
    .result-heading { color: #B87945; font-size: 1.2rem; font-weight: 700; text-align: center; margin-bottom: 1rem; }
    .result-word { font-size: 4rem; font-weight: 800; color: #6F4E37; text-align: center; margin: 1rem 0; }

    /* ── confidence bar ── */
    .conf-bar-bg { background: #D8BFA3; height: 28px; border-radius: 20px; overflow: hidden; margin: 1rem 0; }
    .conf-bar {
        height: 100%; background: linear-gradient(90deg, #6F4E37 0%, #B87945 100%);
        display: flex; align-items: center; justify-content: center;
        color: #FFF9F0; font-weight: 700; font-size: .9rem;
    }

    /* ── sentence box ── */
    .sentence-box {
        background: #FFF9F0; border: 1px solid #D8BFA3; border-radius: 12px;
        padding: 1.2rem; margin-top: 1rem; color: #6F4E37;
        font-size: 1.15rem; text-align: center; font-style: italic;
        box-shadow: 0 2px 6px rgba(111,78,55,.10);
    }

    /* ── buttons ── */
    .stButton > button {
        background: #6F4E37 !important; color: #FFF9F0 !important;
        border: 1px solid #B87945 !important; font-weight: 600 !important;
        border-radius: 8px !important;
        transition: background .2s;
    }
    .stButton > button:hover {
        background: #B87945 !important;
    }

    /* ── sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #FFF9F0 !important;
        border-right: 1px solid #D8BFA3;
    }

    /* ── headings & text ── */
    h1, h2, h3, h4, h5, h6 { color: #6F4E37 !important; }
    p, li, .stMarkdown { color: #4a3526; }
    label, .stRadio label, .stCheckbox label { color: #6F4E37 !important; }
    .stMarkdown strong { color: #6F4E37 !important; }

    /* ── slider ── */
    .stSlider > div > div > div { background: #B87945 !important; }

    /* ── radio & checkbox ── */
    .stRadio > div { gap: .5rem; }

    /* ── selectbox ── */
    .stSelectbox > div > div {
        background: #FFF9F0 !important;
        border: 1px solid #D8BFA3 !important;
        color: #6F4E37 !important;
    }

    /* ── info / success / warning boxes ── */
    .stAlert { background: #FFF9F0 !important; border-left-color: #B87945 !important; color: #6F4E37 !important; }

    /* ── progress bar ── */
    .stProgress > div > div { background: #B87945 !important; }

    /* ── history items ── */
    .stMarkdown code {
        background: #D8BFA3 !important; color: #6F4E37 !important;
    }

    /* ── history chips ── */
    .history-strip {
        display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .5rem;
    }
    .history-chip {
        background: #FFF9F0; color: #6F4E37; font-weight: 600;
        padding: .35rem .9rem; border-radius: 999px;
        border: 1px solid #D8BFA3; font-size: .95rem;
    }

    /* ── hide defaults ── */
    #MainMenu, footer, header { visibility: hidden; }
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


def gesture_motion(gesture_frames: list) -> float:
    """Average per-frame hand-landmark movement (0 = perfectly still)."""
    arr = np.asarray(gesture_frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    hands = arr[:, :126]                        # left+right hand coordinates only
    diffs = np.abs(np.diff(hands, axis=0))      # (frames-1, 126)
    frame_change = diffs.sum(axis=1)            # total change per frame
    moving = frame_change[frame_change > 0]     # ignore frames where hands vanished
    return float(np.mean(diffs.sum(axis=1))) if diffs.size else 0.0


def run_prediction(gesture_frames: list) -> dict | None:
    if len(gesture_frames) < 12:   # ~0.4s minimum
        return None

    # Motion gate: a real sign has visible hand movement. Reject near-static
    # clips so the model isn't forced to guess an attractor class like 'sad'.
    motion = gesture_motion(gesture_frames)
    if motion < 0.002:
        return None  # too still — not a sign, ignore silently

    sequence = np.array(gesture_frames, dtype=np.float32)
    tensor = prepare_tensor(sequence, n_frames=30)
    with torch.no_grad():
        probs = torch.softmax(
            st.session_state.model(tensor), dim=1
        )[0].cpu().numpy()
    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [(st.session_state.classes[i], float(probs[i])) for i in top_idx]
    word, confidence = top3[0]

    # Margin gate: top guess must clearly beat the runner-up
    margin = confidence - top3[1][1]
    if confidence < 0.25 or margin < 0.08:
        slot = st.session_state.get("result_slot")
        if slot is not None:
            slot.markdown(
                "#### Result\n*Unclear gesture — sign again, a bit slower.*"
            )
        return None

    return {"word": word, "confidence": confidence, "top3": top3}


def record_prediction(pred: dict):
    """Add prediction to history and sentence builder."""
    entry = {**pred, "time": datetime.now().strftime("%H:%M:%S")}
    st.session_state.history.append(entry)
    st.session_state.sentence_words.append(pred["word"])
    if st.session_state.sound_enabled:
        speak(pred["word"])


def refresh_history(sentence_ph, history_ph):
    """Redraw sentence + history into their placeholders (single-element writes replace)."""
    if st.session_state.sentence_words:
        builder = get_sentence_builder()
        sentence = builder.build(st.session_state.sentence_words)
        sentence_ph.markdown(
            f'#### Sentence Builder\n<div class="sentence-box">{sentence}</div>',
            unsafe_allow_html=True,
        )
    else:
        sentence_ph.markdown(
            '#### Sentence Builder\n*Signs you detect will build a sentence here.*'
        )

    if st.session_state.history:
        chips = "".join(
            f'<span class="history-chip">{h["word"].upper()}</span>'
            for h in st.session_state.history[-12:]
        )
        saved_line = ""
        if st.session_state.get("saved_msg"):
            saved_line = f'<p style="color:#6F4E37;">{st.session_state.pop("saved_msg")}</p>'
        history_ph.markdown(
            f'#### Session History\n<div class="history-strip">{chips}</div>{saved_line}',
            unsafe_allow_html=True,
        )
    else:
        history_ph.markdown('#### Session History\n*No signs detected yet.*')


def show_result(pred: dict, min_conf: float, source: str, into=None):
    """Render the result card. If `into` (a placeholder) is given, write a single
    markdown block into it so previous content is replaced instead of stacked."""
    pct = int(pred["confidence"] * 100)

    top3_lines = ""
    if pred.get("top3"):
        rows = "".join(
            f"<li><b>{w.upper()}</b> — {c:.1%}</li>"
            for w, c in pred["top3"][:3]
        )
        top3_lines = f"<ol>{rows}</ol>"

    hint = SIGN_HINTS.get(pred["word"], "")

    html = f"""
<div class="result-card">
    <div class="result-heading">DETECTED SIGN</div>
    <div class="result-word">{pred['word'].upper()}</div>
    <div class="conf-bar-bg">
        <div class="conf-bar" style="width:{pct}%">{pct}%</div>
    </div>
    {top3_lines}
    <p style="color:#6F4E37;">{hint}</p>
</div>"""

    if into is not None:
        into.markdown("#### Result\n" + html, unsafe_allow_html=True)
        return

    st.markdown("#### Result\n" + html, unsafe_allow_html=True)


# ── load model (once) ──────────────────────────────────────────────────────────
if not MODEL_PATH.is_file():
    st.error(f"Model not found at `{MODEL_PATH}`. Run `python src/train.py` first.")
    st.stop()

if "model" not in st.session_state:
    with st.spinner("Loading model…"):
        model, classes = load_checkpoint(MODEL_PATH)
        model.eval()
        st.session_state.model = model
        st.session_state.classes = classes

# ── banner ─────────────────────────────────────────────────────────────────────
logo_html = ""
if LOGO_PATH.is_file():
    logo_html = '<img class="banner-logo" src="data:image/png;base64,' \
                + base64.b64encode(LOGO_PATH.read_bytes()).decode() + '">'

st.markdown(f"""
<div class="signvoice-banner">
    {logo_html}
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
    st.markdown("### Settings")
    source = st.radio("Input source", ["Camera", "Video File"])

    min_confidence = st.slider("Min confidence", 0.0, 1.0, 0.25, 0.05)
    sound_enabled  = st.checkbox("Sound", value=st.session_state.sound_enabled)
    st.session_state.sound_enabled = sound_enabled

    if st.button("Test Sound"):
        speak("SignVoice ready")

    if st.button("Clear history"):
        st.session_state.history        = []
        st.session_state.last_prediction = None
        st.session_state.sentence_words  = []
        st.session_state.saved_msg       = None
        slot = st.session_state.get("result_slot")
        if slot is not None:
            slot.empty()
        st.rerun()

    st.markdown("---")
    st.markdown(f"**{len(CLASSES)} signs available:**")
    st.caption(", ".join(CLASSES))

    st.markdown("---")
    st.markdown("### Sign Reference")
    selected_ref = st.selectbox("Look up a sign:", ["—"] + list(CLASSES), label_visibility="collapsed")
    if selected_ref and selected_ref != "—":
        hint = SIGN_HINTS.get(selected_ref, "No description available.")
        st.info(f"**{selected_ref.upper()}**\n\n{hint}")

# ── SENTENCE BUILDER + HISTORY (live placeholders) ──────────────────────────────
sentence_ph = st.empty()
history_ph  = st.empty()
st.session_state.sentence_ph = sentence_ph
st.session_state.history_ph  = history_ph

btn_a, btn_b, btn_c = st.columns([2, 1, 1])
if btn_a.button("🔊 Speak Sentence"):
    if st.session_state.sentence_words:
        sentence = get_sentence_builder().build(st.session_state.sentence_words)
        speak(sentence)
if btn_b.button("Undo Last Sign"):
    if st.session_state.sentence_words:
        st.session_state.sentence_words.pop()
        sp = st.session_state.get("sentence_ph")
        hp = st.session_state.get("history_ph")
        if sp is not None and hp is not None:
            refresh_history(sp, hp)
if btn_c.button("Save TXT"):
    if st.session_state.history:
        p = export_txt()
        st.session_state.saved_msg = f"Saved: {p.name}"

refresh_history(sentence_ph, history_ph)

# ── CAMERA MODE ────────────────────────────────────────────────────────────────
if source == "Camera":
    col1, col2 = st.columns([3, 2])

    with col2:
        result_slot = st.empty()   # sits INSIDE col2 → replaces in place
    st.session_state.result_slot = result_slot

    with col1:
        st.markdown("#### Camera Feed")
        b1, b2 = st.columns(2)
        start = b1.button("Start", use_container_width=True)
        stop  = b2.button("Stop",  use_container_width=True)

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
            cooldown = 0   # frames to ignore right after a prediction

            st.info("Raise hands to begin signing — lower hands to get the prediction")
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

                    # Robust hand detection: require enough non-zero landmarks
                    # to avoid false triggers from pose/face noise
                    left_active  = int(np.any(vector[:63].reshape(21, 3) != 0, axis=1).sum())
                    right_active = int(np.any(vector[63:126].reshape(21, 3) != 0, axis=1).sum())
                    has_hands = (left_active >= 3 or right_active >= 3)  # at least 3 landmarks detected

                    # Cooldown: ignore everything briefly after a prediction
                    if cooldown > 0:
                        cooldown -= 1
                        has_hands = False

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
                            if pred:
                                st.session_state.last_prediction = pred
                                record_prediction(pred)
                                show_result(pred, min_confidence, source, into=result_slot)
                                refresh_history(sentence_ph, history_ph)
                                time.sleep(1.2)
                            gesture_frames = []
                            cooldown = 45
                    else:
                        if is_recording:
                            hands_down_count += 1
                            gesture_frames.append(vector.copy())
                            if hands_down_count >= 8:
                                is_recording = False
                                if len(gesture_frames) >= 20:
                                    pred = run_prediction(gesture_frames)
                                    if pred:
                                        st.session_state.last_prediction = pred
                                        record_prediction(pred)
                                        show_result(pred, min_confidence, source, into=result_slot)
                                        refresh_history(sentence_ph, history_ph)
                                        time.sleep(1.2)
                                gesture_frames   = []
                                hands_down_count = 0
                                cooldown = 45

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
            video_ph.info("Press **Start** to open the camera.")

    with col2:
        if st.session_state.last_prediction:
            show_result(
                st.session_state.last_prediction,
                min_confidence, source,
                into=result_slot,
            )
        else:
            result_slot.info("Sign something to see the prediction here.")

# ── VIDEO FILE MODE ────────────────────────────────────────────────────────────
elif source == "Video File":
    st.markdown("#### Upload a Video")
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
                show_result(pred, min_confidence, source)
                refresh_history(sentence_ph, history_ph)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

