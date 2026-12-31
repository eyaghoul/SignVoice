"""SignVoice - Every sign, spoken."""

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from src.config import CLASSES, EXPORTS_DIR, MODEL_PATH
from src.engine import RecognitionEngine
from src.landmarks import LandmarkExtractor, draw_landmarks
from src.model import load_checkpoint

# Page config
st.set_page_config(page_title="SignVoice", page_icon="🎙️", layout="wide")

# SignVoice CSS
st.markdown("""
<style>
    .main { background-color: #0a1628; }
    .block-container { background-color: #0a1628; padding: 2rem; }
    
    .signvoice-banner {
        background: linear-gradient(135deg, #dc2626 0%, #2563eb 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
    }
    .banner-title { 
        font-size: 3.5rem; 
        font-weight: 800; 
        color: #fbbf24; 
        margin: 0;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.4);
    }
    .banner-tagline { 
        font-size: 1.3rem; 
        color: white; 
        margin-top: 0.5rem;
        font-style: italic;
    }
    
    .step-cards {
        display: flex;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    .step-card {
        flex: 1;
        background: #1e293b;
        padding: 1.5rem;
        border-radius: 12px;
        border: 2px solid #334155;
        text-align: center;
    }
    .step-number { font-size: 2rem; font-weight: 700; color: #fbbf24; }
    .step-text { color: #e2e8f0; font-size: 0.95rem; margin-top: 0.5rem; }
    
    .result-card {
        background: #1e293b;
        padding: 2rem;
        border-radius: 15px;
        border: 3px solid #334155;
        margin-bottom: 1rem;
    }
    .result-heading { color: #fbbf24; font-size: 1.3rem; font-weight: 700; text-align: center; margin-bottom: 1rem; }
    .result-word {
        font-size: 4.5rem;
        font-weight: 800;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    
    .conf-bar-container {
        background: #334155;
        height: 30px;
        border-radius: 20px;
        overflow: hidden;
        margin: 1rem 0;
    }
    .conf-bar {
        height: 100%;
        background: linear-gradient(90deg, #dc2626 0%, #2563eb 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
    }
    
    .stButton>button {
        background: #dc2626 !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
    }
    
    [data-testid="stSidebar"] { background-color: #0f172a; }
    .stMarkdown, .stText { color: #e2e8f0; }
    h1, h2, h3, h4, h5, h6 { color: #fbbf24 !important; }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []
if "sound_enabled" not in st.session_state:
    st.session_state.sound_enabled = True

def speak_text(text: str):
    """Speak text."""
    js = f"""
    <script>
    if ('speechSynthesis' in window) {{
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance("{text}");
        utterance.lang = 'en-US';
        window.speechSynthesis.speak(utterance);
    }}
    </script>
    """
    st.components.v1.html(js, height=0)

def export_txt() -> Path:
    """Export history."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = EXPORTS_DIR / f"signvoice_{timestamp}.txt"
    path.write_text(
        "\n".join(f"{item['time']}\t{item['word']}\t{item['confidence']:.1%}" for item in st.session_state.history),
        encoding="utf-8",
    )
    return path

# Banner
st.markdown("""
<div class="signvoice-banner">
    <div class="banner-title">SignVoice</div>
    <div class="banner-tagline">Every sign, spoken.</div>
</div>
""", unsafe_allow_html=True)

# Step cards
st.markdown("""
<div class="step-cards">
    <div class="step-card">
        <div class="step-number">1</div>
        <div class="step-text">Start with hands down</div>
    </div>
    <div class="step-card">
        <div class="step-number">2</div>
        <div class="step-text">Sign one word</div>
    </div>
    <div class="step-card">
        <div class="step-number">3</div>
        <div class="step-text">Lower hands to hear it</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<h3 style="color: #fbbf24;">Settings</h3>', unsafe_allow_html=True)
    
    source = st.radio("Source", ["Camera", "Video File"])
    
    if source == "Camera":
        mode = st.radio("Mode", ["Translate", "Practice"])
        if mode == "Practice":
            practice_target = st.selectbox("Practice sign:", CLASSES)
        else:
            practice_target = None
    
    min_confidence = st.slider("Confidence", 0.0, 1.0, 0.30, 0.05)
    
    sound_enabled = st.checkbox("Sound", value=st.session_state.sound_enabled)
    st.session_state.sound_enabled = sound_enabled
    
    if st.button("Test Sound"):
        speak_text("hello")
    
    if st.button("Clear"):
        st.session_state.history = []
        st.rerun()
    
    st.markdown("---")
    st.write(f"**{len(CLASSES)} signs available:**")
    st.write(", ".join(CLASSES))

# Load model
if not MODEL_PATH.is_file():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()

if "model" not in st.session_state:
    model, classes = load_checkpoint(MODEL_PATH)
    model.eval()
    st.session_state.model = model
    st.session_state.classes = classes

if "extractor" not in st.session_state:
    st.session_state.extractor = LandmarkExtractor()

# Main content
if source == "Camera":
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown('<h4 style="color: #fbbf24;">Camera</h4>', unsafe_allow_html=True)
        
        # Simple start/stop buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            start_camera = st.button("▶️ Start Camera", use_container_width=True, type="primary")
        with col_btn2:
            stop_camera = st.button("⏹️ Stop Camera", use_container_width=True)
        
        video_placeholder = st.empty()
        
        # Initialize camera state
        if "camera_running" not in st.session_state:
            st.session_state.camera_running = False
        
        if start_camera:
            st.session_state.camera_running = True
            # Clear last prediction when starting fresh
            if "last_prediction" in st.session_state:
                del st.session_state.last_prediction
        
        if stop_camera:
            st.session_state.camera_running = False
            # Clear prediction when stopping
            if "last_prediction" in st.session_state:
                del st.session_state.last_prediction
        
        if st.session_state.camera_running:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            frame_idx = 0
            
            # Gesture detection variables
            gesture_frames = []
            hands_detected_count = 0
            no_hands_count = 0
            is_recording = False
            
            st.info("🎥 Camera active - Raise hands to record, lower to predict")
            
            with st.session_state.extractor as extractor:
                while st.session_state.camera_running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    timestamp_ms = int(frame_idx * 1000 / fps)
                    
                    # Extract landmarks
                    vector, result = extractor.detect_and_extract(frame, timestamp_ms)
                    
                    # Draw RED DOTS on landmarks
                    annotated = frame.copy()
                    h, w = annotated.shape[:2]
                    
                    for landmarks, color in [
                        (getattr(result, "left_hand_landmarks", None), (0, 0, 255)),
                        (getattr(result, "right_hand_landmarks", None), (0, 0, 255)),
                        (getattr(result, "pose_landmarks", None), (0, 191, 255))
                    ]:
                        if landmarks:
                            for lm in landmarks:
                                x, y = int(lm.x * w), int(lm.y * h)
                                cv2.circle(annotated, (x, y), 6, color, -1)
                                cv2.circle(annotated, (x, y), 7, (255, 255, 255), 1)
                    
                    # Check if hands detected
                    left_hand = vector[:63]
                    right_hand = vector[63:126]
                    hands_detected = np.any(left_hand != 0) or np.any(right_hand != 0)
                    
                    # Gesture state machine
                    if hands_detected:
                        hands_detected_count += 1
                        no_hands_count = 0
                        
                        # Start recording after 3 frames with hands
                        if hands_detected_count >= 3 and not is_recording:
                            is_recording = True
                            gesture_frames = []
                            print("🔴 Recording started")
                        
                        # Record frames
                        if is_recording:
                            gesture_frames.append(vector.copy())
                            
                            # Draw GOLD BORDER while recording
                            cv2.rectangle(annotated, (0, 0), (w-1, h-1), (0, 191, 255), 8)
                            
                            # Max 90 frames
                            if len(gesture_frames) > 90:
                                is_recording = False
                                # Predict
                                if len(gesture_frames) >= 10:
                                    predict_gesture(gesture_frames, annotated, h, w)
                                gesture_frames = []
                    
                    else:
                        no_hands_count += 1
                        
                        # End recording after 10 frames without hands
                        if is_recording and no_hands_count >= 10:
                            is_recording = False
                            # Predict
                            if len(gesture_frames) >= 10:
                                predict_gesture(gesture_frames, annotated, h, w)
                            gesture_frames = []
                            hands_detected_count = 0
                    
                    # Draw status
                    if is_recording:
                        status = f"RECORDING ({len(gesture_frames)} frames)"
                        status_color = (0, 0, 255)
                    elif hands_detected:
                        status = "HANDS DETECTED"
                        status_color = (0, 191, 255)
                    else:
                        status = "NO HANDS"
                        status_color = (128, 128, 128)
                    
                    overlay = annotated.copy()
                    cv2.rectangle(overlay, (0, 0), (w, 60), (10, 22, 40), -1)
                    annotated = cv2.addWeighted(annotated, 0.7, overlay, 0.3, 0)
                    cv2.putText(annotated, status, (10, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
                    
                    # Draw prediction ON VIDEO
                    if "last_prediction" in st.session_state:
                        pred = st.session_state.last_prediction
                        
                        # Main prediction - LARGE
                        text = pred['word'].upper()
                        cv2.putText(annotated, text, (10, h - 150), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 2.5, (36, 191, 251), 5)
                        
                        # Confidence
                        conf_text = f"{pred['confidence']:.1%}"
                        cv2.putText(annotated, conf_text, (10, h - 100), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                        
                        # Top 3 on video
                        if "top3" in pred and pred["top3"]:
                            y_pos = h - 70
                            for i, (word, conf) in enumerate(pred["top3"][:3]):
                                y_pos += 20
                                cv2.putText(annotated, f"{i+1}. {word}: {conf:.1%}", 
                                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 
                                           0.5, (200, 200, 200), 1)
                    
                    # Display
                    video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB")
                    
                    frame_idx += 1
            
            cap.release()
            st.success("Camera stopped. Click 'Start Camera' to continue.")
        else:
            video_placeholder.info("Click 'Start Camera' to begin signing")

def predict_gesture(gesture_frames, annotated, h, w):
    """Predict on complete gesture."""
    try:
        from src.features import prepare_tensor
        
        sequence = np.array(gesture_frames)
        tensor = prepare_tensor(sequence, n_frames=30)
        
        with torch.no_grad():
            probabilities = torch.softmax(st.session_state.model(tensor), dim=1)[0].cpu().numpy()
        
        # Top 3
        top_indices = np.argsort(probabilities)[::-1][:3]
        top3 = [(st.session_state.classes[i], float(probabilities[i])) for i in top_indices]
        
        word = top3[0][0]
        confidence = top3[0][1]
        
        print(f"🔮 Prediction: {word} ({confidence:.1%})")
        print(f"   Top 3: {[(w, f'{c:.1%}') for w, c in top3]}")
        
        # Update session state
        st.session_state.last_prediction = {
            "word": word,
            "confidence": confidence,
            "top3": top3
        }
        
        st.session_state.history.append({
            "word": word,
            "confidence": confidence,
            "top3": top3,
            "time": datetime.now().strftime("%H:%M:%S")
        })
        
        # Speak
        if st.session_state.sound_enabled:
            speak_text(word)
    
    except Exception as e:
        print(f"❌ Prediction error: {e}")
    
    with col2:
        st.markdown('<h4 style="color: #fbbf24;">Result</h4>', unsafe_allow_html=True)
        
        if "last_prediction" in st.session_state:
            pred = st.session_state.last_prediction
            
            st.markdown(f"""
            <div class="result-card">
                <div class="result-heading">DETECTED SIGN</div>
                <div class="result-word">{pred['word'].upper()}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence bar
            conf_percent = int(pred['confidence'] * 100)
            st.markdown(f"""
            <div class="conf-bar-container">
                <div class="conf-bar" style="width: {conf_percent}%">{conf_percent}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Top 3
            if "top3" in pred and pred["top3"]:
                st.write("**Top 3:**")
                for i, (word, conf) in enumerate(pred["top3"][:3], 1):
                    st.write(f"{i}. **{word.upper()}** — {conf:.1%}")
            
            if st.button("🔊 Repeat"):
                speak_text(pred["word"])
            
            # Practice feedback
            if source == "Camera" and mode == "Practice" and practice_target:
                if pred["word"] == practice_target:
                    st.success("✅ Well done!")
                else:
                    st.warning(f"Expected: {practice_target.upper()}, Got: {pred['word'].upper()}")
        else:
            st.info("Waiting for first sign...")

elif source == "Video File":
    st.markdown('<h4 style="color: #fbbf24;">Upload Video</h4>', unsafe_allow_html=True)
    
    uploaded = st.file_uploader("Choose video", type=["mp4", "avi", "mov", "mkv"])
    
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.getvalue())
            video_path = tmp.name
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        col1, col2 = st.columns([3, 2])
        
        with col1:
            placeholder = st.empty()
            progress = st.progress(0.0)
        
        with col2:
            result_placeholder = st.empty()
        
        engine = RecognitionEngine(st.session_state.model, st.session_state.classes, min_confidence=min_confidence)
        
        frame_idx = 0
        with st.session_state.extractor as extractor:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                timestamp_ms = int(frame_idx * 1000 / fps)
                vector, result = extractor.detect_and_extract(frame, timestamp_ms)
                prediction = engine.add_frame(vector)
                annotated = draw_landmarks(frame, result)
                
                if prediction:
                    st.session_state.history.append({
                        "word": prediction["word"],
                        "confidence": prediction["confidence"],
                        "time": datetime.now().strftime("%H:%M:%S")
                    })
                    
                    with result_placeholder:
                        st.success(f"**{prediction['word'].upper()}** — {prediction['confidence']:.1%}")
                    
                    if st.session_state.sound_enabled:
                        speak_text(prediction["word"])
                
                placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB")
                
                frame_idx += 1
                if total_frames > 0:
                    progress.progress(min(frame_idx / total_frames, 1.0))
        
        cap.release()
        st.success("✅ Done!")

# History
if st.session_state.history:
    st.markdown("---")
    st.markdown('<h4 style="color: #fbbf24;">History</h4>', unsafe_allow_html=True)
    
    for item in reversed(st.session_state.history[-10:]):
        st.write(f"{item['time']} — **{item['word'].upper()}** ({item['confidence']:.1%})")
    
    if st.button("💾 Save TXT"):
        path = export_txt()
        st.success(f"Saved: {path.name}")
