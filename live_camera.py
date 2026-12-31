"""Live camera sign recognition with OpenCV (no Streamlit)."""

import cv2
import numpy as np
import torch
from datetime import datetime

from src.config import CLASSES, MODEL_PATH
from src.landmarks import LandmarkExtractor, draw_landmarks
from src.model import load_checkpoint
from src.features import prepare_tensor

# Try to import pyttsx3 for speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("⚠️  pyttsx3 not available, speech disabled")


class LiveSignRecognition:
    def __init__(self, min_confidence=0.25):
        # Load model
        print("Loading model...")
        self.model, self.classes = load_checkpoint(MODEL_PATH)
        self.model.eval()
        self.min_confidence = min_confidence
        
        # Initialize TTS
        self.tts_engine = None
        if TTS_AVAILABLE:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)
            except:
                print("⚠️  TTS initialization failed")
        
        # State
        self.gesture_frames = []
        self.hands_raised_count = 0
        self.recording = False
        self.last_sign = ""
        self.history = []
        
        print("✓ Ready!")
    
    def has_hands_raised(self, landmark_vector):
        """Check if hands are above shoulders."""
        if landmark_vector is None or len(landmark_vector) != 225:
            return False
        
        left_hand = landmark_vector[:63].reshape(21, 3)
        right_hand = landmark_vector[63:126].reshape(21, 3)
        pose = landmark_vector[126:].reshape(33, 3)
        
        left_detected = np.any(left_hand != 0)
        right_detected = np.any(right_hand != 0)
        
        if not (left_detected or right_detected):
            return False
        
        if np.all(pose[11] == 0) and np.all(pose[12] == 0):
            return True
        
        shoulder_y = np.mean([pose[11, 1], pose[12, 1]])
        
        if left_detected and left_hand[0, 1] < shoulder_y - 0.1:
            return True
        if right_detected and right_hand[0, 1] < shoulder_y - 0.1:
            return True
        
        return False
    
    def speak(self, text):
        """Speak text using TTS."""
        if self.tts_engine:
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except:
                pass
    
    def predict_gesture(self):
        """Predict sign from accumulated frames."""
        if len(self.gesture_frames) < 15:
            return None
        
        try:
            sequence = np.array(self.gesture_frames)
            tensor = prepare_tensor(sequence, n_frames=30)
            
            with torch.no_grad():
                probabilities = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
            
            top_index = int(np.argmax(probabilities))
            confidence = float(probabilities[top_index])
            
            if confidence >= self.min_confidence:
                word = self.classes[top_index]
                return {"word": word, "confidence": confidence}
        except Exception as e:
            print(f"Prediction error: {e}")
        
        return None
    
    def process_frame(self, frame, extractor, timestamp_ms):
        """Process a single frame."""
        # Extract landmarks
        vector, result = extractor.detect_and_extract(frame, timestamp_ms)
        annotated = draw_landmarks(frame, result)
        
        # Check hand position
        hands_raised = self.has_hands_raised(vector)
        
        prediction = None
        
        if hands_raised:
            self.hands_raised_count = 0
            if not self.recording:
                self.recording = True
                self.gesture_frames = []
            self.gesture_frames.append(vector.copy())
        else:
            self.hands_raised_count += 1
            if self.recording:
                self.gesture_frames.append(vector.copy())
            
            # End gesture after hands down for 3 frames
            if self.recording and self.hands_raised_count >= 3:
                if len(self.gesture_frames) >= 15:
                    prediction = self.predict_gesture()
                
                self.recording = False
                self.gesture_frames = []
                self.hands_raised_count = 0
            elif self.hands_raised_count >= 10:
                # Reset if too long without hands
                self.recording = False
                self.gesture_frames = []
                self.hands_raised_count = 0
        
        # Draw status
        if self.recording:
            cv2.circle(annotated, (30, 30), 15, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                f"RECORDING ({len(self.gesture_frames)} frames)",
                (55, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        
        # Draw last detected sign
        if self.last_sign:
            cv2.putText(
                annotated,
                f"Last: {self.last_sign}",
                (12, annotated.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
        
        # Draw instructions
        cv2.putText(
            annotated,
            "Raise hands to start, lower to predict | Q to quit",
            (12, annotated.shape[0] - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        
        return annotated, prediction
    
    def run(self):
        """Run live camera recognition."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera!")
            return
        
        print("\n" + "="*60)
        print("LIVE SIGN LANGUAGE RECOGNITION")
        print("="*60)
        print("🎥 Camera opened")
        print("👋 Raise your hands to start recording a sign")
        print("👇 Lower your hands to complete and recognize")
        print("⌨️  Press 'q' to quit")
        print("="*60 + "\n")
        
        frame_count = 0
        
        with LandmarkExtractor() as extractor:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read frame")
                    break
                
                # Flip frame horizontally (mirror mode)
                frame = cv2.flip(frame, 1)
                
                timestamp_ms = int(frame_count * 33)
                annotated, prediction = self.process_frame(frame, extractor, timestamp_ms)
                
                # Handle prediction
                if prediction:
                    word = prediction["word"]
                    conf = prediction["confidence"]
                    self.last_sign = f"{word} ({conf:.1%})"
                    
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    self.history.append({
                        "timestamp": timestamp,
                        "word": word,
                        "confidence": conf
                    })
                    
                    print(f"✓ {timestamp} — {word} ({conf:.1%})")
                    
                    # Speak
                    self.speak(word)
                
                # Display
                cv2.imshow("Sign Language Recognition (Press Q to quit)", annotated)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("\n" + "="*60)
        print("SESSION SUMMARY")
        print("="*60)
        if self.history:
            for item in self.history:
                print(f"{item['timestamp']} — {item['word']} ({item['confidence']:.1%})")
        else:
            print("No signs detected")
        print("="*60)


if __name__ == "__main__":
    recognizer = LiveSignRecognition(min_confidence=0.25)
    recognizer.run()
