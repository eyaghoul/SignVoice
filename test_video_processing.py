"""Test video processing without Streamlit WebRTC"""

import cv2
import numpy as np
from pathlib import Path

from src.model import load_checkpoint
from src.landmarks import LandmarkExtractor, draw_landmarks
from src.engine import RecognitionEngine
from src.config import MODEL_PATH

def test_video_file(video_path: str):
    """Test with a video file."""
    print(f"Loading model from {MODEL_PATH}...")
    model, classes = load_checkpoint(MODEL_PATH)
    model.eval()
    print(f"✅ Model loaded. Classes: {len(classes)}")
    
    print(f"\nOpening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {total_frames} frames at {fps:.1f} FPS")
    
    engine = RecognitionEngine(model, classes, min_confidence=0.3)
    
    frame_idx = 0
    detections = []
    
    with LandmarkExtractor() as extractor:
        print("\nProcessing frames...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp_ms = int(frame_idx * 1000.0 / fps)
            
            # Extract landmarks
            vector, result = extractor.detect_and_extract(frame, timestamp_ms)
            
            # Check if hands detected
            left_hand = vector[:63]
            right_hand = vector[63:126]
            hands_detected = np.any(left_hand != 0) or np.any(right_hand != 0)
            
            if hands_detected and frame_idx % 30 == 0:
                print(f"  Frame {frame_idx}: Hands detected")
            
            # Try to predict
            prediction = engine.add_frame(vector)
            
            if prediction:
                detections.append(prediction)
                print(f"\n🎯 DETECTION at frame {frame_idx}:")
                print(f"   Sign: {prediction['word']}")
                print(f"   Confidence: {prediction['confidence']:.1%}")
                print(f"   Top 3: {[(w, f'{c:.1%}') for w, c in prediction['top3']]}")
            
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"  ... processed {frame_idx}/{total_frames} frames")
    
    cap.release()
    
    print(f"\n{'='*60}")
    print(f"SUMMARY:")
    print(f"  Total frames: {total_frames}")
    print(f"  Detections: {len(detections)}")
    if detections:
        print(f"  Signs detected: {[d['word'] for d in detections]}")
    print(f"{'='*60}")
    
    return detections


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Look for a test video
        test_videos = list(Path("data/raw/videos").rglob("*.mp4"))
        if test_videos:
            video_path = str(test_videos[0])
            print(f"No video specified, using: {video_path}")
        else:
            print("Usage: python test_video_processing.py <video_path>")
            print("Or place a test video in data/raw/videos/")
            sys.exit(1)
    
    test_video_file(video_path)
