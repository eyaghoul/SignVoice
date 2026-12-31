# 🤟 ASL Sign Language Recognition System

**University Computer Vision Project** - Real-time American Sign Language recognition using MediaPipe Holistic and Bidirectional GRU neural network.

## 🎯 Features

- **🎥 Live Camera** - Real-time video streaming with gesture detection
- **📁 Video Upload** - Analyze pre-recorded sign language videos  
- **📚 Training Hints** - Learn how to perform each of the 30 ASL signs
- **🔊 Audio Feedback** - Browser speech synthesis speaks detected signs
- **📊 Top 3 Predictions** - Shows confidence scores for top predictions
- **📜 History Tracking** - Logs all detections with timestamps and confidence

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

Browser opens at `http://localhost:8501`

## 📋 How to Use

### Live Camera Mode

1. Select **🎥 Live Camera** in sidebar
2. Click **START** on the video feed
3. Allow camera access when prompted
4. **Raise your hands** above shoulders → System starts recording (RED indicator)
5. **Perform a sign** while keeping hands raised
6. **Lower your hands** → System predicts and displays the sign
7. Check the large display box and history below

**Visual Indicators**:
- ✓/✗ **Hand detection** (top left of video)
- **Recording status**: READY / WAITING / RECORDING (top right)
- **Frame counter**: Shows frames captured during recording
- **Green progress bar**: Visual feedback of recording progress

**Tips**:
- Hold hands raised for at least 0.5 seconds (10+ frames)
- Make signs clearly and deliberately
- Ensure good lighting and hands visible
- Maximum gesture length: 3 seconds

### Video Upload Mode

1. Select **📁 Video Upload**
2. Upload a video file (MP4, AVI, MOV, MKV)
3. Watch as system processes and detects signs
4. All detections appear in history

### Training Hints Mode

1. Select **📚 Training Hints**
2. Browse the 30 ASL signs
3. Read descriptions of how to perform each sign
4. Click 🔊 to hear the sign name

## 📋 Recognized Signs (30 ASL Signs)

hello, please, sorry, yes, no, help, water, food, mother, father, good, bad, happy, sad, where, name, like, eat, time, drink, go, what, cold, walk, woman, dog, family, play, why, deaf

## 🛠️ Technical Details

### Architecture

```
Input: Video frames
   ↓
MediaPipe Holistic → Extract 225 landmarks (hands + pose)
   ↓
Gesture Detection → Hands raised/lowered triggers recording
   ↓
Preprocessing → Resample to 30 frames, normalize coordinates
   ↓
Bidirectional GRU (2 layers, hidden=48, dropout=0.7)
   ↓
Softmax → 30 class probabilities
   ↓
Output: Sign + Confidence + Top 3 predictions
```

### Model Specifications

- **Input**: Sequence of 30 frames × 225 landmarks
- **Architecture**: Bidirectional GRU with 2 layers
- **Hidden Size**: 48 units
- **Dropout**: 0.7 (for regularization)
- **Output**: 30 classes (ASL signs)
- **Training**: AdamW optimizer, Cosine annealing LR
- **Dataset**: 1,665 samples (Google ASL + user recordings)

### Performance

- **Train Accuracy**: 84.39%
- **Validation Accuracy**: 71.67%
- **Test Accuracy**: 60.83%

Best performing signs: water (94%), drink (87%), hello (81%), sad (88%)

### Preprocessing Pipeline

**Landmark Extraction**:
1. MediaPipe Holistic extracts:
   - Left hand: 21 landmarks × 3 coords = 63 values
   - Right hand: 21 landmarks × 3 coords = 63 values  
   - Pose: 33 landmarks × 3 coords = 99 values
   - **Total**: 225 values per frame

**Sequence Processing**:
1. Accumulate frames during gesture (10-90 frames)
2. Resample to exactly 30 frames (linear interpolation)
3. Normalize coordinates:
   - Center on pose center point
   - Scale by shoulder width
   - Convert to body-relative coordinates
4. Create tensor: shape (1, 30, 225)

**Note**: Image is flipped AFTER landmark extraction for display only. MediaPipe processes original orientation.

### Gesture Detection Logic

**Start Recording**: Hand wrist detected above shoulder Y-coordinate
**Continue Recording**: Hands remain raised, accumulating frames
**End Recording**: Hands lowered for 5 consecutive frames
**Limits**: 
- Minimum: 10 frames (~0.3 seconds)
- Maximum: 90 frames (~3 seconds, auto-ends)

## 📁 Project Structure

```
Sign-language-Rec/
├── app.py                      # Main Streamlit application
├── live_camera.py              # Alternative OpenCV version
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── QUICKSTART.md              # Setup guide
├── FIXES_APPLIED.md           # Technical explanation of fixes
│
├── src/                       # Source code
│   ├── config.py             # Configuration constants
│   ├── model.py              # GRU architecture  
│   ├── engine.py             # Recognition engine
│   ├── landmarks.py          # MediaPipe extraction
│   ├── features.py           # Preprocessing pipeline
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   ├── predict.py            # Prediction utilities
│   ├── record_signs.py       # Record your own signs
│   ├── extract_features.py   # Feature extraction
│   └── sentence.py           # Optional sentence builder
│
├── models/                    # Trained models
│   ├── best_model.pth        # GRU checkpoint
│   └── holistic_landmarker.task  # MediaPipe model
│
├── data/                      # Dataset
│   ├── processed/
│   │   ├── landmarks/        # .npy landmark files
│   │   └── features_index.json  # Dataset index
│   └── raw/videos/           # Video files
│
└── results/                   # Training results
    ├── confusion_matrix.png
    ├── training_curves.png
    └── metrics.json
```

## 🎓 For University Defense

### Key Technical Points

**Q: How does the system detect signs in real-time?**
A: MediaPipe Holistic extracts hand and pose landmarks at 30fps. When a hand wrist is detected above the shoulder, the system starts recording frames. After hands are lowered for 5 frames, the accumulated sequence is preprocessed and fed to a bidirectional GRU model which classifies it into one of 30 sign classes.

**Q: What preprocessing is applied?**
A: Each gesture consists of 10-90 frames of 225 landmarks. The sequence is resampled to exactly 30 frames using linear interpolation, then normalized by centering on the pose center and scaling by shoulder width. This creates body-relative coordinates invariant to position and size.

**Q: Why bidirectional GRU?**
A: GRU processes temporal sequences efficiently. The bidirectional architecture allows the model to see context from both past and future frames, capturing the full motion dynamics of each sign rather than just sequential progression.

**Q: How did you handle the WebRTC threading issue?**
A: WebRTC video processing runs in a background thread for performance. Direct session state modifications from worker threads don't trigger Streamlit rerenders. I used a thread-safe queue where the worker produces predictions and the main thread consumes them during each rerun cycle, properly updating the UI.

### Common Questions

**Q: Why is accuracy only 60% on test set?**
A: The dataset has only 1,665 samples across 30 classes (~55 per class). Some signs like "go" and "time" have similar motions. With more training data per sign (100+ samples), accuracy would improve significantly.

**Q: What would improve performance?**
A: 1) More training data per sign, 2) Data augmentation (rotation, speed variation), 3) Deeper model architecture, 4) Pre-training on larger ASL datasets, 5) Attention mechanisms to focus on key frames.

## 🐛 Troubleshooting

### Camera Issues

**Camera won't start**
- Check browser permissions (allow camera)
- Try different browser (Chrome recommended)
- Use `python live_camera.py` as alternative

**"✗ No hands" always showing**
- Ensure hands clearly visible in frame
- Check lighting (need good illumination)
- Position hands in center of view

### Detection Issues

**"⚠️ Too short: X frames"**  
- Hold hands raised longer (need 10+ frames = 0.3 seconds)
- Don't move hands down too quickly

**Signs detected but confidence low**
- Lower threshold in sidebar (try 30%)
- Perform sign more clearly and deliberately  
- Ensure sign matches training data style

**No detections appearing**
- Check terminal for error messages
- Verify "✓ Hands detected" shows on video
- Confirm recording indicator appears when hands raised

### Sound Issues

**No sound**
- Click "Test Sound 🔊" in sidebar
- Check browser audio settings
- Try different browser
- Enable sound checkbox in sidebar

## 📝 Training Your Own Model

### 1. Record Videos

```bash
python src/record_signs.py
```

Record 10-15 clips per sign for best results.

### 2. Extract Features

```bash
python src/extract_features.py
```

Processes videos and extracts MediaPipe landmarks.

### 3. Train Model

```bash
python src/train.py
```

Trains GRU model on extracted features.

### 4. Evaluate

```bash
python src/evaluate.py
```

Tests model and generates confusion matrix.

## 📄 License & Acknowledgments

- **MediaPipe**: Apache 2.0 License
- **PyTorch**: BSD License  
- **Streamlit**: Apache 2.0 License
- **Google ASL Dataset**: CC BY 4.0

**Course**: Génie Informatique DS  
**Project Type**: University Computer Vision Project  
**Year**: 2026

---

**Made with ❤️ for accessible communication through AI**
