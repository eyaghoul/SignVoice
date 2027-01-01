# SignVoice — ASL Sign Language Recognition

Real-time American Sign Language recognition using MediaPipe landmark extraction and a bidirectional GRU classifier, served through a Streamlit web application.

---

## Overview

SignVoice captures hand and body pose landmarks from a webcam in real time, runs them through a trained sequence model, and speaks the recognised sign aloud. It supports live camera input, video file upload, and a sentence builder that assembles detected signs into natural English.

---

## Recognised Signs (19 classes)

`hello` `please` `yes` `no` `help` `water` `food` `happy` `sad` `like` `time` `drink` `go` `dog` `mother` `father` `thankyou` `who` `bad`

---

## Project Structure

```
Sign-language-Rec/
├── app.py                       Streamlit web application
├── live_camera.py               Standalone OpenCV demo (no browser)
├── requirements.txt
│
├── src/
│   ├── config.py                Central constants (classes, paths, hyperparams)
│   ├── model.py                 SignGRU architecture and checkpoint utilities
│   ├── features.py              Sequence resampling and normalisation
│   ├── landmarks.py             MediaPipe HolisticLandmarker wrapper
│   ├── train.py                 Training loop with augmentation and early stopping
│   ├── predict.py               Inference for video files and webcam
│   ├── evaluate.py              Per-class metrics and confusion matrix
│   ├── record_signs.py          Webcam tool to record personal training clips
│   ├── extract_features.py      Converts recorded MP4s to .npy landmark sequences
│   ├── extract_google_asl.py    Converts Google ASL parquets to .npy sequences
│   ├── download_google_asl.py   Downloads parquets from Kaggle API
│   └── sentence.py              Gloss-to-English sentence builder
│
├── data/
│   ├── selected_words.json      Class-to-label mapping (19 classes)
│   └── processed/
│       ├── features_index.json  Master index of all training samples
│       └── landmarks/           Extracted .npy files (gitignored, regenerate locally)
│
├── models/                      Place best_model.pth and holistic_landmarker.task here
└── assets/                      Place logo.png here (optional)
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/your-username/Sign-language-Rec.git
cd Sign-language-Rec
pip install -r requirements.txt
```

### 2. Download the MediaPipe model

Download `holistic_landmarker.task` from the MediaPipe Model Card and place it in `models/`:

```
https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
```

### 3. Get training data

**Option A — Use Google ASL (Kaggle)**

Requires a Kaggle account and API key in `~/.kaggle/kaggle.json`. Accept the competition terms at `kaggle.com/competitions/asl-signs`.

```bash
python src/download_google_asl.py
python src/extract_google_asl.py
```

**Option B — Record your own clips**

```bash
python src/record_signs.py --clips 15
python src/extract_features.py
```

Controls during recording: Space to record, N for next sign, P for previous, Q to quit.

### 4. Train

```bash
python src/train.py
```

The best checkpoint is saved automatically to `models/best_model.pth`. Training uses early stopping (patience 25 epochs) and typically converges around epoch 70–100.

### 5. Run the app

```bash
streamlit run app.py
```

---

## Usage

**Camera mode**
1. Select Camera and press Start.
2. Raise your hands and perform a sign.
3. Lower your hands — the prediction appears with a confidence score and the top 3 candidates.
4. Detected signs accumulate in the Sentence Builder.

**Video File mode**
Upload an MP4, AVI, MOV, or MKV file. The app extracts landmarks and runs inference on the full clip.

---

## Model Architecture

| Component | Details |
|---|---|
| Input | (batch, 30 frames, 225 features) |
| Features | 21 left-hand + 21 right-hand + 33 pose landmarks × 3 coords (x, y, z) |
| Encoder | Bidirectional GRU, 2 layers, hidden size 64 |
| Head | LayerNorm → Dropout(0.5) → Linear(256, 19) |
| Parameters | ~189,000 |
| Loss | CrossEntropyLoss with inverse-frequency class weights + label smoothing 0.1 |
| Optimiser | AdamW, cosine LR schedule, weight decay 2e-3 |

Training augmentations: time-warp, temporal crop, horizontal flip, random scale, Gaussian noise.

---

## Dataset

| Source | Samples | Notes |
|---|---|---|
| Google ASL (Kaggle) | ~700 | Parquet landmark files; some signs excluded due to domain gap |
| Personal recordings | ~267 | Webcam clips recorded with `record_signs.py` |
| Total | ~967 | Split ~70/15/15 train/val/test |

Signs with a domain gap between Google ASL studio recordings and real-world signing (`no`, `yes`, `go`, `please`, `thankyou`) are trained exclusively on personal recordings.

---

## Evaluation

```bash
# Evaluate on test split
python src/evaluate.py

# Evaluate a single video file
python src/evaluate.py --video path/to/clip.mp4

# Evaluate all splits
python src/evaluate.py --all-splits
```

---

## What is not committed to this repository

The following are excluded via `.gitignore` and must be obtained separately:

| Path | How to obtain |
|---|---|
| `models/best_model.pth` | Run `python src/train.py` |
| `models/holistic_landmarker.task` | Download from MediaPipe (link above) |
| `data/processed/landmarks/*.npy` | Run extract scripts after downloading data |
| `data/raw/google_asl/train_landmark_files/` | Run `python src/download_google_asl.py` |
| `data/raw/videos/` | Record with `python src/record_signs.py` |
