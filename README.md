# SignVoice — ASL Sign Language Recognition

Real-time American Sign Language recognition using MediaPipe landmark extraction and a bidirectional GRU classifier, served via a Streamlit web app.

---

## What it does

- **Camera mode** — sign into your webcam, the app detects hand/pose landmarks in real time and predicts the sign when you lower your hands
- **Video upload** — upload an `.mp4` and get an instant prediction
- **Practice mode** — pick a sign to practice, get live feedback on whether you got it right
- **Text-to-speech** — every predicted sign is spoken aloud

## Recognised signs (19 classes)

`hello` `please` `yes` `no` `help` `water` `food` `happy` `sad` `like` `time` `drink` `go` `dog` `mother` `father` `thankyou` `who` `bad`

---

## Project structure

```
Sign-language-Rec/
├── app.py                      # Streamlit web application
├── live_camera.py              # Standalone OpenCV camera demo
├── requirements.txt
│
├── src/
│   ├── config.py               # All constants (classes, paths, hyperparams)
│   ├── model.py                # SignGRU architecture + checkpoint save/load
│   ├── features.py             # Sequence resampling & normalisation
│   ├── landmarks.py            # MediaPipe HolisticLandmarker wrapper
│   ├── train.py                # Training loop with augmentation
│   ├── predict.py              # Inference for video files and webcam
│   ├── evaluate.py             # Metrics & confusion matrix
│   ├── engine.py               # Sliding-window prediction engine
│   ├── record_signs.py         # Webcam tool to record your own signs
│   ├── extract_features.py     # Convert recorded MP4s → .npy landmarks
│   ├── extract_google_asl.py   # Convert Google ASL parquets → .npy landmarks
│   ├── download_google_asl.py  # Download parquets from Kaggle API
│   └── sentence.py             # Gloss → English sentence (rule-based + Ollama)
│
├── data/
│   ├── selected_words.json     # Canonical class → label mapping
│   ├── processed/
│   │   ├── features_index.json # Master index of all training samples
│   │   └── landmarks/          # .npy files (30 frames × 225 features each)
│   └── raw/
│       ├── google_asl/         # Downloaded parquets + train_landmark_files/
│       ├── google_asl_250/     # train.csv (94k rows, 250 signs)
│       └── videos/recorded/    # Your own recorded MP4s
│
├── models/
│   ├── best_model.pth          # Trained checkpoint
│   └── holistic_landmarker.task  # MediaPipe model file
│
└── results/
    ├── metrics.json
    ├── training_curves.png
    └── confusion_matrix.png
```

---

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app loads `models/best_model.pth` automatically.

---

## Retrain the model

```bash
# (Optional) Record your own signs
python src/record_signs.py

# (Optional) Extract your recordings to landmarks
python src/extract_features.py

# Train
python src/train.py
```

## Add more Google ASL data

```bash
# Download parquets for target signs (requires Kaggle API key)
python src/download_google_asl.py

# Convert parquets to .npy landmarks
python src/extract_google_asl.py

# Retrain
python src/train.py
```

---

## Model architecture

| Component | Detail |
|-----------|--------|
| Input | (batch, 30 frames, 225 features) |
| Features | 21 left-hand + 21 right-hand + 33 pose landmarks × 3 coords |
| Encoder | 2-layer bidirectional GRU, hidden=64 |
| Head | LayerNorm → Dropout(0.5) → Linear(256, 19) |
| Parameters | ~189k |

Training uses 5× augmentation (time-warp, crop, flip, scale, noise) with AdamW + cosine LR schedule and label smoothing.

---

## Dataset

- **Google ASL** (Kaggle) — ~50 samples per sign for 18 signs via parquet landmark files
- **Self-recorded** — webcam recordings for `help` (recordings only, not in Google ASL)
- **Total** — ~936 labelled sequences, split 70/15/15 per class
