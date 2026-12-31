"""
evaluate.py
-----------
Standalone evaluation script. Runs the trained model on the test split
and optionally on a folder of custom videos.

Usage:
    python src/evaluate.py                        # test split only
    python src/evaluate.py --video path/to/vid.mp4   # single video
    python src/evaluate.py --folder path/to/dir/      # all MP4s in folder
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import load_checkpoint                # noqa: E402
from predict import predict_video                 # noqa: E402
from train import load_splits, SignDataset       # noqa: E402

def load_model():
    """Wrapper for compatibility."""
    return load_checkpoint(ROOT / "models" / "best_model.pth")

RESULTS_DIR = ROOT / "results"
INDEX_PATH = ROOT / "data" / "processed" / "features_index.json"
RESULTS_DIR.mkdir(exist_ok=True)


def eval_split(model, classes, split="test"):
    """Evaluate the model on a metadata split (train/val/test)."""
    train_s, val_s, test_s = load_splits(INDEX_PATH)
    split_map = {"train": train_s, "val": val_s, "test": test_s}
    samples = split_map[split]

    if not samples:
        print(f"No samples in split '{split}'.")
        return

    ds = SignDataset(samples)
    device = "cpu"

    all_labels, all_preds, all_confs = [], [], []

    for seq, label in ds:
        x = seq.unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        all_labels.append(int(label))
        all_preds.append(pred)
        all_confs.append(conf)

    acc = accuracy_score(all_labels, all_preds)
    present = sorted(set(all_labels))
    present_names = [classes[i] for i in present]

    report = classification_report(
        all_labels, all_preds,
        labels=present, target_names=present_names, zero_division=0
    )

    print(f"\n{'='*50}")
    print(f"Split: {split.upper()}  ({len(samples)} samples)")
    print(f"Accuracy: {acc:.2%}")
    print(f"\n{report}")

    # Per-class accuracy
    per_class = defaultdict(lambda: [0, 0])  # {label: [correct, total]}
    for l, p in zip(all_labels, all_preds):
        per_class[l][1] += 1
        if l == p:
            per_class[l][0] += 1

    print("Per-class accuracy:")
    for lbl in sorted(per_class):
        c, t = per_class[lbl]
        print(f"  {classes[lbl]:12} {c}/{t}  ({c/t:.0%})")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=present)
    fig, ax = plt.subplots(figsize=(max(6, len(present)), max(5, len(present))))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(present_names)))
    ax.set_yticks(range(len(present_names)))
    ax.set_xticklabels(present_names, rotation=45, ha="right")
    ax.set_yticklabels(present_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {split}")
    thresh = cm.max() / 2.0
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    out_path = RESULTS_DIR / f"confusion_{split}.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"\nConfusion matrix -> {out_path}")

    return {"accuracy": acc, "n": len(samples)}


def eval_videos(model, classes, paths: list[Path], labels: list[str] = None):
    """
    Run inference on a list of video files.
    If labels are provided, compute accuracy.
    """
    results = []
    correct = 0

    for i, path in enumerate(paths, 1):
        try:
            # Use a large offset so timestamps don't collide between files
            res = predict_video(path, model, classes,
                                global_ts_offset=i * 300_000)
            pred_word = res["word"]
            conf = res["confidence"]
            true_word = labels[i - 1] if labels else None

            is_correct = (pred_word == true_word) if true_word else None
            if is_correct:
                correct += 1

            status = ""
            if true_word:
                status = "✓" if is_correct else f"✗ (true: {true_word})"

            print(f"[{i:2}] {path.name:40}  ->  {pred_word:12} ({conf:.1%}) {status}")
            results.append({
                "file": path.name,
                "predicted": pred_word,
                "confidence": conf,
                "true": true_word,
                "correct": is_correct,
            })
        except Exception as e:
            print(f"[{i:2}] {path.name}  ERROR: {e}")

    if labels:
        acc = correct / len(paths)
        print(f"\nAccuracy on custom videos: {acc:.2%}  ({correct}/{len(paths)})")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test",
                        choices=["train", "val", "test"],
                        help="Evaluate on a metadata split")
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a single video file")
    parser.add_argument("--folder", type=str, default=None,
                        help="Folder of .mp4 files to evaluate")
    parser.add_argument("--all-splits", action="store_true",
                        help="Run evaluation on train, val AND test splits")
    args = parser.parse_args()

    model, classes = load_model()
    print(f"Model loaded. Classes: {classes}")

    if args.video:
        path = Path(args.video)
        res = predict_video(path, model, classes)
        print(f"\nFile      : {path.name}")
        print(f"Prediction: {res['word']}  ({res['confidence']:.1%})")
        print("Top 3:")
        for w, p in res["top3"]:
            print(f"  {w:12} {p:.1%}")

    elif args.folder:
        folder = Path(args.folder)
        videos = sorted(folder.glob("*.mp4")) + sorted(folder.glob("*.mov"))
        if not videos:
            print("No .mp4 or .mov files found in folder.")
            return
        print(f"\nEvaluating {len(videos)} videos in {folder}…")
        eval_videos(model, classes, videos)

    elif args.all_splits:
        for split in ["train", "val", "test"]:
            eval_split(model, classes, split)
    else:
        eval_split(model, classes, args.split)


if __name__ == "__main__":
    main()
