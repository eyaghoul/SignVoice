"""
train.py
--------
Trains a 1-layer bidirectional GRU on MediaPipe keypoint sequences
extracted by extract_features.py.

Architecture
  Input  : (batch, 30, 225)  — 30 frames, 225 keypoint values per frame
  GRU    : 1 layer, hidden=48, bidirectional  → output (batch, 96)
  Head   : Dropout(0.7) → Linear(96, n_classes)

Augmentations applied on-the-fly during training
  - Gaussian noise on keypoints (80% probability)
  - Time-warp (random frame resampling, 70% probability)
  - Horizontal flip (mirror hands and pose, 50% probability)
  - Random temporal crop + pad (60% probability)
  - Random scale (40% probability)

Regularization to prevent overfitting
  - Dropout: 0.7 (high dropout for small dataset)
  - Weight decay: 5e-3 (L2 regularization)
  - Early stopping: 150 epochs
  - Label smoothing: 0.1

Outputs
  models/best_model.pth         best checkpoint (by val accuracy)
  results/training_curves.png   loss & accuracy per epoch
  results/confusion_matrix.png  confusion matrix on test set
  results/metrics.json          final train / val / test metrics
"""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for all systems
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader, Dataset

# Import from unified model definition
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import SignGRU, save_checkpoint  # noqa: E402

# ── paths ──────────────────────────────────────────────────────────────────────
INDEX_PATH = ROOT / "data" / "processed" / "features_index.json"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "best_model.pth"
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ── hyper-parameters ───────────────────────────────────────────────────────────
N_FRAMES = 30
FEATURE_DIM = 225
HIDDEN_SIZE = 64
N_LAYERS = 2
DROPOUT = 0.5
BATCH_SIZE = 16          # smaller batches = less RAM per step
EPOCHS = 200
LR = 3e-4
WEIGHT_DECAY = 2e-3
EARLY_STOP_PATIENCE = 25
SEED = 42

CLASSES = [
    "hello", "please", "yes", "no", "help",
    "water", "food", "happy", "sad", "like",
    "time", "drink", "go", "dog", "mother",
    "father", "thankyou", "who", "bad",
]
N_CLASSES = len(CLASSES)

# ── reproducibility ────────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)   # limit CPU threads to reduce memory usage
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# Point order after mirroring: swap the two hands and the pose left/right pairs
POSE_MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9] + [
    i for left in range(11, 33, 2) for i in (left + 1, left)]
MIRROR_ORDER = list(range(21, 42)) + list(range(21)) + [42 + i for i in POSE_MIRROR]

# ── augmentations ──────────────────────────────────────────────────────────────
def augment(seq: np.ndarray) -> np.ndarray:
    """
    Apply random augmentations to a keypoint sequence.
    seq : (N_FRAMES, FEATURE_DIM) float32, layout [left(63), right(63), pose(99)],
    x/y/z per point, all zeros when a point was not detected.
    """
    pts = seq.reshape(len(seq), 75, 3).copy()
    present = np.any(pts != 0, axis=2)

    # 1. Time-warp: random speed changes along the time axis
    if random.random() < 0.7:
        steps = np.random.uniform(0.5, 1.5, len(pts) - 1)
        pos = np.concatenate([[0.0], np.cumsum(steps)])
        idx = np.round(pos / pos[-1] * (len(pts) - 1)).astype(int)
        pts, present = pts[idx], present[idx]

    # 2. Temporal crop + stretch back to N_FRAMES
    if random.random() < 0.6:
        crop = random.randint(1, 4)
        idx = np.linspace(crop, len(pts) - 1 - crop, len(pts)).round().astype(int)
        pts, present = pts[idx], present[idx]

    # 3. Horizontal flip: mirror x, swap hands + left/right pose
    if random.random() < 0.5:
        pts[..., 0][present] = 1.0 - pts[..., 0][present]
        order = np.array(MIRROR_ORDER)
        pts, present = pts[:, order], present[:, order]

    # 5. Random scale around image centre
    if random.random() < 0.5:
        scale = random.uniform(0.80, 1.20)
        pts[present] = (pts[present] - [0.5, 0.5, 0.0]) * scale + [0.5, 0.5, 0.0]

    # 6. Gaussian noise on detected landmarks
    if random.random() < 0.8:
        pts[present] += np.random.randn(present.sum(), 3) * random.uniform(0.005, 0.025)

    return pts.reshape(len(pts), -1).astype(np.float32)


# ── dataset ────────────────────────────────────────────────────────────────────
class SignDataset(Dataset):
    def __init__(self, samples: list[dict], augment_fn=None):
        """
        samples : list of dicts with keys word, label, file
        augment_fn : optional callable(ndarray) -> ndarray
        """
        self.samples = samples
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        entry = self.samples[idx]
        seq = np.load(entry["file"]).astype(np.float32)   # (30, 225)

        if self.augment_fn is not None:
            seq = self.augment_fn(seq)

        x = torch.from_numpy(seq)                          # (30, 225)
        y = torch.tensor(entry["label"], dtype=torch.long)
        return x, y


def load_splits(index_path: Path):
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Feature index not found: {index_path}\n"
            "Run python src/extract_features.py or import Kaggle data first."
        )

    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)

    train, val, test = [], [], []
    for vid_id, info in index.items():
        feature_path = Path(info["file"])
        if not feature_path.is_absolute():
            feature_path = ROOT / feature_path

        entry = {
            "vid_id": vid_id,
            "word": info["word"],
            "label": info["label"],
            "split": info["split"],
            "file": str(feature_path),
        }
        if info["split"] == "train":
            train.append(entry)
        elif info["split"] == "val":
            val.append(entry)
        elif info["split"] == "test":
            test.append(entry)

    return train, val, test


# Model is imported from src/model.py (SignGRU)


# ── training helpers ───────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None, device=DEVICE):
    """Run one epoch. If optimizer is None, run in eval mode."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)

    return total_loss / total, correct / total


def compute_confusion(model, loader, device=DEVICE):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(y.tolist())
    return all_labels, all_preds


# ── plots ──────────────────────────────────────────────────────────────────────
def save_training_curves(train_losses, val_losses, train_accs, val_accs, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label="Train")
    ax1.plot(val_losses, label="Val")
    ax1.set_title("Cross-entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(train_accs, label="Train")
    ax2.plot(val_accs, label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Training curves -> {path}")


def save_confusion_matrix(labels, preds, class_names, path):
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Confusion matrix -> {path}")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    # ── load data ──────────────────────────────────────────────────────────────
    train_samples, val_samples, test_samples = load_splits(INDEX_PATH)

    print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    # ── integrity checks ───────────────────────────────────────────────────────
    all_flat  = train_samples + val_samples + test_samples
    all_words  = {s["word"]  for s in all_flat}
    all_labels = {s["label"] for s in all_flat}

    unknown = all_words - set(CLASSES)
    assert not unknown, \
        f"Index contains signs not in CLASSES: {unknown}"
    assert max(all_labels) < N_CLASSES, \
        f"Label {max(all_labels)} out of range for {N_CLASSES} classes"
    print(f"Class integrity:  PASSED — {len(all_words)}/{N_CLASSES} signs present, all labels valid")

    train_ids = {s["vid_id"] for s in train_samples}
    val_ids   = {s["vid_id"] for s in val_samples}
    test_ids  = {s["vid_id"] for s in test_samples}
    assert train_ids.isdisjoint(val_ids),  "DATA LEAKAGE: train/val overlap!"
    assert train_ids.isdisjoint(test_ids), "DATA LEAKAGE: train/test overlap!"
    assert val_ids.isdisjoint(test_ids),   "DATA LEAKAGE: val/test overlap!"
    print("Split integrity:  PASSED — no overlap between train/val/test")

    # Augment only the training set. Val and test are never augmented.
    AUG_REPEAT = 3  # 3× augmentation — good balance of data vs RAM
    train_ds = SignDataset(train_samples * AUG_REPEAT, augment_fn=augment)
    val_ds   = SignDataset(val_samples)    # used only for checkpoint selection
    test_ds  = SignDataset(test_samples)   # never seen during training

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    # ── model, loss, optimizer ─────────────────────────────────────────────────
    model = SignGRU(
        input_size=FEATURE_DIM,
        hidden_size=HIDDEN_SIZE,
        n_layers=N_LAYERS,
        n_classes=N_CLASSES,
        dropout=DROPOUT,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── class-balanced loss ────────────────────────────────────────────────────
    # Inverse-frequency weighting: rare classes (help, who) get higher weight,
    # dominant classes (thankyou, no, sad) get lower weight.
    # This stops the model from winning by always predicting one class.
    label_counts = [0] * N_CLASSES
    for s in train_samples:
        label_counts[s["label"]] += 1
    total = sum(label_counts)
    class_weights = torch.tensor(
        [total / (N_CLASSES * max(c, 1)) for c in label_counts],
        dtype=torch.float32
    ).to(DEVICE)
    print(f"Class weights (min={class_weights.min():.2f}, max={class_weights.max():.2f})")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )

    # ── training loop ──────────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_epoch = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    no_improve = 0   # early stopping counter

    print(f"\nTraining for up to {EPOCHS} epochs (patience={EARLY_STOP_PATIENCE})...\n")

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)

        # Save best checkpoint by validation accuracy (no leakage — val is not in training)
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_epoch   = epoch
            no_improve   = 0
            save_checkpoint(
                model,
                MODEL_PATH,
                epoch=epoch,
                val_accuracy=vl_acc,
                classes=CLASSES,
                extra={"train_acc": tr_acc},
            )
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{EPOCHS} | "
                  f"Train loss={tr_loss:.3f} acc={tr_acc:.2%} | "
                  f"Val loss={vl_loss:.3f} acc={vl_acc:.2%} | "
                  f"LR={scheduler.get_last_lr()[0]:.2e}")

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} — no val improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

    print(f"\nVal accuracy of best checkpoint: {best_val_acc:.2%} at epoch {best_epoch}")

    # ── load best model for evaluation ────────────────────────────────────────
    from model import load_checkpoint
    model, _ = load_checkpoint(MODEL_PATH, device=DEVICE)

    # ── confusion matrix on test set (validation if there is no test) ────────────────────────────────────
    val_labels, val_preds = compute_confusion(model, val_loader)
    cm_labels, cm_preds = (compute_confusion(model, test_loader)
                           if test_samples else (val_labels, val_preds))
    save_confusion_matrix(
        cm_labels, cm_preds, CLASSES,
        RESULTS_DIR / "confusion_matrix.png"
    )

    # ── training curves ────────────────────────────────────────────────────────
    save_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        RESULTS_DIR / "training_curves.png"
    )

    # ── final metrics ──────────────────────────────────────────────────────────
    _, final_train_acc = run_epoch(model, train_loader, criterion)
    _, final_val_acc = run_epoch(model, val_loader, criterion)

    # Test set (may be very small — report with caveat)
    if len(test_samples) > 0:
        test_labels, test_preds = compute_confusion(model, test_loader)
        test_acc = sum(p == l for p, l in zip(test_preds, test_labels)) / len(test_labels)
        present_labels = sorted(set(test_labels))
        present_names = [CLASSES[i] for i in present_labels]
        test_report = classification_report(
            test_labels, test_preds,
            labels=present_labels,
            target_names=present_names,
            zero_division=0
        )
    else:
        test_acc = None
        test_report = "No test samples."

    present_val_labels = sorted(set(val_labels))
    present_val_names = [CLASSES[i] for i in present_val_labels]
    val_report = classification_report(
        val_labels, val_preds,
        labels=present_val_labels,
        target_names=present_val_names,
        zero_division=0
    )

    metrics = {
        "best_val_acc": round(best_val_acc, 4),
        "best_epoch": best_epoch,
        "final_train_acc": round(final_train_acc, 4),
        "final_val_acc": round(final_val_acc, 4),
        "test_acc": round(test_acc, 4) if test_acc is not None else None,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
        "aug_repeat": AUG_REPEAT,
        "epochs": EPOCHS,
        "hidden_size": HIDDEN_SIZE,
        "n_layers": N_LAYERS,
    }

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("\n========== FINAL RESULTS ==========")
    print(f"Train accuracy : {final_train_acc:.2%}")
    print(f"Val accuracy   : {final_val_acc:.2%}  (train accuracy is measured with augmentation)")
    if test_acc is not None:
        print(f"Test accuracy  : {test_acc:.2%}  (n={len(test_samples)}, treat with caution)")
    print(f"\nValidation classification report:\n{val_report}")
    if len(test_samples) > 0:
        print(f"Test classification report:\n{test_report}")
    print(f"\nMetrics saved -> {RESULTS_DIR / 'metrics.json'}")
    print(f"Model saved   -> {MODEL_PATH}")


if __name__ == "__main__":
    main()