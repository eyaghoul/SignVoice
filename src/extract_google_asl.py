"""
extract_google_asl.py
----------------------
Converts downloaded Google ASL parquet files → .npy landmark sequences.
Merges results into features_index.json (preserves existing rec_ entries).

Handles aliases: 'mom' → 'mother', 'dad' → 'father' (CSV uses different names).

Usage:
    python src/extract_google_asl.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT           = Path(__file__).resolve().parent.parent
GOOGLE_ASL_DIR = ROOT / "data" / "raw" / "google_asl"
TRAIN_CSV      = ROOT / "data" / "raw" / "google_asl_250" / "train.csv"
SELECTED_PATH  = ROOT / "data" / "selected_words.json"
LANDMARK_DIR   = ROOT / "data" / "processed" / "landmarks"
INDEX_PATH     = ROOT / "data" / "processed" / "features_index.json"

N_FRAMES    = 30
FEATURE_DIM = 225

# Google ASL CSV uses these names; we map them to our canonical class names
ALIASES = {
    "mom": "mother",
    "dad": "father",
}

LANDMARK_DIR.mkdir(parents=True, exist_ok=True)


# ── helpers ────────────────────────────────────────────────────────────────────
def resample(frames: list) -> np.ndarray:
    arr = np.asarray(frames, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)  # safety
    if arr.shape[0] == 0:
        return np.zeros((N_FRAMES, FEATURE_DIM), dtype=np.float32)
    if arr.shape[0] == N_FRAMES:
        return arr
    indices = np.linspace(0, arr.shape[0] - 1, N_FRAMES).astype(int)
    return arr[indices]


def parquet_to_sequence(path: Path) -> np.ndarray:
    df = pd.read_parquet(path)
    vectors = []
    for _, frame_rows in df.groupby("frame", sort=True):
        left  = np.zeros((21, 3), dtype=np.float32)
        right = np.zeros((21, 3), dtype=np.float32)
        pose  = np.zeros((33, 3), dtype=np.float32)

        for row in frame_rows.itertuples(index=False):
            idx = int(row.landmark_index)
            x = float(row.x) if not (row.x != row.x) else 0.0  # NaN check
            y = float(row.y) if not (row.y != row.y) else 0.0
            z = float(row.z) if not (row.z != row.z) else 0.0
            xyz = np.array([x, y, z], dtype=np.float32)
            if row.type == "left_hand"  and 0 <= idx < 21:
                left[idx]  = xyz
            elif row.type == "right_hand" and 0 <= idx < 21:
                right[idx] = xyz
            elif row.type == "pose"       and 0 <= idx < 33:
                pose[idx]  = xyz

        vectors.append(np.concatenate([left, right, pose]).reshape(-1))

    return resample(vectors)


def split_for_sequence(sequence_id: str) -> str:
    """Deterministic train/val/test split based on sequence_id."""
    r = int(sequence_id) % 10
    if r == 0:
        return "test"
    if r == 1:
        return "val"
    return "train"


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    selected_words = json.loads(SELECTED_PATH.read_text(encoding="utf-8-sig"))

    # Build a lookup that covers both canonical names and their CSV aliases
    # e.g. both "mother" and "mom" → label for "mother"
    alias_to_canonical = {}
    for csv_name, canonical in ALIASES.items():
        if canonical in selected_words:
            alias_to_canonical[csv_name] = canonical
    # also identity mapping for all selected words
    for w in selected_words:
        alias_to_canonical[w] = w

    csv_sign_names = set(alias_to_canonical)   # names that appear in the CSV

    rows = pd.read_csv(TRAIN_CSV)
    rows = rows[rows["sign"].isin(csv_sign_names)]

    # Load existing index to merge into (preserves rec_ and already-done google_ entries)
    existing_index: dict = {}
    if INDEX_PATH.exists():
        existing_index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    # Find all parquet files on disk
    parquet_dir = GOOGLE_ASL_DIR / "train_landmark_files"
    if not parquet_dir.exists():
        print(f"No parquets found at {parquet_dir}")
        return

    parquets = list(parquet_dir.glob("*/*.parquet"))
    print(f"Parquet files on disk : {len(parquets)}")

    # Match each parquet to a CSV row
    to_process = []
    for parquet in parquets:
        relative = parquet.relative_to(GOOGLE_ASL_DIR).as_posix()
        match = rows[rows["path"].str.rstrip("/") == relative]
        if match.empty:
            continue
        to_process.append((parquet, match.iloc[0]))

    print(f"Matched to CSV        : {len(to_process)}")
    print(f"Converting...\n")

    success  = 0
    skipped  = 0
    failed   = 0

    for parquet, row in to_process:
        csv_sign    = str(row["sign"])
        canonical   = alias_to_canonical.get(csv_sign)
        if canonical is None or canonical not in selected_words:
            continue

        sequence_id = str(row["sequence_id"])
        vid_id      = f"google_{sequence_id}"
        out_path    = LANDMARK_DIR / f"{vid_id}.npy"

        if out_path.exists() and vid_id in existing_index:
            skipped += 1
            continue

        try:
            sequence = parquet_to_sequence(parquet)
        except Exception as e:
            print(f"  FAIL {parquet.name}: {e}")
            failed += 1
            continue

        np.save(out_path, sequence)

        existing_index[vid_id] = {
            "word":   canonical,
            "label":  selected_words[canonical],
            "split":  split_for_sequence(sequence_id),
            "file":   out_path.relative_to(ROOT).as_posix(),
            "source": "google_asl",
        }
        success += 1
        print(f"  OK  {vid_id}  ({canonical})")

    # Save merged index
    INDEX_PATH.write_text(
        json.dumps(existing_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n========== EXTRACTION SUMMARY ==========")
    print(f"Converted : {success}")
    print(f"Skipped   : {skipped}  (already done)")
    print(f"Failed    : {failed}")
    print(f"Index     : {INDEX_PATH}")

    from collections import Counter
    counts = Counter(v["word"] for v in existing_index.values())
    splits = Counter(v["split"] for v in existing_index.values())
    print(f"\nTotal indexed: {len(existing_index)}  "
          f"(train={splits['train']}, val={splits['val']}, test={splits['test']})")
    print(f"\nSamples per class:")
    for word, n in sorted(counts.items()):
        print(f"  {word:12} {n:3}  {'█' * n}")


if __name__ == "__main__":
    main()
