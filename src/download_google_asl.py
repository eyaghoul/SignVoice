"""
download_google_asl.py
-----------------------
Downloads up to SAMPLES_PER_SIGN Google ASL parquet files per sign.
Writes to  data/raw/google_asl/train_landmark_files/<participant>/<seq>.parquet
Skips files already on disk  →  safe to re-run after a rate-limit.

Signs NOT in Google ASL 250 (help, woman, deaf) are silently skipped.
'mom' / 'dad' map to our 'mother' / 'father'.

Run:
    python src/download_google_asl.py
Then:
    python src/extract_google_asl.py
"""

import json, time
from pathlib import Path
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT            = Path(__file__).resolve().parent.parent
GOOGLE_ASL_DIR  = ROOT / "data" / "raw" / "google_asl"
TRAIN_CSV       = ROOT / "data" / "raw" / "google_asl_250" / "train.csv"
SELECTED_PATH   = ROOT / "data" / "selected_words.json"
SAMPLES_PER_SIGN = 50

# Signs that exist in Google ASL under a different name
ALIASES = {"mother": "mom", "father": "dad"}


def main():
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8-sig"))
    rows = pd.read_csv(TRAIN_CSV)

    # Build download list: for each of our signs, pick up to SAMPLES_PER_SIGN CSV rows
    targets = []
    for our_sign in selected:
        csv_sign = ALIASES.get(our_sign, our_sign)
        sign_rows = rows[rows["sign"] == csv_sign].head(SAMPLES_PER_SIGN)
        for _, row in sign_rows.iterrows():
            targets.append((our_sign, row["path"]))

    already_done = sum(
        1 for _, path in targets
        if (GOOGLE_ASL_DIR / path).exists()
    )
    to_download = len(targets) - already_done
    print(f"Target  : {len(targets)} files  ({len(selected)} signs × up to {SAMPLES_PER_SIGN})")
    print(f"On disk : {already_done}  →  need to download {to_download}\n")

    if to_download == 0:
        print("Nothing to download.")
        return

    api = KaggleApi()
    api.authenticate()

    downloaded = skipped = failed = 0

    for i, (our_sign, parquet_path) in enumerate(targets, 1):
        dest = GOOGLE_ASL_DIR / parquet_path
        if dest.exists():
            skipped += 1
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(3):          # up to 3 retries
            try:
                api.competition_download_file(
                    "asl-signs",
                    file_name=parquet_path,
                    path=str(dest.parent),
                    force=False,
                    quiet=True,
                )
                # Kaggle sometimes nests the path – flatten if needed
                nested = dest.parent / parquet_path
                if nested.exists() and not dest.exists():
                    nested.rename(dest)
                downloaded += 1
                time.sleep(0.5)           # 2 req/s – well under the limit
                break
            except Exception as e:
                if "429" in str(e):
                    wait = 90 * (attempt + 1)
                    print(f"  Rate-limited [{i}]  –  waiting {wait}s …")
                    time.sleep(wait)
                else:
                    print(f"  FAIL [{i}] {parquet_path}: {e}")
                    failed += 1
                    break

        if (downloaded + failed) % 50 == 0 and (downloaded + failed) > 0:
            print(f"  Progress {i}/{len(targets)}  "
                  f"downloaded={downloaded}  skipped={skipped}  failed={failed}")

    print(f"\n{'='*45}")
    print(f"Downloaded : {downloaded}")
    print(f"Skipped    : {skipped}  (already on disk)")
    print(f"Failed     : {failed}")
    print(f"\nNext: python src/extract_google_asl.py")


if __name__ == "__main__":
    main()
