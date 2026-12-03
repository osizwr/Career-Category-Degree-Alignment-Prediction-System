"""Write the fixed 70/30 split: data/training-data.csv and data/testing-data.csv.

Source: data/final-model.csv + data/new-entered-data.csv (saved questionnaire
entries). Stratified by work_category with config.RANDOM_STATE, so running it
again on the same sources gives the same two files.

Once both files exist, `python main.py train` (and tune, ablation, explain,
recommend, batch, predict) read THESE files instead of final-model.csv and
no longer split at random. Re-run this script after editing final-model.csv,
or to fold newly saved entries into a fresh 70/30 split. Until then, new
entries are added to the training side only.

    python scripts/split_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from career_system import config as cfg  # noqa: E402
from career_system import features as feat  # noqa: E402


def main() -> None:
    columns = list(feat.RAW_COLUMNS)
    parts = [pd.read_csv(cfg.DATASET_PATH)[columns]]
    if cfg.NEW_ENTRIES_PATH.exists():
        parts.append(pd.read_csv(cfg.NEW_ENTRIES_PATH)[columns])
    df = pd.concat(parts, ignore_index=True)
    feat.validate_raw_frame(df, require_target=True)
    if df["student_id"].duplicated().any():
        sys.exit(f"Duplicate student ids: {sorted(df.loc[df['student_id'].duplicated(), 'student_id'])}")

    # Same rule as training: categories too small to split are left out.
    df, dropped = feat.modelling_frame(df)
    for category, ids in dropped.items():
        print(f"  Left out ({category}, fewer than {cfg.MIN_CLASS_MEMBERS}): {', '.join(ids)}")

    train_idx, test_idx = train_test_split(
        df.index.to_numpy(), test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE, stratify=df[cfg.TARGET_COLUMN],
    )
    for path, idx in ((cfg.TRAIN_SPLIT_PATH, train_idx), (cfg.TEST_SPLIT_PATH, test_idx)):
        part = df.loc[sorted(idx)]
        part.to_csv(path, index=False)
        counts = part[cfg.TARGET_COLUMN].value_counts().to_dict()
        print(f"  {path.relative_to(ROOT)}: {len(part)} rows  {counts}")


if __name__ == "__main__":
    main()
