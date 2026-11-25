"""Generate repeated stratified 5-fold CV splits in data/folds.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
FOLDS_PATH = REPO_ROOT / "data" / "folds.csv"
SEEDS = (0, 1, 2)
N_SPLITS = 5


def make_folds(
    train_path: Path = TRAIN_PATH,
    output_path: Path = FOLDS_PATH,
    seeds: tuple[int, ...] = SEEDS,
    n_splits: int = N_SPLITS,
) -> pd.DataFrame:
    """Create repeated stratified K-fold assignments stratified on `failure`."""
    train_df = pd.read_csv(train_path, usecols=["id", "failure"])
    folds_df = pd.DataFrame({"id": train_df["id"]})
    y = train_df["failure"].to_numpy()

    for rep_idx, seed in enumerate(seeds):
        np.random.seed(seed)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_col = np.full(len(train_df), -1, dtype=int)
        for fold_idx, (_, val_idx) in enumerate(skf.split(train_df, y)):
            fold_col[val_idx] = fold_idx
        assert (fold_col >= 0).all() and (fold_col < n_splits).all()
        folds_df[f"rep{rep_idx}_fold"] = fold_col

    output_path.parent.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(output_path, index=False)
    return folds_df


if __name__ == "__main__":
    df = make_folds()
    print(f"Saved {FOLDS_PATH} with shape {df.shape} and columns {list(df.columns)}")
    train_y = pd.read_csv(TRAIN_PATH, usecols=["failure"])["failure"]
    for col in [f"rep{i}_fold" for i in range(len(SEEDS))]:
        counts = train_y.groupby(df[col]).agg(["count", "sum"])
        print(f"\n{col} fold counts & failures:\n{counts.to_string()}")
