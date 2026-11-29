"""Generate Kaggle submission CSV from the 3x5 CV baseline (Option B, selected by CV)."""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline_cv import (
    CALIBRATION_METHOD,
    SEED,
    build_censoring_mask_and_weights,
    estimate_inner_sigma,
    mixture_q909_budget,
)
from src.features import get_stable_features

TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "test.csv"
FOLDS_PATH = REPO_ROOT / "data" / "folds.csv"
SAMPLE_SUB_PATH = REPO_ROOT / "data" / "sample_submission.csv"
EXPERIMENTS_PATH = REPO_ROOT / "reports" / "experiments.md"
SUBMISSION_PATH = REPO_ROOT / "submissions" / "submission_baseline_B.csv"

OPTION = "B"


def validate_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame) -> None:
    """Validate submission schema, IDs, dtypes, and value bounds."""
    assert list(sub.columns) == ["id", "flag", "budget"], f"Bad columns: {sub.columns}"
    assert len(sub) == len(sample_sub), f"Expected {len(sample_sub)} rows, got {len(sub)}"
    assert (sub["id"].to_numpy() == sample_sub["id"].to_numpy()).all(), "ID order mismatch"
    assert not sub.isna().any().any(), "Submission contains NaNs"
    assert set(sub["flag"].unique()).issubset({0, 1}), f"Invalid flags: {sub['flag'].unique()}"
    assert np.isfinite(sub["budget"]).all(), "Budget contains non-finite values"
    assert (sub["budget"] >= 0.0).all(), "Budget contains negative values"
    assert (sub.loc[sub["flag"] == 0, "budget"] == 0.0).all(), "Non-zero budget when flag == 0"


def main() -> None:
    np.random.seed(SEED)
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    folds_df = pd.read_csv(FOLDS_PATH)
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    assert (train_df["id"].to_numpy() == folds_df["id"].to_numpy()).all()

    features = get_stable_features()
    X_train = train_df[features]
    X_test = test_df[features]
    y_fail = train_df["failure"].to_numpy(dtype=int)
    fu_days = train_df["followup_days"].to_numpy(dtype=float)
    y_cost = train_df["repair_cost"].to_numpy(dtype=float)
    y_log_all = np.log1p(np.nan_to_num(y_cost, nan=0.0))
    fail_mask = y_fail == 1
    fold_cols = [folds_df[f"rep{i}_fold"].to_numpy(dtype=int) for i in range(3)]

    n_test = len(test_df)
    n_models = len(fold_cols) * 5
    test_p_preds = np.zeros((n_models, n_test), dtype=float)
    test_mu_preds = np.zeros((n_models, n_test), dtype=float)
    test_sigmas = np.zeros(n_models, dtype=float)

    model_idx = 0
    for rep_idx, fcol in enumerate(fold_cols):
        rep_seed = SEED + rep_idx
        for fold in range(5):
            tr_idx = np.where(fcol != fold)[0]

            # 1. Failure classifier (Option B: drop healthy < 365d)
            keep_mask, weights = build_censoring_mask_and_weights(
                OPTION, y_fail[tr_idx], fu_days[tr_idx]
            )
            tr_sub = tr_idx[keep_mask]
            clf = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=rep_seed,
                n_jobs=-1,
                verbose=-1,
            )
            calibrated_clf = CalibratedClassifierCV(
                estimator=clf,
                method=CALIBRATION_METHOD,
                cv=3,
                n_jobs=-1,
            )
            calibrated_clf.fit(
                X_train.iloc[tr_sub],
                y_fail[tr_sub],
                sample_weight=weights,
            )
            test_p_preds[model_idx] = calibrated_clf.predict_proba(X_test)[:, 1]

            # 2. Repair-cost regressor (failures only)
            tr_fail = (fcol != fold) & fail_mask
            X_tr_fail = X_train.iloc[tr_fail]
            y_tr_log = y_log_all[tr_fail]
            sigma_fold = estimate_inner_sigma(X_tr_fail, y_tr_log, seed=rep_seed * 10 + fold)
            reg = HistGradientBoostingRegressor(
                max_depth=3,
                max_iter=150,
                learning_rate=0.05,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=rep_seed,
            )
            reg.fit(X_tr_fail, y_tr_log)
            test_mu_preds[model_idx] = reg.predict(X_test)
            test_sigmas[model_idx] = sigma_fold

            model_idx += 1

    p_test = test_p_preds.mean(axis=0)
    mu_test = test_mu_preds.mean(axis=0)
    sigma_test = np.full(n_test, float(test_sigmas.mean()), dtype=float)
    ec_test = np.maximum(0.0, np.expm1(mu_test + 0.5 * sigma_test**2))

    b_raw = mixture_q909_budget(p_test, mu_test, sigma_test)
    flag_test = ((p_test * 0.8 * ec_test) > 10.0).astype(int)
    budget_test = np.where(flag_test == 1, np.round(b_raw, 2), 0.0)

    sub = pd.DataFrame({"id": test_df["id"], "flag": flag_test, "budget": budget_test})
    validate_submission(sub, sample_sub)

    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUBMISSION_PATH, index=False)

    n_flagged = int(sub["flag"].sum())
    flagged_budgets = sub.loc[sub["flag"] == 1, "budget"]
    print(f"Saved validated submission to {SUBMISSION_PATH}")
    print(f"Rows: {len(sub)}, Flagged: {n_flagged} ({n_flagged / len(sub):.2%})")
    print(
        f"Test p quantiles (p50, p95, p99, max): "
        f"{np.quantile(p_test, [0.5, 0.95, 0.99, 1.0])}"
    )
    if n_flagged > 0:
        print(
            f"Flagged budget summary -> min: {flagged_budgets.min():.2f}, "
            f"median: {flagged_budgets.median():.2f}, mean: {flagged_budgets.mean():.2f}, "
            f"max: {flagged_budgets.max():.2f}, non-zero budgets: {int((flagged_budgets > 0).sum())}"
        )

    with EXPERIMENTS_PATH.open("a", encoding="utf-8") as f:
        f.write(
            f"### Baseline Submission (`src/predict_baseline.py`)\n"
            f"- **Selected purely by CV:** Option `{OPTION}` (`58,768.86 ± 5,050.43` CV cost)\n"
            f"- **Ensemble:** 15 fold models (`3` repeats × `5` folds), `157` stable features, `SEED = 42`\n"
            f"- **Output:** `submissions/submission_baseline_B.csv` (`{len(sub)}` rows, `{n_flagged}` flagged = `{n_flagged / len(sub):.2%}`, non-zero budgets: `{int((flagged_budgets > 0).sum())}`)\n\n"
        )


if __name__ == "__main__":
    main()
