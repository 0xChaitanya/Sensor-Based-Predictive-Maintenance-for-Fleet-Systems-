"""Baseline 3-repeat 5-fold CV for repair cost and failure models."""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, log_loss, mean_absolute_error, r2_score
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import get_stable_features
from src.metrics import total_cost

SEED = 42
CALIBRATION_METHOD = "isotonic"
TRAIN_PATH = REPO_ROOT / "data" / "train.csv"
FOLDS_PATH = REPO_ROOT / "data" / "folds.csv"
EXPERIMENTS_PATH = REPO_ROOT / "reports" / "experiments.md"
DATA_DIR = REPO_ROOT / "data"

CENSORING_OPTIONS: tuple[str, ...] = ("A", "B", "C", "D")


def estimate_inner_sigma(X_fail: pd.DataFrame, y_log_fail: np.ndarray, seed: int) -> float:
    """Estimate out-of-fold residual std on log1p(repair_cost) inside training failures."""
    inner_kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    inner_oof = np.zeros(len(y_log_fail), dtype=float)
    for tr_i, va_i in inner_kf.split(X_fail):
        model = HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )
        model.fit(X_fail.iloc[tr_i], y_log_fail[tr_i])
        inner_oof[va_i] = model.predict(X_fail.iloc[va_i])
    return float(np.std(y_log_fail - inner_oof, ddof=1))


def mixture_q909_budget(p: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Compute predicted 0.909-quantile of zero-inflated lognormal mixture (0 when p < 0.09)."""
    b = np.zeros_like(p, dtype=float)
    mask = p > 0.091
    if np.any(mask):
        alpha = np.clip(1.0 - 0.091 / p[mask], 1e-6, 1.0 - 1e-6)
        z = stats.norm.ppf(alpha)
        b[mask] = np.maximum(0.0, np.expm1(mu[mask] + sigma[mask] * z))
    return b


def expected_flagged_cost_lognormal(
    p: np.ndarray, mu: np.ndarray, sigma: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Analytical expected cost when flagging with budget b under log1p-normal severity."""
    e_c = np.maximum(0.0, np.expm1(mu + 0.5 * sigma**2))
    k = 1.0 + b
    d1 = (mu + sigma**2 - np.log(k)) / np.maximum(sigma, 1e-9)
    d2 = d1 - sigma
    e_shortfall = np.maximum(
        0.0, np.exp(mu + 0.5 * sigma**2) * stats.norm.cdf(d1) - k * stats.norm.cdf(d2)
    )
    e_surplus = np.maximum(0.0, e_shortfall + b - e_c)
    return 10.0 + (1.0 - p) * (0.02 * b) + p * (0.20 * e_shortfall + 0.02 * e_surplus)


def run_repair_cost_cv(
    X: pd.DataFrame, y_fail: np.ndarray, y_cost: np.ndarray, fold_cols: list[np.ndarray]
) -> dict[str, object]:
    """Run 3-repeat 5-fold CV for repair_cost on failures only."""
    n_rows = len(X)
    n_reps = len(fold_cols)
    oof_mu = np.zeros((n_reps, n_rows), dtype=float)
    oof_sigma = np.zeros((n_reps, n_rows), dtype=float)
    oof_ec = np.zeros((n_reps, n_rows), dtype=float)

    rep_metrics = []
    fail_mask = y_fail == 1
    y_log_all = np.log1p(np.nan_to_num(y_cost, nan=0.0))

    for rep_idx, fcol in enumerate(fold_cols):
        rep_seed = SEED + rep_idx
        for fold in range(5):
            tr_fail = (fcol != fold) & fail_mask
            va_all = fcol == fold

            X_tr_fail = X.iloc[tr_fail]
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

            mu_val = reg.predict(X.iloc[va_all])
            oof_mu[rep_idx, va_all] = mu_val
            oof_sigma[rep_idx, va_all] = sigma_fold
            oof_ec[rep_idx, va_all] = np.maximum(0.0, np.expm1(mu_val + 0.5 * sigma_fold**2))

        mu_f = oof_mu[rep_idx, fail_mask]
        c_true_f = y_cost[fail_mask]
        c_med_f = np.maximum(0.0, np.expm1(mu_f))
        rep_metrics.append(
            {
                "rep": rep_idx,
                "r2_log1p": float(r2_score(np.log1p(c_true_f), mu_f)),
                "spearman": float(stats.spearmanr(c_true_f, c_med_f).statistic),
                "mae_expm1": float(mean_absolute_error(c_true_f, c_med_f)),
                "mae_smeared": float(mean_absolute_error(c_true_f, oof_ec[rep_idx, fail_mask])),
                "mean_sigma": float(oof_sigma[rep_idx, fail_mask].mean()),
            }
        )

    return {
        "oof_mu": oof_mu,
        "oof_sigma": oof_sigma,
        "oof_ec": oof_ec,
        "rep_metrics": pd.DataFrame(rep_metrics),
    }


def build_censoring_mask_and_weights(
    option: str, y_tr: np.ndarray, fu_tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return boolean training mask and sample weights for censoring option A/B/C/D."""
    if option == "A":
        return np.ones(len(y_tr), dtype=bool), None
    if option == "B":
        return (y_tr == 1) | (fu_tr == 365), None
    if option == "C":
        return (y_tr == 1) | (fu_tr >= 270), None
    if option == "D":
        weights = np.where(y_tr == 1, 1.0, fu_tr / 365.0)
        return np.ones(len(y_tr), dtype=bool), weights
    raise ValueError(f"Unknown censoring option: {option}")


def run_failure_cv(
    X: pd.DataFrame,
    y_fail: np.ndarray,
    fu_days: np.ndarray,
    fold_cols: list[np.ndarray],
    option: str,
    calibration_method: str = CALIBRATION_METHOD,
) -> dict[str, object]:
    """Run 3-repeat 5-fold CV for LightGBM failure classifier under one censoring option."""
    n_rows = len(X)
    n_reps = len(fold_cols)
    oof_p = np.zeros((n_reps, n_rows), dtype=float)
    rep_metrics = []

    for rep_idx, fcol in enumerate(fold_cols):
        rep_seed = SEED + rep_idx
        for fold in range(5):
            tr_idx = np.where(fcol != fold)[0]
            va_idx = np.where(fcol == fold)[0]

            keep_mask, weights = build_censoring_mask_and_weights(
                option, y_fail[tr_idx], fu_days[tr_idx]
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
                method=calibration_method,
                cv=3,
                n_jobs=-1,
            )
            calibrated_clf.fit(
                X.iloc[tr_sub],
                y_fail[tr_sub],
                sample_weight=weights,
            )
            oof_p[rep_idx, va_idx] = calibrated_clf.predict_proba(X.iloc[va_idx])[:, 1]

        rep_metrics.append(
            {
                "rep": rep_idx,
                "logloss": float(log_loss(y_fail, oof_p[rep_idx])),
                "ap": float(average_precision_score(y_fail, oof_p[rep_idx])),
            }
        )

    return {"oof_p": oof_p, "rep_metrics": pd.DataFrame(rep_metrics)}


def evaluate_decisions(
    oof_p: np.ndarray,
    oof_mu: np.ndarray,
    oof_sigma: np.ndarray,
    oof_ec: np.ndarray,
    c_true: np.ndarray,
) -> pd.DataFrame:
    """Evaluate simple and expected-shortfall decision rules per repeat using src/metrics.py."""
    rows = []
    for rep_idx in range(oof_p.shape[0]):
        p = oof_p[rep_idx]
        mu = oof_mu[rep_idx]
        sig = oof_sigma[rep_idx]
        ec = oof_ec[rep_idx]

        b = mixture_q909_budget(p, mu, sig)

        # Simple rule: flag if p * 0.8 * E[C|fail] > 10
        flag_simple = (p * 0.8 * ec) > 10.0
        cost_simple = total_cost(flag_simple, b, c_true)

        # Expected-shortfall rule: flag if E[cost|not flagged] > E[cost|flagged]
        e_not_flagged = p * ec
        e_flagged = expected_flagged_cost_lognormal(p, mu, sig, b)
        flag_es = e_not_flagged > e_flagged
        cost_es = total_cost(flag_es, b, c_true)

        rows.append(
            {
                "rep": rep_idx,
                "n_flagged_simple": int(flag_simple.sum()),
                "cost_simple": float(cost_simple),
                "n_flagged_es": int(flag_es.sum()),
                "cost_es": float(cost_es),
            }
        )
    return pd.DataFrame(rows)


def save_oof_csv(ids: pd.Series, values: np.ndarray, path: Path) -> None:
    """Save OOF predictions in (id, value) format."""
    pd.DataFrame({"id": ids, "value": values}).to_csv(path, index=False)


def append_experiments_log(
    cost_res: dict[str, object],
    failure_summaries: list[dict[str, object]],
    flag_nobody_cost: float,
) -> None:
    """Append baseline CV experiment results to reports/experiments.md."""
    EXPERIMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    header_needed = not EXPERIMENTS_PATH.exists() or EXPERIMENTS_PATH.stat().st_size == 0

    cm = cost_res["rep_metrics"]
    lines = []
    if header_needed:
        lines.append("# Experiment Log\n")

    lines.append("## Exp 01 — Baseline CV (`src/baseline_cv.py`)\n")
    lines.append(
        "- **Features:** `157` stable sensors (`src/features.py`)\n"
        "- **Splits:** `data/folds.csv` (3 repeats × 5-fold stratified on `failure`, seeds `0, 1, 2`)\n"
        "- **Seeds:** `SEED = 42` (`SEED + rep` per repeat)\n\n"
    )

    lines.append("### 1. Repair-Cost Model (`HistGradientBoostingRegressor` on `log1p(repair_cost)`, failures only)\n")
    lines.append(
        f"- **OOF `R2` (`log1p`):** `{cm['r2_log1p'].mean():.4f} ± {cm['r2_log1p'].std(ddof=1):.4f}`\n"
        f"- **OOF Spearman:** `{cm['spearman'].mean():.4f} ± {cm['spearman'].std(ddof=1):.4f}`\n"
        f"- **OOF MAE (`expm1`):** `{cm['mae_expm1'].mean():.2f} ± {cm['mae_expm1'].std(ddof=1):.2f}`\n"
        f"- **OOF MAE (smeared `E[C|fail]`):** `{cm['mae_smeared'].mean():.2f} ± {cm['mae_smeared'].std(ddof=1):.2f}`\n"
        f"- **Saved OOF:** `data/oof_c.csv` (`id, value`, 3-repeat mean `E[C|fail]`)\n\n"
    )

    lines.append("### 2. Failure Models (`LGBMClassifier`) & 3. Decision Cost (`src/metrics.py`)\n")
    lines.append(f"- **Flag-nobody baseline cost:** `{flag_nobody_cost:,.2f}`\n\n")
    lines.append(
        "| Option | Censoring Strategy | OOF Log-Loss (mean ± std) | OOF AP (mean ± std) | Simple Rule Cost (`p*0.8*E[C]>10`) | Flagged (Simple) | Full Expected-Shortfall Cost | Flagged (ES) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    for row in failure_summaries:
        lines.append(
            f"| {row['option']} | {row['desc']} | "
            f"{row['logloss_mean']:.5f} ± {row['logloss_std']:.5f} | "
            f"{row['ap_mean']:.5f} ± {row['ap_std']:.5f} | "
            f"**{row['cost_simple_mean']:,.2f} ± {row['cost_simple_std']:,.2f}** | "
            f"{row['flagged_simple_mean']:.0f} | "
            f"{row['cost_es_mean']:,.2f} ± {row['cost_es_std']:,.2f} | "
            f"{row['flagged_es_mean']:.0f} |\n"
        )
    lines.append("\n- **Saved OOFs:** `data/oof_p_A.csv`, `data/oof_p_B.csv`, `data/oof_p_C.csv`, `data/oof_p_D.csv`\n\n")

    with EXPERIMENTS_PATH.open("a", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    np.random.seed(SEED)
    train_df = pd.read_csv(TRAIN_PATH)
    folds_df = pd.read_csv(FOLDS_PATH)
    assert (train_df["id"].to_numpy() == folds_df["id"].to_numpy()).all()

    features = get_stable_features()
    X = train_df[features]
    y_fail = train_df["failure"].to_numpy(dtype=int)
    fu_days = train_df["followup_days"].to_numpy(dtype=float)
    y_cost = train_df["repair_cost"].to_numpy(dtype=float)
    c_true = np.nan_to_num(y_cost, nan=0.0)
    fold_cols = [folds_df[f"rep{i}_fold"].to_numpy(dtype=int) for i in range(3)]

    flag_nobody_cost = total_cost(np.zeros(len(train_df), dtype=int), 0.0, c_true)

    print("=== 1. Repair-Cost Model (HistGradientBoostingRegressor on log1p) ===")
    cost_res = run_repair_cost_cv(X, y_fail, y_cost, fold_cols)
    cm = cost_res["rep_metrics"]
    print(cm.to_string(index=False))
    print(
        f"Mean ± std across 3 repeats -> "
        f"R2(log1p): {cm['r2_log1p'].mean():.4f} ± {cm['r2_log1p'].std(ddof=1):.4f}, "
        f"Spearman: {cm['spearman'].mean():.4f} ± {cm['spearman'].std(ddof=1):.4f}, "
        f"MAE(expm1): {cm['mae_expm1'].mean():.2f} ± {cm['mae_expm1'].std(ddof=1):.2f}"
    )

    oof_c_mean = cost_res["oof_ec"].mean(axis=0)
    save_oof_csv(train_df["id"], oof_c_mean, DATA_DIR / "oof_c.csv")

    descriptions = {
        "A": "all rows",
        "B": "drop healthy < 365d",
        "C": "drop healthy < 270d",
        "D": "weight healthy followup_days/365",
    }

    print(f"\n=== 2 & 3. Failure Models & Decision Costs (Flag-nobody = {flag_nobody_cost:,.2f}) ===")
    failure_summaries = []
    for opt in CENSORING_OPTIONS:
        f_res = run_failure_cv(X, y_fail, fu_days, fold_cols, opt)
        fm = f_res["rep_metrics"]
        dec = evaluate_decisions(
            f_res["oof_p"],
            cost_res["oof_mu"],
            cost_res["oof_sigma"],
            cost_res["oof_ec"],
            c_true,
        )

        oof_p_mean = f_res["oof_p"].mean(axis=0)
        save_oof_csv(train_df["id"], oof_p_mean, DATA_DIR / f"oof_p_{opt}.csv")

        summary = {
            "option": opt,
            "desc": descriptions[opt],
            "logloss_mean": float(fm["logloss"].mean()),
            "logloss_std": float(fm["logloss"].std(ddof=1)),
            "ap_mean": float(fm["ap"].mean()),
            "ap_std": float(fm["ap"].std(ddof=1)),
            "cost_simple_mean": float(dec["cost_simple"].mean()),
            "cost_simple_std": float(dec["cost_simple"].std(ddof=1)),
            "flagged_simple_mean": float(dec["n_flagged_simple"].mean()),
            "cost_es_mean": float(dec["cost_es"].mean()),
            "cost_es_std": float(dec["cost_es"].std(ddof=1)),
            "flagged_es_mean": float(dec["n_flagged_es"].mean()),
        }
        failure_summaries.append(summary)

        print(
            f"Option {opt} ({descriptions[opt]}): "
            f"logloss={summary['logloss_mean']:.5f}±{summary['logloss_std']:.5f}, "
            f"AP={summary['ap_mean']:.5f}±{summary['ap_std']:.5f} | "
            f"Simple Cost={summary['cost_simple_mean']:,.2f}±{summary['cost_simple_std']:,.2f} "
            f"(flagged={summary['flagged_simple_mean']:.0f}, vs nobody={summary['cost_simple_mean'] - flag_nobody_cost:+,.2f}) | "
            f"ES Cost={summary['cost_es_mean']:,.2f}±{summary['cost_es_std']:,.2f} "
            f"(flagged={summary['flagged_es_mean']:.0f})"
        )

    append_experiments_log(cost_res, failure_summaries, flag_nobody_cost)
    print(f"\nAppended experiment log to {EXPERIMENTS_PATH}")


if __name__ == "__main__":
    main()
