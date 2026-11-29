# Experiment Log
## Exp 01 — Baseline CV (`src/baseline_cv.py`)
- **Features:** `157` stable sensors (`src/features.py`)
- **Splits:** `data/folds.csv` (3 repeats × 5-fold stratified on `failure`, seeds `0, 1, 2`)
- **Seeds:** `SEED = 42` (`SEED + rep` per repeat)

### 1. Repair-Cost Model (`HistGradientBoostingRegressor` on `log1p(repair_cost)`, failures only)
- **OOF `R2` (`log1p`):** `0.6349 ± 0.0158`
- **OOF Spearman:** `0.7581 ± 0.0042`
- **OOF MAE (`expm1`):** `334.12 ± 4.35`
- **OOF MAE (smeared `E[C|fail]`):** `365.45 ± 10.23`
- **Saved OOF:** `data/oof_c.csv` (`id, value`, 3-repeat mean `E[C|fail]`)

### 2. Failure Models (`LGBMClassifier`) & 3. Decision Cost (`src/metrics.py`)
- **Flag-nobody baseline cost:** `195,476.00`

| Option | Censoring Strategy | OOF Log-Loss (mean ± std) | OOF AP (mean ± std) | Simple Rule Cost (`p*0.8*E[C]>10`) | Flagged (Simple) | Full Expected-Shortfall Cost | Flagged (ES) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | all rows | 0.02150 ± 0.00025 | 0.52717 ± 0.00778 | **69,874.30 ± 3,657.65** | 575 | 69,889.93 ± 3,672.19 | 577 |
| B | drop healthy < 365d | 0.02471 ± 0.00038 | 0.54538 ± 0.00836 | **58,768.86 ± 5,050.43** | 809 | 58,801.32 ± 5,060.80 | 815 |
| C | drop healthy < 270d | 0.02299 ± 0.00042 | 0.54578 ± 0.00118 | **61,101.89 ± 959.61** | 726 | 61,126.41 ± 976.17 | 732 |
| D | weight healthy followup_days/365 | 0.02110 ± 0.00037 | 0.53014 ± 0.00750 | **67,039.37 ± 3,159.52** | 607 | 67,065.73 ± 3,160.50 | 611 |

- **Saved OOFs:** `data/oof_p_A.csv`, `data/oof_p_B.csv`, `data/oof_p_C.csv`, `data/oof_p_D.csv`

### Baseline Submission (`src/predict_baseline.py`)
- **Selected purely by CV:** Option `B` (`58,768.86 ± 5,050.43` CV cost)
- **Ensemble:** 15 fold models (`3` repeats × `5` folds), `157` stable features, `SEED = 42`
- **Output:** `submissions/submission_baseline_B.csv` (`20000` rows, `772` flagged = `3.86%`, non-zero budgets: `685`)

### Baseline Submission (`src/predict_baseline.py`)
- **Selected purely by CV:** Option `B` (`58,768.86 ± 5,050.43` CV cost)
- **Ensemble:** 15 fold models (`3` repeats × `5` folds), `157` stable features, `SEED = 42`
- **Output:** `submissions/submission_baseline_B.csv` (`20000` rows, `1254` flagged = `6.27%`, non-zero budgets: `939`)

