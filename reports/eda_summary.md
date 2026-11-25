# Exploratory Data Analysis Summary (Stage 2)

Source notebook: [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)  
Cost metric module: [src/metrics.py](../src/metrics.py)  
Random seed: `42`

---

## 1. Dataset Shape, Target Rate, and Missingness

| Split | Rows | Columns | Duplicate IDs | Notes |
| --- | ---: | ---: | ---: | --- |
| `data/train.csv` | 56,000 | 174 | 0 | `id`, `followup_days`, `failure`, `repair_cost`, `s000`–`s169` |
| `data/test.csv` | 20,000 | 171 | 0 | `id`, `s000`–`s169` (no `followup_days`, `failure`, `repair_cost`) |
| `data/sample_submission.csv` | 20,000 | 3 | 0 | `id`, `flag`, `budget` |

- **Failure rate:** `397 / 56,000` (`0.7089%`).
- **`repair_cost` missingness:** Missing (`NaN`) for all `55,603` vehicles with `failure == 0`, and non-missing (`0` missing) for all `397` vehicles with `failure == 1`.
- **Sensor missingness (`170` sensors):**
  - Train missing share: mean `8.28%`, median `1.14%`, min `0.00%` (`1` sensor with `0` missing), max `82.64%` (`s166`).
  - Test missing share: mean `9.13%`, median `1.20%`, min `0.00%`, max `100.00%` (`s047`).
  - `8` sensors have `> 50%` missing values in train: `s166` (`82.64%`), `s108` (`81.73%`), `s121` (`80.11%`), `s100` (`77.83%`), `s021` (`77.38%`), `s147` (`77.38%`), `s072` (`73.91%`), `s074` (`66.47%`).

---

## 2. Distribution of `repair_cost`

Among the `397` failing vehicles (`failure == 1`):
- **Mean:** `492.38`, **Std:** `993.73`, **Skewness:** `5.02`
- **Total repair cost (`sum`):** `195,476.00`
- Strongly right-skewed and approximately log-normal / heavy-tailed on log10 scale.

| Percentile | `repair_cost` (`failure == 1`) | `repair_cost` (all 56,000, `0` if no failure) |
| ---: | ---: | ---: |
| 1.0% | 5.00 | 0.00 |
| 5.0% | 5.00 | 0.00 |
| 10.0% | 16.60 | 0.00 |
| 25.0% | 71.00 | 0.00 |
| 50.0% | 176.00 | 0.00 |
| 75.0% | 488.00 | 0.00 |
| 90.0% | 1,094.40 | 0.00 |
| 90.9% | 1,184.70 | 0.00 |
| 95.0% | 1,693.20 | 0.00 |
| 99.0% | 6,846.64 | 0.00 |
| 99.5% | 7,183.66 | 89.00 |
| 100.0% | 8,000.00 | 8,000.00 |

---

## 3. Distribution of `followup_days` and Short vs. Full Follow-Up Failure Rates

| Follow-up Group | Vehicles | Share | Failures | Failure Rate | Mean `followup_days` | Mean `repair_cost` (if fail) | Median `repair_cost` (if fail) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full (`365d`) | 43,806 | 78.23% | 291 | 0.6643% | 365.00 | 543.19 | 176.00 |
| Short (`< 365d`) | 12,194 | 21.78% | 106 | 0.8693% | 188.78 | 352.91 | 176.50 |

Breakdown by `followup_days` bin:

| `followup_days` Bin | Vehicles | Failures | Failure Rate | Mean `repair_cost` (if fail) |
| --- | ---: | ---: | ---: | ---: |
| `1–90d` | 2,705 | 2 | 0.0739% | 262.00 |
| `91–180d` | 3,144 | 15 | 0.4771% | 358.47 |
| `181–270d` | 3,050 | 26 | 0.8525% | 260.46 |
| `271–364d` | 3,295 | 63 | 1.9120% | 392.62 |
| `365d` (full) | 43,806 | 291 | 0.6643% | 543.19 |

**Takeaway:** `21.78%` of training vehicles have truncated follow-up (`< 365` days), with non-uniform failure rates across follow-up horizons (peaking at `1.91%` in `271–364d` vs `0.66%` at `365d` and `0.07%` in `1–90d`), indicating informative censoring / exposure effects that `failure`-only modeling should account for.

---

## 4. Sensor Signal for `repair_cost`

`repair_cost` is strongly predictable from the sensor readings among failing vehicles (`failure == 1`, `n = 397`):
- **Univariate correlations:** `48` of `170` sensors have Bonferroni-significant Spearman correlation (`p < 0.05 / 170`), and `97` have raw `p < 0.05`.
- **Top sensors by $|\rho|$ (Spearman with `repair_cost`):**
  - `s084`: $\rho = -0.4582$ ($p = 7.51 \times 10^{-22}$)
  - `s056`: $\rho = -0.4489$ ($p = 5.58 \times 10^{-21}$)
  - `s083`: $\rho = -0.4480$ ($p = 7.53 \times 10^{-21}$, Pearson on `log1p`: $r = -0.4385$)
  - `s082`: $\rho = -0.4424$, `s081`: $\rho = -0.4375$, `s080`: $\rho = -0.4249$, `s154`: $\rho = -0.4109$, `s058`: $\rho = -0.4048$, `s038`: $\rho = -0.4035$ (Pearson on `log1p`: $r = -0.4879$).
- **5-fold CV `HistGradientBoostingRegressor` (sensors only, `failure == 1`):**
  - Trained on `log1p(repair_cost)`: **$R^2 = 0.6618$**, **OOF Spearman $= 0.7885$**, **MAE (`expm1`) $= 315.15$** (vs. constant-median baseline MAE $= 418.43$).
  - Trained on raw `repair_cost`: $R^2 = 0.2117$, MAE $= 430.22$.
  - **Modeling implication:** Modeling `log1p(repair_cost)` (or quantile regression on `log1p`) provides strong predictive signal for setting vehicle-specific budgets `budget`.

---

## 5. Train vs. Test Shift (Adversarial Validation)

- **5-fold OOF Adversarial ROC-AUC (all `170` sensors):** **`0.99999`** (near-perfect separation between `train` and `test`).
- **Root cause (`13` shifted sensors with univariate `max_single_auc > 0.53`):**
  1. `s047`: `1.03%` missing in train vs. **`100.00%` missing in test** (`miss_auc = 0.9949`).
  2. `s054`: mean `6,771.39` in train vs. **identically `0.0` (when non-missing) in test** (`val_auc = 0.9910`).
  3. Histogram/group sensors `s055`, `s056`, `s057`, `s058`, `s059`, `s060`, `s061`, `s062`, `s063` plus `s120` and `s122` show large distribution shifts (`val_auc` between `0.543` and `0.900`).
- **Residual shift without those `13` sensors:** Using the remaining `157` sensors, 5-fold OOF adversarial ROC-AUC drops to **`0.51455`** (nearly indistinguishable from random).
- **Critical warning:** `s056` and `s058` are among the top predictors of `repair_cost` on `train`, yet both belong to the shifted `s054–s063` sensor block. Models must be checked for sensitivity to dropping or normalizing shifted features before relying on them for test predictions.

---

## 6. Baseline Costs (`src/metrics.py`)

Evaluated on `train.csv` (`56,000` vehicles) using `total_cost(flag, budget, c)` where `c = repair_cost.fillna(0.0)`:

| Policy | Budget `b` | Total Cost | Mean Cost / Vehicle |
| --- | ---: | ---: | ---: |
| **Flag nobody** (`flag = 0`, `b = 0`) | 0.00 | **195,476.00** | 3.4906 |
| **Flag everybody** (`b = q0.909` of all `c`) | 0.00 | **599,095.20** | 10.6981 |
| **Flag everybody** (`b = q0.909` of positive `c > 0`) | 1,184.70 | **1,895,800.78** | 33.8536 |
| **Oracle lower bound** (`flag = failure`, `b = c`) | `c` | **3,970.00** | 0.0709 |

- Because `0.20 / (0.20 + 0.02) = 0.90909...` and `99.29%` of vehicles have `c = 0`, the global `0.909` quantile of `c` across all vehicles is `0.0`. Flagging everybody even at that optimal constant budget (`b = 0`) costs `599,095.20` (over `3x` worse than flagging nobody at `195,476.00`), while setting `b = 1,184.70` (the `0.909` quantile among failures) incurs `0.02 * b` over-budget penalties on `55,603` healthy vehicles for `1,895,800.78`.
- Selective flagging (`flag = 1` only when expected failure savings outweigh the fixed `10` inspection fee + budget mismatch penalty) combined with accurate `repair_cost` estimation has large headroom between `195,476.00` (flag nobody) and `3,970.00` (oracle).
