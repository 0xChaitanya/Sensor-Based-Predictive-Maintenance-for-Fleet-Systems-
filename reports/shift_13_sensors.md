# Shift Analysis of the 13 Shifted Sensors (`train` vs. `test`)

Source notebook: [notebooks/02_shift_analysis.ipynb](../notebooks/02_shift_analysis.ipynb)  
No predictive models were trained in this analysis.

---

## 1. Missing Share, Zero Share, Mean, and Std

| Sensor | Train Miss | Test Miss | Train Zero Share | Test Zero Share | Train Mean | Test Mean | Train Std | Test Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s047` | 1.03% | **100.00%** | 0.20% | — | 187,958 | — | 574,905 | — |
| `s054` | 1.12% | 1.16% | 1.81% | **100.00%** | 6,771 | **0** | 13,464 | **0** |
| `s055` | 1.12% | 1.16% | 2.09% | 1.94% | 943 | 7,939 | 2,709 | 15,514 |
| `s056` | 1.12% | 1.16% | 2.17% | 2.71% | 273,747 | 1,217 | 1,434,962 | 5,213 |
| `s057` | 1.12% | 1.16% | 2.37% | 2.32% | 422,885 | 417,361 | 1,277,403 | 2,005,135 |
| `s058` | 1.12% | 1.16% | 4.47% | 9.12% | 508,580 | 570,554 | 2,364,354 | 1,919,953 |
| `s059` | 1.12% | 1.16% | 1.96% | 4.43% | 2,697,855 | 782,202 | 6,656,851 | 3,674,961 |
| `s060` | 1.12% | 1.16% | 1.87% | 2.04% | 675,986 | 3,442,896 | 1,377,494 | 8,787,810 |
| `s061` | 1.12% | 1.16% | 8.81% | 2.01% | 18,554 | 772,361 | 106,188 | 1,735,568 |
| `s062` | 1.12% | 1.16% | 23.64% | 9.10% | 314 | 19,763 | 18,636 | 41,496 |
| `s063` | 1.12% | 1.16% | **97.89%** | **27.46%** | 1,782 | 330 | 296,278 | 17,143 |
| `s120` | 1.04% | 1.19% | 0.20% | 0.00% | 18,368,340 | 40,413,890 | 43,792,190 | 59,044,770 |
| `s122` | 0.96% | 1.08% | 0.24% | 0.20% | 87,993 | 323,303 | 314,726 | 1,123,968 |

---

## 2. Quantile Comparison (`1, 5, 25, 50, 75, 95, 99`%)

### Train Quantiles

| Sensor | p01 | p05 | p25 | p50 | p75 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s047` | 700 | 1,402 | 5,170 | 71,710 | 144,400 | 624,876 | 2,944,314 |
| `s054` | 0 | 203 | 1,577 | 4,050 | 7,180 | 21,211 | 59,548 |
| `s055` | 0 | 7.7 | 41 | 456.3 | 871.6 | 3,204.3 | 11,868 |
| `s056` | 0 | 20 | 290 | 25,640 | 118,000 | 905,478 | 5,241,215 |
| `s057` | 0 | 10 | 4,010 | 154,270 | 370,110 | 1,542,760 | 5,620,249 |
| `s058` | 0 | 100 | 3,500 | 115,200 | 260,300 | 1,504,300 | 9,946,600 |
| `s059` | 0 | 1,100 | 25,000 | 1,550,700 | 2,593,500 | 9,351,700 | 35,658,128 |
| `s060` | 0 | 830 | 17,470 | 306,650 | 868,170 | 2,349,106 | 5,747,585 |
| `s061` | 0 | 0 | 1,570 | 7,780 | 22,990 | 62,670 | 137,310 |
| `s062` | 0 | 0 | 3 | 59 | 190 | 554 | 1,128 |
| `s063` | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| `s120` | 47,000 | 79,000 | 464,000 | 10,183,000 | 16,487,000 | 64,110,400 | 252,189,000 |
| `s122` | 150 | 330 | 1,640 | 28,900 | 61,610 | 286,664 | 1,427,512 |

### Test Quantiles

| Sensor | p01 | p05 | p25 | p50 | p75 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s047` | — | — | — | — | — | — | — |
| `s054` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `s055` | 0 | 207.6 | 1,594.5 | 4,260.4 | 7,692.9 | 27,956.8 | 77,631.6 |
| `s056` | 0 | 10 | 40 | 480 | 950 | 4,582 | 15,712.8 |
| `s057` | 0 | 20 | 310 | 29,950 | 134,450 | 1,672,350 | 8,460,233 |
| `s058` | 0 | 0 | 4,100 | 164,400 | 411,400 | 2,303,000 | 8,334,552 |
| `s059` | 0 | 100 | 3,600 | 123,200 | 292,200 | 2,892,900 | 16,056,320 |
| `s060` | 0 | 1,110 | 24,940 | 1,630,430 | 2,757,660 | 13,778,784 | 48,597,700 |
| `s061` | 0 | 780 | 16,790 | 321,760 | 921,270 | 2,762,984 | 7,496,169 |
| `s062` | 0 | 0 | 1,492 | 8,059 | 24,232 | 69,561.4 | 171,789 |
| `s063` | 0 | 0 | 0 | 60 | 190 | 570 | 1,210 |
| `s120` | 16,073,000 | 16,103,000 | 16,493,500 | 26,677,000 | 34,059,500 | 131,638,100 | 341,262,620 |
| `s122` | 370 | 810 | 4,210 | 77,445 | 172,990 | 1,402,147 | 5,292,197 |

---

## 3. Quantile-Matching & Shape Diagnosis per Sensor

| Sensor | Raw KS | Offset KS | Scale KS | `log1p` Affine KS | `log1p` Q-Q $R^2$ | Verdict (Same-Column) | Explanation |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `s047` | — | — | — | — | — | **Unusable** | 100.00% missing (`NaN`) in test vs. 1.03% in train. |
| `s054` | 0.9819 | — | — | — | — | **Unusable** | 100.00% constant `0.0` (when non-missing) in test. |
| `s055` | 0.7186 | 0.4629 | 0.2716 | 0.1848 | 0.8676 | **Unusable same-column** | Fails quantile-matching; actually matches `train[s054]` (`KS = 0.0258`). |
| `s056` | 0.5604 | 0.4984 | 0.2467 | 0.0948 | 0.9816 | **Unusable same-column** | Mean drops >200x; actually matches `train[s055]` (`KS = 0.0410`). |
| `s057` | 0.2774 | 0.4618 | 0.1360 | 0.0701 | 0.9480 | **Unusable same-column** | Bimodal/shape mismatch; actually matches `train[s056]` (`KS = 0.0302`). |
| `s058` | 0.1242 | 0.3919 | 0.0670 | 0.0465 | 0.9288 | **Unusable same-column** | Although `log1p` affine KS (`0.0465`) is close due to similar adjacent-bin scale, zero share doubles (`9.12%` vs `4.47%`) and test `s058` actually matches `train[s057]` (`p25 = 4,100` vs `4,010`; `p50 = 164,400` vs `154,270`). |
| `s059` | 0.4592 | 0.4834 | 0.1056 | 0.1569 | 0.9398 | **Unusable same-column** | Fails quantile-matching; actually matches `train[s058]` (`KS = 0.0318`). |
| `s060` | 0.4141 | 0.4598 | 0.1542 | 0.0781 | 0.9810 | **Unusable same-column** | Fails quantile-matching; actually matches `train[s059]` (`KS = 0.0263`). |
| `s061` | 0.6071 | 0.4970 | 0.1288 | 0.1220 | 0.8500 | **Unusable same-column** | Zero share drops `8.81% -> 2.01%`; actually matches `train[s060]` (`KS = 0.0205`). |
| `s062` | 0.8041 | 0.4989 | 0.1455 | 0.1518 | 0.7239 | **Unusable same-column** | Zero share drops `23.64% -> 9.10%`; actually matches `train[s061]` (`KS = 0.0152`). |
| `s063` | 0.7044 | 0.4855 | 0.7044 | 0.5918 | 0.0488 | **Unusable same-column** | Zero share drops `97.89% -> 27.46%`; actually matches `train[s062]` (`KS = 0.0394`). |
| `s120` | 0.7401 | **0.0319** | 0.4239 | 0.3195 | 0.6764 | **Clean offset** | Pure additive shift `test ≈ train + 16,024,000` (with minor upper-tail spread) reduces KS from `0.7401` to `0.0319`. |
| `s122` | 0.3118 | 0.4179 | **0.0227** | **0.0375** | **0.9975** | **Clean rescale** | Pure multiplicative scale `test ≈ 2.680 × train` reduces KS from `0.3118` to `0.0227` (`log1p` Q-Q $R^2 = 0.9975$). |

---

## 4. Key Structural Finding: `+1` Column-Index Shift in `s054`–`s063`

Checking adjacent columns reveals that the `s054`–`s063` histogram block is shifted right by one column in `test.csv`:

| Train Column | Test Column | Train Median | Test Median | Aligned KS | Quantile $R^2$ (`p05`–`p95`) | Slope |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `s054` | `s055` | 4,050.0 | 4,260.4 | 0.0258 | 0.9915 | 1.232 |
| `s055` | `s056` | 456.3 | 480.0 | 0.0410 | 0.9863 | 1.306 |
| `s056` | `s057` | 25,640.0 | 29,950.0 | 0.0302 | 0.9821 | 1.666 |
| `s057` | `s058` | 154,270.0 | 164,400.0 | 0.0675 | 0.9869 | 1.345 |
| `s058` | `s059` | 115,200.0 | 123,200.0 | 0.0318 | 0.9634 | 1.655 |
| `s059` | `s060` | 1,550,700.0 | 1,630,430.0 | 0.0263 | 0.9785 | 1.312 |
| `s060` | `s061` | 306,650.0 | 321,760.0 | 0.0205 | 0.9979 | 1.120 |
| `s061` | `s062` | 7,780.0 | 8,059.0 | 0.0152 | 0.9994 | 1.082 |
| `s062` | `s063` | 59.0 | 60.0 | 0.0394 | 0.9996 | 1.026 |

---

## 5. Recommendations for Modeling

1. **Drop `s047` and `s054` (unusable):** `s047` is 100% missing in test and `test[s054]` is identically zero (`train[s063]` was `97.89%` zero).
2. **Do not use `s055`–`s063` as-is (same-column):** Using raw column names feeds misaligned bins (`s056` drops 200x, `s062` jumps 60x) into models.
3. **Optional candidate feature engineering (test strictly on CV / adversarial check, never tune on LB):**
   - `s120` can be recovered by subtracting the test offset (`test['s120'] - 16,024,000`, or aligning min/median, or `log1p(x - min)`).
   - `s122` can be recovered by rescaling (`test['s122'] / 2.680` or quantile/median normalization).
   - `s054`–`s062` information may be recoverable by shifting test columns left (`test['s055..s063']` $\rightarrow$ `s054..s062`), noting a remaining ~`1.03x–1.67x` scale growth on `s054..s062` (consistent with slightly longer/heavier usage in test) and checking whether the shifted-back block correlates cleanly with other sensors (`s056`, `s058` had strong `repair_cost` signal in EDA).
4. **Baseline safe feature set:** Keep the 157 unshifted sensors in [data/features_stable.txt](../data/features_stable.txt) (`src/features.py`) as the default leak/shift-free baseline.
