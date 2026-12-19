# Stage 6 — Six-Model Cross-Dataset Comparison (FF++ C23 vs. Celeb-DF v2)

> **Scientific Safeguards:** Read-only synthesis of frozen evaluations (`tau = 0.50` fixed, zero retraining, zero threshold optimization). `vit_scale_residual` uses the **corrected `log_bbox_area` predictions**; original raw-area `vit_scale_residual` results (`34.36%` Acc, `50.00%` BalAcc, `100.00%` FNR) are **invalid for inference** due to the `bbox_area` unit mismatch fixed in Stage 5.

---

## 1. Cross-Dataset Performance Comparison (`mean` Aggregation, `tau = 0.50`)

| Model | FF++ Clean Img Acc / AUC | FF++ Deg Img Acc / AUC | FF++ Orig Vid BalAcc / AUC | Celeb-DF Acc / BalAcc | Celeb-DF ROC / PR AUC | Celeb-DF FPR / FNR | Celeb-DF Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy` | `62.97%` / `0.6738` | `56.09%` / `0.6162` | `N/A` | `66.80%` / `52.62%` | **`0.7066`** / **`0.8053`** | `92.70%` / `2.06%` | `0.2529` / `0.2282` |
| `mild_70_30` | `64.38%` / `0.6805` | **`63.18%`** / `0.6645` | **`75.00%`** / `0.710` | `63.71%` / `59.91%` | `0.6370` / `0.7525` | **`52.25%`** / `27.94%` | `0.2319` / `0.1214` |
| `fft_dom_vit25` | **`67.97%`** / **`0.7536`** | `61.46%` / **`0.7080`** | `70.00%` / **`0.790`** | `62.55%` / `58.09%` | `0.6077` / `0.7274` | `56.18%` / `27.65%` | `0.2359` / `0.1317` |
| `improved_ln_fusion` | `65.78%` / `0.6945` | `55.21%` / `0.6147` | `60.00%` / `0.700` | `66.22%` / `52.45%` | `0.6381` / `0.7576` | `91.57%` / `3.53%` | `0.2360` / `0.1441` |
| `full_60_40` | `62.66%` / `0.6946` | `60.06%` / `0.6561` | `65.00%` / `0.720` | **`67.76%`** / **`60.45%`** | `0.6415` / `0.7468` | `62.92%` / `16.18%` | **`0.2165`** / **`0.0650`** |
| `vit_scale_residual` *(corr.)* | `66.25%` / `0.7277` | `61.11%` / `0.6770` | `70.00%` / `0.740` | `65.25%` / `52.12%` | `0.6563` / `0.7817` | `89.89%` / `5.88%` | `0.2490` / `0.1947` |

*(Note: `legacy` was not part of `video_condition_metrics.csv`, so FF++ video metrics are marked `N/A`. Full `mean`, `median`, and `trimmed_mean` rows are in `stage6_model_metrics_comparison.csv`.)*

---

## 2. Stratified Video Bootstrap 95% CIs on Celeb-DF v2 (`N = 518`, `B = 2,000`)

| Model | BalAcc 95% CI | ROC-AUC 95% CI | FPR 95% CI | FNR 95% CI |
|---|---|---|---|---|
| `legacy` | `[0.508, 0.549]` | `[0.657, 0.754]` | `[0.882, 0.961]` | `[0.006, 0.035]` |
| `mild_70_30` | `[0.556, 0.641]` | `[0.585, 0.686]` | `[0.449, 0.596]` | `[0.235, 0.326]` |
| `fft_dom_vit25` | `[0.536, 0.625]` | `[0.552, 0.663]` | `[0.489, 0.635]` | `[0.229, 0.324]` |
| `improved_ln_fusion` | `[0.503, 0.547]` | `[0.591, 0.688]` | `[0.871, 0.955]` | `[0.018, 0.056]` |
| `full_60_40` | `[0.565, 0.644]` | `[0.591, 0.690]` | `[0.562, 0.697]` | `[0.124, 0.203]` |
| `vit_scale_residual` *(corr.)* | `[0.497, 0.548]` | `[0.609, 0.705]` | `[0.848, 0.938]` | `[0.035, 0.085]` |

---

## 3. Subgroup Error Analysis (`stage6_subgroup_error_analysis.csv`)

- **Clean-only models (`legacy`, `improved_ln_fusion`, corrected `vit_scale_residual`):**
  - `Celeb-real` (`n=108`) FPR: `97.22%` (`legacy`), `93.52%` (`improved_ln_fusion`), `88.89%` (`vit_scale_residual`).
  - `YouTube-real` (`n=70`) FPR: `85.71%` (`legacy`), `88.57%` (`improved_ln_fusion`), `91.43%` (`vit_scale_residual`).
  - `Celeb-synthesis` (`n=340`) FNR: `2.06%` (`legacy`), `3.53%` (`improved_ln_fusion`), `5.88%` (`vit_scale_residual`).
- **Degradation-augmented models (`mild_70_30`, `full_60_40`, `fft_dom_vit25`):**
  - `Celeb-real` FPR drops to `51.85%` (`mild_70_30`), `52.78%` (`fft_dom_vit25`), `59.26%` (`full_60_40`).
  - `YouTube-real` FPR is `52.86%` (`mild_70_30`), `61.43%` (`fft_dom_vit25`), `68.57%` (`full_60_40`).
  - `Celeb-synthesis` FNR is `27.94%` (`mild_70_30`), `27.65%` (`fft_dom_vit25`), `16.18%` (`full_60_40`).

---

## 4. Aggregation & `vit_scale_residual` Correction Comparison
- **Aggregation (`mean` vs `median` vs `trimmed_mean`):** Across all 6 models, `mean`, `median`, and `trimmed_mean` agree on `97.88%–100.00%` of videos; `mild_70_30` reaches `60.32%` BalAcc (`51.12%` FPR) under `median` vs `59.91%` (`52.25%` FPR) under `mean`.
- **Original vs Corrected `vit_scale_residual`:**
  - *Original (invalid raw `bbox_area`):* `34.36%` Acc, `50.00%` BalAcc, `0.00%` FPR, `100.00%` FNR, `0.5686` ECE (collapsed to `P = 0.08774`).
  - *Corrected (`log_bbox_area`):* `65.25%` Acc, `52.12%` BalAcc, `89.89%` FPR, `5.88%` FNR, `0.6563` ROC-AUC, `0.1947` ECE — matching the other clean-only models.

---

## 5. Figures
- `external_dataset_evaluation/figures/stage6_probability_distribution_comparison.png`
- `external_dataset_evaluation/figures/stage6_roc_pr_comparison.png`
- `external_dataset_evaluation/figures/stage6_calibration_comparison.png`
