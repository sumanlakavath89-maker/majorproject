# Stage 3 — Celeb-DF v2 Cross-Dataset Failure Forensic Report

> **Strict Read-Only Forensic Audit:** Zero retraining, zero fine-tuning, zero threshold optimization (`tau = 0.50` fixed), and zero modifications to checkpoints, historical FF++ LOPO results, or dataset files.

---

## 1. Probability Distribution Analysis (`mean` Aggregation, `N = 518`)
*(Plot: `external_dataset_evaluation/figures/celeb_df_probability_distributions.png`)*

| Model | Class | N | Mean | Median | SD | Q10 / Q25 | Q75 / Q90 | `>= 0.50` |
|---|---|---:|---:|---:|---:|---|---|---:|
| `legacy` | `REAL` | 178 | `0.810` | `0.875` | `0.200` | `0.590 / 0.762` | `0.936 / 0.969` | `92.70%` |
| `legacy` | `FAKE` | 340 | `0.908` | `0.943` | `0.113` | `0.804 / 0.891` | `0.975 / 0.986` | `97.94%` |
| `mild_70_30` | `REAL` | 178 | `0.514` | `0.523` | `0.251` | `0.160 / 0.290` | `0.745 / 0.846` | `52.25%` |
| `mild_70_30` | `FAKE` | 340 | `0.634` | `0.692` | `0.219` | `0.328 / 0.483` | `0.805 / 0.886` | `72.06%` |
| `fft_dom_vit25` | `REAL` | 178 | `0.527` | `0.538` | `0.223` | `0.212 / 0.343` | `0.727 / 0.824` | `56.18%` |
| `fft_dom_vit25` | `FAKE` | 340 | `0.611` | `0.640` | `0.191` | `0.326 / 0.475` | `0.771 / 0.846` | `72.35%` |
| `improved_ln_fusion` | `REAL` | 178 | `0.753` | `0.810` | `0.152` | `0.581 / 0.728` | `0.845 / 0.862` | `91.57%` |
| `improved_ln_fusion` | `FAKE` | 340 | `0.803` | `0.839` | `0.109` | `0.710 / 0.795` | `0.858 / 0.869` | `96.47%` |
| `full_60_40` | `REAL` | 178 | `0.554` | `0.557` | `0.148` | `0.353 / 0.461` | `0.672 / 0.742` | `62.92%` |
| `full_60_40` | `FAKE` | 340 | `0.624` | `0.637` | `0.127` | `0.468 / 0.554` | `0.722 / 0.766` | `83.82%` |
| `vit_scale_residual` | `REAL` | 178 | `0.087742` | `0.087742` | `9.26e-7` | `0.087742 / 0.087742` | `0.087743 / 0.087743` | `0.00%` |
| `vit_scale_residual` | `FAKE` | 340 | `0.087743` | `0.087743` | `7.07e-7` | `0.087742 / 0.087742` | `0.087743 / 0.087744` | `0.00%` |

- **Clustering Behavior:** `legacy` and `improved_ln_fusion` cluster strongly near `0.75–0.98` for **both** real and fake videos; `vit_scale_residual` collapses to a `~1e-6` band around `0.08774`; `mild_70_30`, `full_60_40`, and `fft_dom_vit25` span `[0.16, 0.89]` with partial separation.

---

## 2. Source Subgroup Analysis (`celeb_df_subgroup_metrics.csv`)

| Model | `Celeb-real` (`n=108`) Acc / FPR / Mean P | `YouTube-real` (`n=70`) Acc / FPR / Mean P | `Celeb-synthesis` (`n=340`) Acc / FNR / Mean P |
|---|---|---|---|
| `legacy` | `2.78%` / `97.22%` / `0.855` | `14.29%` / `85.71%` / `0.739` | `97.94%` / `2.06%` / `0.908` |
| `mild_70_30` | `48.15%` / `51.85%` / `0.512` | `47.14%` / `52.86%` / `0.516` | `72.06%` / `27.94%` / `0.634` |
| `fft_dom_vit25` | `47.22%` / `52.78%` / `0.510` | `38.57%` / `61.43%` / `0.554` | `72.35%` / `27.65%` / `0.611` |
| `improved_ln_fusion` | `6.48%` / `93.52%` / `0.760` | `11.43%` / `88.57%` / `0.741` | `96.47%` / `3.53%` / `0.803` |
| `full_60_40` | `40.74%` / `59.26%` / `0.555` | `31.43%` / `68.57%` / `0.553` | `83.82%` / `16.18%` / `0.624` |
| `vit_scale_residual` | `100.00%` / `0.00%` / `0.08774` | `100.00%` / `0.00%` / `0.08774` | `0.00%` / `100.00%` / `0.08774` |

---

## 3. FFT, ViT & Face Geometry Shift (FF++ `N=640` vs. Celeb-DF `N=16,576`)
*(Plots: `celeb_df_fft_vit_shift.png`, `celeb_df_geometry_comparison.png`)*

1. **FFT Radial Power Spectrum (`0..157`):**
   - Celeb-DF exhibits **strongly attenuated mid/high-frequency power** relative to FF++ `c23` (`original`): top 10 shifted bins are `78–116` with Cohen's `d = -2.318` to `-2.439` (e.g., `bin 92`: `3.353 -> 1.641`; `bin 109`: `2.597 -> 1.080`).
2. **ViT-B/16 `[CLS]` Embeddings (`768` dims):**
   - L2 norm stays nearly constant (`19.329 ± 1.288` FF++ vs. `19.499 ± 1.008` Celeb-DF), but `298 / 768` dimensions shift by `|d| > 0.5` (`62 / 768` by `|d| > 1.0`, `max |d| = 1.750`; centroid cosine similarity = `0.8062`).
3. **Face Bounding-Box Geometry:**
   - **FF++ (`N = 640`):** `w = 205.3 ± 42.0`, `h = 282.9 ± 59.2`, `area = 60,498 ± 24,744 px²` (min `29,106`), `aspect = 0.727 ± 0.035`.
   - **Celeb-DF (`N = 16,576`):** `w = 128.9 ± 31.3`, `h = 177.4 ± 43.2`, `area = 24,175 ± 12,299 px²` (**2.5× smaller mean area**, min `520`), `aspect = 0.728 ± 0.039`.
   - **Measured `vit_scale_residual` Pipeline Output:** `fold_1/pipeline.pkl` (`ols_coef` + `sc_geom` + `sc_vit`) produces extreme transformed values (`std = 97,856.48` on FF++, `40,600.07` on Celeb-DF, `max |x| = 599,678.75`). Combined with smaller Celeb-DF face areas (`24,175` vs `60,498 px²`), the MLP outputs saturate at `P ≈ 0.08774` (`std < 1e-6`), collapsing all predictions to `REAL`.

---

## 4. Aggregation & Calibration (`celeb_df_reliability_diagrams.png`)
- **Aggregation Stability:** `mean`, `median`, and `10% trimmed_mean` agree on `97.88%–100.00%` of videos across all 6 models; threshold choice (`tau = 0.50`)—not outlier frames—drives the errors.
- **Calibration:** `full_60_40` achieves the lowest Brier (`0.2165`) and ECE (`0.0650`), followed by `mild_70_30` (`0.2319` Brier, `0.1214` ECE). `legacy` (`0.2282` ECE) and `vit_scale_residual` (`0.5686` ECE) are severely miscalibrated on Celeb-DF.

---

## 5. Evidence-Supported Root Causes vs. Unresolved Hypotheses

### Measured Root Causes
1. **Clean-Only Training Bias (`legacy`, `improved_ln_fusion`):** Trained only on clean FF++ `c23` frames, both models map Celeb-DF's attenuated high-frequency FFT energy (`d = -2.3` to `-2.4`) and shifted ViT directions (`cos = 0.8062`) into high `P(FAKE)` (`0.75–0.91`), causing `91.6%–92.7%` FPR while `legacy` still retains `0.7066` ROC-AUC ranking signal.
2. **Scale-Residual Extrapolation Collapse (`vit_scale_residual`):** Unclipped OLS scale residualization trained on FF++ (`60,498 px²`) produces extreme feature magnitudes (`max |x| ~ 6e5`) and collapses to `P = 0.08774` (`FNR = 100%`) on smaller Celeb-DF faces (`24,175 px²`).
3. **Why `full_60_40` Leads in Balanced Accuracy (`60.45%`) & `mild_70_30` Follows (`59.91%`):** Training with `30%–40%` degraded/blurred samples prevents the classifier from treating attenuated high-frequency energy as an automatic `FAKE` indicator, keeping `REAL` probabilities centered near `0.51–0.55` rather than `0.75–0.81`.
4. **Why `fft_dom_vit25` Drops (`0.6077` ROC-AUC vs. `0.7536` on FF++):** Upweighting FFT (`alpha_vit = 0.25`) makes the model more vulnerable to Celeb-DF's `d = -2.4` spectral attenuation and different synthesis artifacts (`Celeb-synthesis` vs. FF++ `Deepfakes`).

### Unresolved Hypotheses
- How much of the remaining `0.64–0.71` ROC-AUC gap is caused by **manipulation-method shift** (`Celeb-synthesis` improved blending vs. FF++ `Deepfakes`) versus **celebrity identity/lighting/YouTube codec shift** cannot be isolated without training/testing on multi-method FF++ (`FaceSwap`, `NeuralTextures`, `Face2Face`) or Celeb-DF-matched codecs.

---

## 6. Recommendations for Future Experiments
1. **Expand Training Diversity:** Train on all 4 FF++ manipulation methods (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) with `G >= 30+` pairs and degradation augmentation (`mild_70_30` / `full_60_40` style).
2. **Retire Unclipped OLS Scale Residualization:** Replace `vit_scale_residual` with bounded/normalized crop-scale handling.
3. **Cross-Dataset Calibration:** Evaluate temperature scaling / Platt scaling on a multi-method validation set before deploying any fixed threshold.
