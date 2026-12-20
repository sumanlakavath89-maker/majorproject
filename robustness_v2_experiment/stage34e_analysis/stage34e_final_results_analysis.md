# Stage 34E — Final Robustness Results Analysis & Research Report

**Scope:** Strictly read-only synthesis of verified Stage 34D checkpoints, reconstructed 27-group OOF predictions, and Stage 34D.1 forensic audit outputs.  
**Safeguards:** Zero retraining, zero threshold tuning (`fixed = 0.50`), zero modifications to checkpoints/scalers/datasets/historical results, and no GitHub commits/pushes. **Stage 33C** and **Celeb-DF v2** are reported strictly as **previously inspected evaluation sets** and were **not** used for model selection or tuning.

---

## 1. Preserved Stage 34E Research Artifacts (`DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/`)

- [generate_stage34e_analysis.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/generate_stage34e_analysis.py)
- [stage34e_reconstructed_27group_oof_predictions.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/stage34e_reconstructed_27group_oof_predictions.csv) (`3,456` rows, exact reconstructed logits, raw probs, and `E5` calibrated probs)
- [stage34e_foldwise_oof_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/stage34e_foldwise_oof_metrics.csv) (`5` folds × `8` models)
- [stage34e_pooled_oof_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/stage34e_pooled_oof_metrics.csv)
- [stage34e_oof_progression.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/stage34e_analysis/stage34e_oof_progression.png)

---

## 2. Methodology

- **Training / Validation Pool:** `27` mutually disjoint FF++ `Deepfakes` `c23` identity groups (`54` actors, `108` videos, `3,456` clean frames) partitioned into `5` identity-disjoint folds (`15–17` Train groups, `5–6` Val groups, `5–6` Test groups).
- **Controlled Ablations (One Change at a Time, `SEED = 42`, `BalancedLayerNormFusionMLP`):**
  - `E0_27grp`: Clean training only (`50/50` FFT/ViT).
  - `E1_blur`: `70%` clean + `30%` Gaussian blur (`sigma ∈ {0.8, 1.5, 2.5}`).
  - `E2_small_scale`: `70%` clean + `30%` downscale-upsample (`min_dim ∈ {24, 32, 48 px}` → `224×224`).
  - `E3_combined`: `70%` clean + `30%` combined blur, small-scale, and JPEG (`Q ∈ {30, 50, 75}`).
  - `E4_25_75` & `E4_vit_only`: Modality-weight sweep (`25/75` FFT/ViT and `ViT-only`) using identical `E3` training-fold features and splits.
  - `E5`: Validation-only scalar temperature scaling $T_k > 0$ fit on `va_logits` (`threshold = 0.50` preserved).
- **Uncertainty Clustering Unit:** All 95% CIs use `2,000`-replicate cluster bootstrap resampling by **`identity_group`** (`G = 27` on OOF; `G = 32` / `G = 28` on Stage 33C).

---

## 3. 27-Group 5-Fold OOF Results (`N = 3,456`, `G = 27` Identity Clusters, Fixed `0.50`)

| Model | Pooled Bal Acc `[95% CI]` | Pooled ROC-AUC `[95% CI]` | Pooled FPR / FNR | Pooled Brier / ECE | Fold-Wise Bal Acc (Mean±SD) | Fold-Wise ROC-AUC (Mean±SD) | Fold-Wise Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0_27grp` | 0.6586 `[0.618, 0.698]` | 0.7155 `[0.681, 0.759]` | 0.299 / 0.384 | 0.2283 / 0.1198 | 0.6607±0.0560 | 0.7406±0.0669 | 0.2265 / 0.1493 |
| `E1_blur` | 0.6861 `[0.642, 0.729]` | 0.7485 `[0.709, 0.796]` | 0.221 / 0.407 | 0.2195 / 0.1179 | 0.6910±0.0635 | 0.7892±0.0488 | 0.2172 / 0.1584 |
| `E2_small_scale` | 0.6814 `[0.646, 0.720]` | 0.7195 `[0.681, 0.767]` | 0.271 / 0.366 | 0.2221 / 0.0747 | 0.6830±0.0419 | 0.7552±0.0374 | 0.2224 / 0.1374 |
| `E3_combined` | 0.7109 `[0.672, 0.751]` | 0.7596 `[0.723, 0.804]` | **0.206** / 0.372 | 0.2086 / 0.0998 | 0.7145±0.0453 | 0.7897±0.0359 | 0.2074 / 0.1413 |
| `E5_E3_combined_temp_cal` | 0.7109 `[0.672, 0.751]` | 0.7695 `[0.734, 0.810]` | **0.206** / 0.372 | **0.1988 / 0.0729** | 0.7145±0.0453 | 0.7897±0.0359 | **0.1974 / 0.1077** |
| **`E4_25_75`** | **0.7289** `[0.694, 0.764]` | **0.7752** `[0.738, 0.816]` | 0.223 / **0.319** | 0.2001 / 0.0908 | **0.7323±0.0460** | **0.8065±0.0415** | 0.1986 / 0.1413 |
| `E4_vit_only` | 0.6782 `[0.636, 0.722]` | 0.7348 `[0.698, 0.777]` | 0.205 / 0.438 | 0.2201 / 0.1002 | 0.6794±0.0469 | 0.7608±0.0510 | 0.2192 / 0.1395 |
| `E5_E4_vit_only_temp_cal` | 0.6782 `[0.636, 0.722]` | 0.7350 `[0.692, 0.789]` | 0.205 / 0.438 | 0.2170 / 0.0814 | 0.6794±0.0469 | 0.7608±0.0510 | 0.2170 / 0.1174 |

- **Note on `E5` Calibration:** Within every fold $k$, `ROC-AUC` is strictly invariant to temperature scaling (`max_within_fold_auc_diff = 0.00e+00`); the pooled `0.7596 → 0.7695` shift reflects cross-fold logit-scale alignment across $T_1..T_5$, accompanied by clear Brier (`0.2086 → 0.1988`) and ECE (`0.0998 → 0.0729`) improvements.

---

## 4. Previously Inspected Evaluation Sets (Comparison Only — Not Used for Model Selection)

*(Reference baseline `mild_70_30` was trained on `5` pairs; `E0–E5` were trained on `27` pairs. Stage 33C and Celeb-DF v2 metrics are reproduced from verified Stage 33D/34D CSVs.)*

| Model | `Stage 33C` `syn_base` (`G=32`) Bal Acc / AUC / FPR | `Stage 33C` `syn_deg` (`G=28`) Bal Acc / AUC / FPR | `deg_blur` Bal Acc (`FPR`) | `deg_small_face` Bal Acc (`FPR`) | `nat_clean` Face FPR (`Scene FPR`) | `Celeb-DF v2` (`518` vids) Bal Acc / AUC / FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mild_70_30` *(5-pair ref)* | 0.635 / 0.732 / 0.195 | 0.663 / 0.722 / 0.306 | 0.518 (0.929) | 0.696 (0.286) | 0.444 (1.000) | — *(Stage 6 ref)* |
| `E0_27grp` | 0.648 / 0.727 / 0.385 | 0.625 / 0.701 / 0.571 | 0.500 (1.000) | 0.500 (1.000) | 0.981 (1.000) | 0.527 / **0.629** / 0.876 |
| `E1_blur` | **0.713** / 0.795 / **0.201** | 0.702 / **0.813** / **0.321** | 0.607 (0.500) | **0.762 (0.190)** | 0.176 (0.833) | 0.553 / 0.566 / **0.449** |
| `E2_small_scale` | 0.685 / 0.751 / 0.299 | 0.663 / 0.748 / 0.425 | 0.536 (0.786) | 0.726 (0.405) | 0.194 (0.833) | 0.569 / 0.568 / 0.680 |
| `E3_combined` | 0.705 / 0.778 / 0.247 | 0.673 / 0.766 / 0.381 | 0.619 (0.548) | 0.732 (0.286) | 0.157 (0.833) | 0.536 / 0.553 / 0.545 |
| `E5_E3_combined_temp_cal` | 0.693 / 0.776 / 0.253 | 0.671 / 0.761 / 0.373 | **0.655** (0.548) | 0.720 (0.310) | 0.167 (0.833) | 0.550 / 0.556 / 0.551 |
| `E4_25_75` | 0.699 / **0.796** / 0.218 | 0.697 / 0.777 / 0.349 | 0.619 (0.476) | **0.762** (0.262) | 0.167 (0.833) | 0.567 / 0.579 / 0.466 |
| `E4_vit_only` | 0.685 / 0.792 / 0.264 | **0.715** / 0.783 / 0.349 | 0.649 (**0.452**) | 0.750 (0.286) | **0.065 (0.500)** | **0.583** / 0.612 / 0.455 |

- **`E6` Quality-Gate Abstention (`min_dim < 32` or `Laplacian < 50.0`, abstentions never counted as correct):**
  - `synthetic_degraded` (`420` faces): `134` abstained (`coverage = 68.1%`); `E4_vit_only` `selective_bal_acc = 0.7232` (`selective_fpr = 0.3430`), `E3_combined` `0.6750` (`0.3605`).
  - `natural_clean` (`108` faces): `24` abstained (`coverage = 77.8%`); `E4_vit_only` `selective_fpr = 0.0833`, `E3_combined` `0.1905`.

---

## 5. Statistical Limitations & Model-Selection Conclusions

1. **Recommended Model Selection (Based Strictly on 27-Group OOF CV):**
   - **`E4_25_75`** is the strongest overall discriminative model on 27-group OOF (`Bal Acc = 0.7289 [0.694, 0.764]`, `ROC-AUC = 0.7752 [0.738, 0.816]`, fold-wise `ROC-AUC = 0.8065±0.0415`), outperforming `E0_27grp` (`+0.0703` Bal Acc, `+0.0597` AUC).
   - **`E5_E3_combined_temp_cal`** achieves the best OOF calibration (`Brier = 0.1988`, `ECE = 0.0729`). Applying `E5` validation-only temperature scaling to `E4_25_75` is recommended as the next candidate for deployment research, while keeping `legacy` as the unchanged application default until multi-method (`Face2Face`, `FaceSwap`, `NeuralTextures`) and `c40` training are completed.
2. **Statistical Limitations:**
   - All `27` training/validation groups are FF++ `Deepfakes` `c23` only; cross-dataset Celeb-DF v2 balanced accuracy remains modest (`0.527–0.583`), demonstrating that single-method `Deepfakes` training does not generalize strongly to unseen synthesis methods.
   - `G = 27` identity clusters provides substantially tighter CIs than `G = 5`, but remains just below `G >= 30–50` clusters for asymptotic normality.
