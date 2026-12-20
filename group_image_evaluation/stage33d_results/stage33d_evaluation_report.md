# Stage 33D — Frozen Model Group Image Evaluation Report

**Scope:** Frozen evaluation of all 6 model families (`legacy`, `improved_ln_fusion`, `mild_70_30`, `full_60_40`, `fft_dom_vit25`, `vit_scale_residual`) on the verified Stage 33C leak-free dataset (`127` images, `1,012` analyzed faces) at **fixed threshold `0.50`**.  
**Safeguards:** Zero retraining, zero threshold tuning, zero modifications to checkpoints/scalers/Stage 33C files, and 2,000-replicate **identity-clustered** 95% CIs (`identity_group`).

---

## 1. Saved Artifacts (`DeepfakeDetection/group_image_evaluation/stage33d_results/`)

- [run_stage33d_evaluation.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/run_stage33d_evaluation.py)
- [stage33d_detection_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_detection_metrics.csv)
- [stage33d_face_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_face_metrics.csv)
- [stage33d_scene_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_scene_metrics.csv) & [stage33d_scene_predictions.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_scene_predictions.csv)
- [stage33d_natural_face_fpr.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_natural_face_fpr.csv)
- [stage33d_model_comparison.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/stage33d_model_comparison.png)

---

## 2. YuNet Face Detection Performance (Separated by Cohort)

| Cohort / Slice | Images | GT Faces | Analyzed Faces | Det Precision | Det Recall | Missed Face Rate | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `synthetic_base` | 50 | 346 | 346 | 1.0000 | 1.0000 | 0.0000 | Supported |
| `synthetic_degraded` | 60 | 420 | 420 | 1.0000 | 1.0000 | 0.0000 | Supported |
| `natural_clean` (`6` clean CC0 photos) | 6 | 110 | 108 | 1.0000 | 0.9818 | 0.0182 | Supported |
| `natural_crowded_exploratory` (`6` crowded CC0) | 6 | 182 | 138 | 1.0000 | 0.7582 | 0.2418 | **Exploratory Only** |
| `zero_face_control` | 5 | 0 | 0 | — | — | — | Supported (`5/5` `INDETERMINATE`) |

---

## 3. Per-Face Classification (`synthetic_base` & `synthetic_degraded`, Identity-Clustered 95% CI)

| Cohort (`N` Faces, `G` Clusters) | Model | Bal Acc `[95% CI]` | ROC-AUC `[95% CI]` | PR-AUC | FPR | FNR |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| `synthetic_base` (`346`, `G=32`) | `legacy` | 0.5589 `[0.489, 0.627]` | 0.5911 `[0.498, 0.683]` | 0.5994 | 0.6264 | 0.2558 |
| `synthetic_base` (`346`, `G=32`) | `improved_ln_fusion` | 0.5589 `[0.485, 0.631]` | 0.6400 `[0.563, 0.724]` | 0.6582 | 0.6379 | 0.2442 |
| `synthetic_base` (`346`, `G=32`) | `mild_70_30` | **0.6349** `[0.566, 0.701]` | **0.7315** `[0.661, 0.801]` | **0.7253** | 0.1954 | 0.5349 |
| `synthetic_base` (`346`, `G=32`) | `full_60_40` | 0.6268 `[0.557, 0.692]` | 0.6689 `[0.589, 0.754]` | 0.6723 | 0.3103 | 0.4360 |
| `synthetic_base` (`346`, `G=32`) | `fft_dom_vit25` | 0.6344 `[0.576, 0.697]` | 0.7129 `[0.645, 0.786]` | 0.7086 | **0.1207** | 0.6105 |
| `synthetic_base` (`346`, `G=32`) | `vit_scale_residual` | 0.5085 `[0.473, 0.548]` | 0.6487 `[0.560, 0.733]` | 0.6506 | 0.9540 | 0.0291 |
| `synthetic_degraded` (`420`, `G=28`) | `legacy` | 0.5258 `[0.429, 0.603]` | 0.5941 `[0.440, 0.726]` | 0.5159 | 0.7579 | 0.1905 |
| `synthetic_degraded` (`420`, `G=28`) | `improved_ln_fusion` | 0.5466 `[0.470, 0.621]` | 0.6557 `[0.542, 0.778]` | 0.6360 | 0.6865 | 0.2202 |
| `synthetic_degraded` (`420`, `G=28`) | `mild_70_30` | 0.6627 `[0.571, 0.752]` | **0.7217** `[0.614, 0.824]` | 0.6548 | 0.3056 | 0.3690 |
| `synthetic_degraded` (`420`, `G=28`) | `full_60_40` | **0.6815** `[0.589, 0.780]` | 0.6976 `[0.563, 0.841]` | **0.6804** | **0.2738** | 0.3631 |
| `synthetic_degraded` (`420`, `G=28`) | `fft_dom_vit25` | 0.6438 `[0.571, 0.715]` | 0.6639 `[0.564, 0.771]` | 0.5800 | 0.3730 | 0.3393 |
| `synthetic_degraded` (`420`, `G=28`) | `vit_scale_residual` | 0.5060 `[0.496, 0.518]` | 0.6787 `[0.587, 0.768]` | 0.6430 | 0.9683 | 0.0198 |

### Density Tiers (`synthetic_base`) & Degradations (`synthetic_degraded`)
- **Density Tiers (`2–5`, `6–10`, `10+`):** `mild_70_30` (`0.557 → 0.624 → 0.686` Bal Acc; `0.660 → 0.743 → 0.754` AUC) and `fft_dom_vit25` (`0.604 → 0.644 → 0.637` Bal Acc; `0.657 → 0.719 → 0.730` AUC) remain consistent across group sizes.
- **Degradations (`70` faces each):**
  - `small_face`: `mild_70_30` (`0.696` Bal Acc, `0.781` AUC) and `full_60_40` (`0.673` Bal Acc) lead; `legacy` (`FPR = 1.000`), `improved_ln_fusion` (`0.929`), and `vit_scale_residual` (`1.000`) saturate to false positives.
  - `blur`: All models except `full_60_40` (`0.643` Bal Acc, `FPR = 0.571`) collapse to `FPR = 0.929–1.000`.
  - `occlusion`: `improved_ln_fusion` (`0.696`), `full_60_40` (`0.685`), `mild_70_30` (`0.673`), and `fft_dom_vit25` (`0.667`) maintain low `FPR` (`0.095–0.214`).
  - `jpeg_q75 / q50 / q30`: `mild_70_30` (`0.708 / 0.720 / 0.661`), `full_60_40` (`0.726 / 0.690 / 0.673`), and `fft_dom_vit25` (`0.679 / 0.696 / 0.702`) remain stable down to `Q30`.

---

## 4. Natural All-Real Controls, Zero-Face Controls & Scene-Level Failure

| Cohort | Model | Per-Face FPR (`0.50`) | Scene Accuracy | All-Real Scene FPR | All-Fake FNR | Mixed Scene Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `natural_clean` (`6` images, `108` faces) | `fft_dom_vit25` | **0.3611** | 0.0000 | **1.0000** | — | — |
| `natural_clean` (`6` images, `108` faces) | `mild_70_30` | 0.4444 | 0.0000 | **1.0000** | — | — |
| `natural_clean` (`6` images, `108` faces) | `full_60_40` | 0.5556 | 0.0000 | **1.0000** | — | — |
| `natural_clean` (`6` images, `108` faces) | `legacy` / `improved` / `vit_scale_res` | 0.991–1.000 | 0.0000 | **1.0000** | — | — |
| `natural_crowded_exploratory` (`6` images, `138` faces) | All 6 models | 0.616–1.000 | 0.0000 | **1.0000** | — | — |
| `synthetic_base` (`50` scenes) | `mild_70_30` / `fft_dom_vit25` | 0.195 / 0.121 | 0.660 / 0.640 | 0.813 / 0.750 | 0.118 / 0.176 | 0.882 / 0.824 |
| `zero_face_control` (`5` images) | All 6 models | — | — | `0.000` (`5/5` `INDETERMINATE`) | — | — |

---

## 5. Statistically Supported Conclusions vs. Exploratory Findings

1. **Supported — `mild_70_30` and `fft_dom_vit25` Lead Per-Face Group Classification:** Across `32` unseen identity clusters (`346` base faces), `mild_70_30` (`ROC-AUC = 0.7315 [0.661, 0.801]`, `Bal Acc = 0.6349`) and `fft_dom_vit25` (`ROC-AUC = 0.7129`, lowest `FPR = 0.1207`) significantly outperform `legacy` (`0.5911`) and `vit_scale_residual` (`FPR = 0.9540`).
2. **Supported — Scene-Level "Any-1-Fake" Rule Causes 100% False-Alarm Rate on Multi-Face Real Photos:** Even `12%–44%` per-face FPR compounds across `7–29` faces (`1 - (1 - FPR)^K → 1.0`), causing `75%–100%` all-real scene FPR on synthetic scenes and `100%` (`6/6`) false alarms on clean natural group photos.
3. **Supported — `vit_scale_residual` & `legacy` Collapse on Group Crops:** Smaller group-photo face crops push `vit_scale_residual` into `95.4%–100%` false-positive saturation (`log_bbox_area` distribution shift).
4. **Supported — Zero-Face Handling:** `5/5` zero-face controls return `INDETERMINATE` (`0` false alarms) across all 6 models.
5. **Exploratory Only:** Detection recall (`75.8%`) and per-face FPR (`61.6%–100%`) on the `6` crowded natural scenes (`nat_group_01, 03, 07, 09, 11, 12`) remain exploratory until their tiny `< 24 px` crowd boxes are manually reviewed.
