# Stage 33D.1 — Group Classification & False-Positive Forensic Audit

**Scope:** Strictly read-only forensic investigation of Stage 33D results (`stage33d_results/`).  
**Safeguards:** Zero code, checkpoint, scaler, threshold, or Stage 33C/33D file modifications. All new outputs reside exclusively in `DeepfakeDetection/group_image_evaluation/stage33d1_audit/`.

---

## 1. Audit Artifacts (`DeepfakeDetection/group_image_evaluation/stage33d1_audit/`)

- [run_stage33d1_audit.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/run_stage33d1_audit.py)
- [stage33d1_score_distributions.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/stage33d1_score_distributions.csv)
- [stage33d1_fp_concentration.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/stage33d1_fp_concentration.csv)
- [stage33d1_hypothetical_aggregations.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/stage33d1_hypothetical_aggregations.csv)
- [stage33d1_paired_cluster_comparisons.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/stage33d1_paired_cluster_comparisons.csv)
- [stage33d1_score_distributions.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d1_audit/stage33d1_score_distributions.png)

---

## 2. False-Positive Concentration (`synthetic_base` Real `N=174` & `natural_clean` `N=108`)

| Model | `syn_base` FPs (`G` w/ FP / 32) | `syn_base` Real `bbox_area` `r` (`p`) | `nat_clean` FPs (`108` faces) | `nat_clean` Per-Image FPR Range |
| :--- | :---: | :---: | :---: | :---: |
| `legacy` | 109 (`26/32`) | `-0.4021` (`3.79e-08`) | 108 / 108 | `1.000 – 1.000` |
| `improved_ln_fusion` | 111 (`26/32`) | `-0.4660` (`9.15e-11`) | 107 / 108 | `0.964 – 1.000` |
| `mild_70_30` | 34 (`12/32`) | `+0.0329` (`0.667`) | 48 / 108 | `0.143 – 0.944` |
| `full_60_40` | 54 (`19/32`) | `-0.1443` (`0.058`) | 60 / 108 | `0.286 – 0.818` |
| `fft_dom_vit25` | **21 (`10/32`)** | `+0.0851` (`0.264`) | **39 / 108** | `0.071 – 0.889` |
| `vit_scale_residual` | 166 (`32/32`) | `-0.2510` (`8.37e-04`) | 108 / 108 | `1.000 – 1.000` |

- **Finding:** `legacy`, `improved_ln_fusion`, and `vit_scale_residual` exhibit systematic scale-driven false positives on smaller composited faces (`p < 1e-3`). `mild_70_30` and `fft_dom_vit25` are scale-invariant on `synthetic_base`, with FPs concentrated in `10–12 / 32` identity groups.

---

## 3. Gaussian Blur Failure Analysis (`deg:blur`, `42` Real / `28` Fake)

| Model | Blur Real Mean (Median) | Blur Real `FPR` (`>=0.50`) | Blur Fake Mean (Median) | Blur Fake `TPR` |
| :--- | :---: | ---: | :---: | ---: |
| `legacy` | 0.9353 (0.9631) | 1.0000 | 0.9210 (0.9732) | 1.0000 |
| `improved_ln_fusion` | 0.8019 (0.8252) | 1.0000 | 0.8199 (0.8491) | 0.9643 |
| `mild_70_30` | 0.7571 (0.7767) | 0.9286 | 0.8488 (0.9187) | 0.9643 |
| `full_60_40` | **0.5134 (0.5164)** | **0.5714** | 0.6053 (0.6360) | 0.8571 |
| `fft_dom_vit25` | 0.8497 (0.8703) | 0.9762 | 0.8562 (0.8877) | 0.9643 |
| `vit_scale_residual` | 0.8991 (0.9085) | 1.0000 | 0.8989 (0.9132) | 1.0000 |

- **Finding:** Gaussian blur strips high-frequency spectral energy, pushing every model except `full_60_40` (trained with `40%` degraded data) into `92.9%–100%` false-positive saturation.

---

## 4. Hypothetical Group Aggregation Comparison (Diagnostic Only — Not Deployed)

Under `GroupPhotoDeepfakeDetector`'s current `any_1` rule (`>= 1` face `>= 0.50`), scene false-positive rate scales as $1 - (1 - \text{FPR}_{\text{face}})^K$:

| Model | Rule | `syn_base` Scene Acc | `syn_base` All-Real FPR | `syn_base` Mixed Acc | `nat_clean` All-Real FPR |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `mild_70_30` | `any_1` (current) | 0.660 | 0.813 | **0.882** | 1.000 |
| `mild_70_30` | `min_2` | 0.640 | 0.500 | 0.588 | 1.000 |
| `mild_70_30` | `prop_30` | 0.660 | 0.313 | 0.529 | 0.833 |
| `mild_70_30` | `majority_gt50` | 0.440 | **0.063** | 0.000 | **0.333** |
| `fft_dom_vit25` | `any_1` (current) | 0.640 | 0.750 | **0.824** | 1.000 |
| `fft_dom_vit25` | `majority_gt50` | 0.420 | **0.000** | 0.000 | **0.500** |
| `full_60_40` | `prop_30` | **0.700** | 0.438 | 0.706 | 0.833 |

- **Critical Tradeoff:** Stricter group rules (`majority_gt50`, `prop_30`) cut all-real FPR but **destroy mixed-scene sensitivity** (`88.2% → 0.0%` for `mild_70_30`) when `< 50%` of faces in a group photo are manipulated.

---

## 5. Identity-Clustered Paired Comparisons (`synthetic_base`, `G = 32` Clusters, 2,000 Replicates)

| Comparison | `ΔROC-AUC` Mean `[95% CI]` | `ΔBal Acc` Mean `[95% CI]` |
| :--- | :---: | :---: |
| `mild_70_30 - legacy` | **`+0.1385 [+0.0470, +0.2411]`** | `+0.0764 [-0.0250, +0.1787]` |
| `fft_dom_vit25 - legacy` | **`+0.1213 [+0.0205, +0.2212]`** | `+0.0759 [-0.0268, +0.1851]` |
| `mild_70_30 - improved_ln_fusion` | **`+0.0893 [+0.0229, +0.1556]`** | **`+0.0760 [+0.0015, +0.1489]`** |
| `mild_70_30 - fft_dom_vit25` | `+0.0178 [-0.0242, +0.0611]` | `-0.0010 [-0.0507, +0.0535]` |

---

## 6. Preprocessing Consistency & Evidence-Supported Corrective Experiments

- **Preprocessing Consistency:** Stage 33D matches `run_video_level_robustness.py` (`224×224` `LANCZOS`, `float64/255.0` FFT `158` bins, `ViTFeatureExtractor` `768` `[CLS]`, `log_bbox_area`). Only the YuNet crop minimum (`20 px` in `GroupPhotoDeepfakeDetector` vs. `40 px` in `ffpp_manifest.py`) differs by design for group scenes.
- **Recommended Future Experiments:**
  1. **Multi-method, blur-augmented training (`G >= 40` pairs)** combining `mild_70_30`/`full_60_40` regularization to eliminate blur-induced false positives while preserving `ROC-AUC`.
  2. **Per-face blur/resolution quality gating** (flagging Laplacian variance `< 50` or `< 32 px` faces as `LOW_QUALITY / INDETERMINATE` rather than feeding attenuated FFT spectra into a `DEEPFAKE` decision).
  3. **Multi-group calibration (temperature scaling)** so per-face `FPR` drops below `~5%` before applying any-face-positive scene aggregation.
