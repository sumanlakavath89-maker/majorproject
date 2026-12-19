# Stage 24 — Controlled Scale-Confounding & Identity-Confounding Diagnostics

**Scope:** Controlled, strictly read-only diagnostics on Stage 22 features and OOF predictions (`N = 896` frames, `V = 28` videos, `G = 7` identity groups).  
**Important Distinction:** Diagnostic OLS residualization (`Section 2`) is a **feature-space simulation only** — no models were trained, no thresholds were tuned, and no stored features or historical artifacts were modified.

---

## 1. Inspected Artifacts & Generated Plot

- [seven_group_oof_predictions.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/lopo_7group_results/seven_group_oof_predictions.csv)
- [feature_matrix.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/features/feature_matrix.npz) & [ffpp_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_features.npz)
- **Diagnostic Plot:** [stage24_scale_identity_diagnostics.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/stage24_scale_identity_diagnostics.png)

---

## 2. FFT Feature Relationships with `bbox_area` & `log_bbox_area` (`N = 896`)

| FFT Representation | Mean `|r|` vs `log_bbox_area` | Max `|r|` | Low Bins (`0–39`) Mean `r` | Mid Bins (`40–99`) Mean `r` | High Bins (`100–157`) Mean `r` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw `FFT (158D)` | 0.2849 | 0.5532 | `-0.4085` | `-0.1203` | `+0.0927` |
| Per-sample Z `FFT_z (158D)` | 0.2688 | 0.6402 | `-0.0886` | `-0.1073` | `+0.0659` |

Per-sample z-scoring reduces low-frequency mean correlation (`-0.4085 → -0.0886`) but leaves substantial bin-level scale correlation (`max |r| = 0.6402`).

---

## 3. Diagnostic Simulation: FFT Scale Residualization (`grp_828` vs. Other Groups)

*(Diagnostic feature-space simulation only — not a model performance result.)*  
Fitting OLS `FFT_z ~ 1 + log_bbox_area` on the 6 non-`grp_828` groups and subtracting the predicted trend on held-out real `grp_828` frames:
- **Real `grp_828` vs. Real others (`FFT_z`):**
  - Mean per-bin `|Cohen's d|`: `1.2331 → 1.1620` (`-5.8%`)
  - Centroid L2 distance: `1.3828 → 1.3492` (`-2.4%`)
- **Implication:** Simple linear `log_bbox_area` residualization of `FFT_z` only marginally reduces `grp_828`'s spectral separation from other groups, because `grp_828` differs in both face scale and actor/recording-specific spectral characteristics.

---

## 4. FFT-Only vs. ViT-Only vs. Fusion Errors Across All 7 Groups (`thr = 0.50`)

| Group | Mean Area (`px²`) | `reg_fft` Err (FPR / FNR) | `reg_vit` Err (FPR / FNR) | `reg_balanced_fusion` Err (FPR / FNR) | `improved_ln_fusion` Err (FPR / FNR) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `grp_183` | 86,755 | 0.352 (0.19 / 0.52) | 0.203 (0.00 / 0.41) | **0.180** (0.08 / 0.28) | 0.227 (0.05 / 0.41) |
| `grp_339` | 43,707 | 0.469 (0.44 / 0.50) | 0.352 (0.70 / 0.00) | **0.305** (0.36 / 0.25) | 0.312 (0.36 / 0.27) |
| `grp_469` | 35,029 | 0.500 (0.50 / 0.50) | 0.500 (0.00 / 1.00) | 0.508 (0.48 / 0.53) | 0.508 (0.50 / 0.52) |
| `grp_585` | 51,544 | 0.383 (0.53 / 0.23) | 0.406 (0.00 / 0.81) | 0.367 (0.31 / 0.42) | **0.203** (0.19 / 0.22) |
| `grp_672` | 38,610 | 0.523 (0.91 / 0.14) | **0.336** (0.41 / 0.27) | 0.352 (0.58 / 0.12) | 0.391 (0.50 / 0.28) |
| `grp_828` | 15,121 | 0.531 (0.98 / 0.08) | **0.359** (0.66 / 0.06) | 0.469 (0.94 / 0.00) | 0.500 (1.00 / 0.00) |
| `grp_866` | 90,551 | 0.445 (0.42 / 0.47) | 0.391 (0.52 / 0.27) | **0.188** (0.14 / 0.23) | 0.250 (0.12 / 0.38) |

---

## 5. Identity Confounding vs. Real/Fake Label Signal ($\eta^2$ Variance Explained)

| Model / Feature | $\eta^2(\text{Real/Fake Label})$ | $\eta^2(\text{Identity Group})$ | $\eta^2(\text{Actor ID})$ |
| :--- | ---: | ---: | ---: |
| `reg_fft` OOF Prob | 0.0134 | 0.1331 | **0.8419** |
| `reg_vit` OOF Prob | **0.1532** | 0.4390 | 0.6160 |
| `reg_balanced_fusion` OOF Prob | 0.0627 | 0.2905 | **0.7153** |
| `improved_ln_fusion` OOF Prob | 0.0869 | 0.3449 | 0.5914 |
| Raw `FFT_z` (158D mean) | 0.0054 | — | 0.6385 |
| Raw `ViT` (768D mean) | 0.0032 | — | 0.7940 |

**Key Finding:** Actor identity explains **59%–84%** of OOF probability variance across all models, compared to only **1.3%–15.3%** for the true manipulation label. `reg_vit` captures **11.4× more label variance** than `reg_fft` (`0.1532` vs. `0.0134`).

---

## 6. Manipulation Direction Asymmetry & Within-Group Scale Partial Correlation

### A. Manipulation Directions Separately (Fake Videos Only, `N = 448`, `thr = 0.50`)

| Direction | `reg_fft` Acc (Mean Prob) | `reg_vit` Acc (Mean Prob) | `reg_balanced_fusion` Acc (Mean Prob) | `improved_ln_fusion` Acc (Mean Prob) |
| :--- | :---: | :---: | :---: | :---: |
| `dir_1` (`n=224`) | 0.7277 (0.561) | 0.5625 (0.559) | 0.7946 (0.596) | 0.7232 (0.655) |
| `dir_2` (`n=224`) | 0.5759 (0.538) | 0.6339 (0.597) | 0.6786 (0.525) | 0.6875 (0.622) |

`reg_fft` (`15.2%` gap) and `reg_balanced_fusion` (`11.6%` gap) exhibit strong directional asymmetry, whereas `improved_ln_fusion` (`3.6%` gap) is more balanced across swap directions.

### B. Within-Group Partial Correlation (`log_bbox_area` Demeaned by `identity_group`)

| Model | Within-Group `r(log_area, prob)` | Within-Group `r(log_area, err)` |
| :--- | ---: | ---: |
| `reg_fft` | `+0.0121` (`p=0.717`) | `+0.0228` (`p=0.495`) |
| `reg_vit` | `+0.2140` (`p=9.65e-11`) | `+0.0528` (`p=0.114`) |
| `reg_balanced_fusion` | `+0.2034` (`p=8.10e-10`) | `-0.0104` (`p=0.755`) |
| `improved_ln_fusion` | `+0.1251` (`p=1.74e-4`) | `-0.0935` (`p=5.07e-3`) |

**Key Finding:** Once `identity_group` is controlled for, `log_bbox_area` explains `< 1%` of within-group error variance (`r² < 0.009`), showing that face scale is largely confounded *between* identity groups rather than driving frame-by-frame errors within a video.

---

## 7. ViT Robustness vs. FFT & Evidence-Ranked Recommendations

- **ViT vs. FFT Scale Robustness:** At the raw feature level, `ViT` (`mean|r| = 0.2710`, `max|r| = 0.8198`) and `FFT_z` (`mean|r| = 0.2688`, `max|r| = 0.6402`) both correlate with `log_bbox_area` because scale is confounded with actor/scene identity across only 7 pairs. However, at the **classifier output level**, `reg_vit` is substantially more robust: it retains `Macro ROC-AUC = 0.8407`, captures `11.4×` more label variance than `reg_fft`, and avoids `improved_ln_fusion`'s `100%` FPR collapse on `grp_828`.
- **Limitations:** With only `G = 7` identity groups (`28` videos), actor identity, video resolution, and face scale are collinear (`7` clusters cannot fully disentangle them).
- **Evidence-Ranked Recommendations (Future Experiments):**
  1. **Rank 1 — Expand Identity & Scale Diversity (`G >= 30–50` pairs):** Adding more FF++ pairs across varied face scales and all 4 manipulation methods (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) is essential to break actor-scale collinearity (`eta2(actor_id) = 0.59–0.84`).
  2. **Rank 2 — Multi-Pair / Pooled Calibration Instead of Single-Group `tau_val`:** Avoid calibrating thresholds on a single `128`-frame group; evaluate group-normalized or multi-group temperature scaling.
  3. **Rank 3 — Down-Weight or De-Confound Raw FFT in Fusion:** Because `reg_fft` has `eta2(label) = 0.0134` vs. `eta2(actor_id) = 0.8419` and linear `log_bbox_area` residualization only shifts `grp_828` centroid L2 by `2.4%`, future fusion designs should not rely on FFT at equal weight with ViT.
