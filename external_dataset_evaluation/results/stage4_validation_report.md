# Stage 4 — Cross-Dataset Root Cause Validation Report

> **Strict Read-Only Validation:** Zero retraining, zero fine-tuning, zero threshold tuning (`tau = 0.50` fixed), and zero modifications to checkpoints, pipelines, historical FF++ LOPO results, or dataset files.

---

## 1. Investigation 1 — FFT Comparability (Video-Level, `N_ffpp=20` vs `N_celeb=518`)
- **Pipeline Parity Verified:** Both `video_level_robustness_evaluation/run_video_level_robustness.py` and `external_dataset_evaluation/extract_external_features.py` apply identical `224×224` `LANCZOS` RGB crops, `float64 / 255.0` grayscale conversion, `compute_2d_fft`, `compute_radial_power_spectrum(..., num_bins=158)`, `rps.log_power`, and `0:158` feature ordering.
- **Video-Level FFT Attenuation (2,000-replicate bootstrap 95% CIs):**
  - `bin 92`: `video_d = -2.533` (`[-3.449, -1.918]`) | `Celeb-real = -2.429`, `YouTube-real = -2.047`, `Celeb-synthesis = -2.699`
  - `bin 85`: `video_d = -2.494` (`[-3.362, -1.881]`) | `Celeb-real = -2.377`, `YouTube-real = -1.948`, `Celeb-synthesis = -2.685`
  - `bin 99`: `video_d = -2.493` (`[-3.474, -1.870]`) | `Celeb-real = -2.417`, `YouTube-real = -2.021`, `Celeb-synthesis = -2.643`
  - `bin 78`: `video_d = -2.475` (`[-3.244, -1.883]`) | `Celeb-real = -2.348`, `YouTube-real = -1.912`, `Celeb-synthesis = -2.677`
  - `bin 109`: `video_d = -2.466` (`[-3.472, -1.827]`) | `Celeb-real = -2.441`, `YouTube-real = -2.054`, `Celeb-synthesis = -2.578`
- **Conclusion (Confirmed):** Mid/high-frequency attenuation on Celeb-DF v2 is statistically robust at the video level and consistent across both real subgroups (`Celeb-real`, `YouTube-real`) and `Celeb-synthesis`.

---

## 2. Investigation 2 — ViT Embedding Shift (Video-Level)
- **Pipeline Parity Verified:** Identical frozen `ViTFeatureExtractor` (`vit_b_16`, `IMAGENET1K_V1`, `preprocess_image`, `extract_from_tensor()` `[CLS]` `768`-d).
- **Video-Level Centroid Cosine Similarity:** **`0.8062`** (2,000-replicate bootstrap 95% CI: **`[0.7125, 0.8413]`**).
- **Top 5 Shifted ViT Dimensions (Video-Level Cohen's `d`):**
  `vit_dim 139` (`-2.048`), `vit_dim 577` (`-2.012`), `vit_dim 351` (`-1.878`), `vit_dim 671` (`+1.798`), `vit_dim 516` (`-1.756`).

---

## 3. Investigation 3 — `vit_scale_residual` Failure (**Stage 3 Hypothesis Corrected**)
- **Training Leakage Assessment:** `FeatureTransformPipeline.fit()` (`vit_debiasing_fusion_experiment/run_vit_debiasing_fusion.py#L138-L178`) fits `ols_coef`, `sc_fft`, and `sc_vit` strictly on training-fold data (zero val/test leakage).
- **Exact Root Cause Found (Unit Mismatch Bug):** `FeatureTransformPipeline.fit()` expects `geom_raw[:, 0]` to be **`log_bbox_area`** (`~10.3–11.7`), yielding bounded OLS weights (`|intercept| <= 1.4807`, `|log_area_coef| <= 0.1423`, `|aspect_coef| <= 0.4986`). However, `extract_external_features.py` passed **raw `bbox_area`** (`~24,175 px²`), multiplying `ols_coef[1]` by `24,175` instead of `~10.1` and saturating `BalancedLayerNormFusionMLP` at `P = 0.087743` (`0.00% >= 0.50`).
- **Read-Only In-Memory Verification:** Passing `np.log(bbox_area)` (without modifying any checkpoint or code) yields `mean P(FAKE) = 0.8261` (`std = 0.1687`, `93.14% >= 0.50`), showing `vit_scale_residual` exhibits the same positive-bias shift as `legacy`/`improved_ln_fusion` rather than an intrinsic all-real collapse.

---

## 4. Investigation 4 — Face Geometry & Resolution Normalization
- **FF++ `c23` (`N=640`):** Frame res `1239.0±310.7 × 708.0±156.1` (`img_area = 924,960 px²`), face area `60,498 ± 24,744 px²`, **normalized face/image area fraction = `0.0738 ± 0.0306`** (median `0.0688`).
- **Celeb-DF v2 (`N=16,576`):** Frame res `810.6±142.6 × 484.1±17.3` (`img_area = 392,211 px²`, **2.36× smaller**), face area `24,175 ± 12,299 px²`, **normalized face/image area fraction = `0.0633 ± 0.0326`** (median `0.0551`).
- **Conclusion (Nuance Confirmed):** The `2.50×` raw face-area difference is primarily a video-resolution difference (`1239×708` vs `811×484`); normalized face-to-frame area fraction (`0.0738` vs `0.0633`) and aspect ratio (`0.727` vs `0.728`) are closely matched.

---

## 5. Investigation 5 — Stratified Video-Level Bootstrap 95% CIs (`N=518`, `B=2000`, `celeb_df_bootstrap_ci95.csv`)

| Model | BalAcc 95% CI | ROC-AUC 95% CI | FPR 95% CI | FNR 95% CI |
|---|---|---|---|---|
| `legacy` | `[0.508, 0.549]` | `[0.657, 0.754]` | `[0.882, 0.961]` | `[0.006, 0.035]` |
| `mild_70_30` | `[0.556, 0.641]` | `[0.585, 0.686]` | `[0.449, 0.596]` | `[0.235, 0.326]` |
| `fft_dom_vit25` | `[0.536, 0.625]` | `[0.552, 0.663]` | `[0.489, 0.635]` | `[0.229, 0.324]` |
| `improved_ln_fusion` | `[0.503, 0.547]` | `[0.591, 0.688]` | `[0.871, 0.955]` | `[0.018, 0.056]` |
| `full_60_40` | `[0.565, 0.644]` | `[0.591, 0.690]` | `[0.562, 0.697]` | `[0.124, 0.203]` |
| `vit_scale_residual` *(raw area)* | `[0.500, 0.500]` | `[0.617, 0.715]` | `[0.000, 0.000]` | `[1.000, 1.000]` |

---

## 6. Proposed Controlled Ablation Experiments (Not Executed)
1. **Frequency Attenuation Isolation:** Apply Celeb-DF-matched low-pass/spectral attenuation to FF++ `c23` `original` videos and measure `ΔFPR` across `legacy`, `improved_ln_fusion`, `mild_70_30`, and `full_60_40`.
2. **ViT Domain Shift Isolation:** Evaluate `vit_only` vs `fft_only` linear probes on Celeb-DF `926`-d features with frozen FF++ scalers to separate semantic shift (`cos = 0.8062`) from spectral shift (`d = -2.53`).
3. **Face Crop Scale Isolation:** Re-scale FF++ `1239×708` frames to Celeb-DF's `811×484` before YuNet cropping to isolate resolution-induced crop-blur effects.
4. **Manipulation-Method Isolation:** Evaluate on FF++ `Face2Face`, `FaceSwap`, and `NeuralTextures` (`c23`) to separate synthesis-method generalization from dataset/codec shift.
5. **Codec/Compression Isolation:** Re-encode FF++ `c23` videos with YouTube-like H.264 CRF (`28–35`) and measure `legacy`/`improved_ln_fusion` FPR drift.
