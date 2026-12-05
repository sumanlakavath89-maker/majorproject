# Independent 5-Fold Leave-One-Pair-Out (LOPO) Evaluation Report

**Project:** Deepfake Image and Video Detection Using Fourier Transform and Vision Transformer
**Execution Timestamp (UTC):** `2026-12-03T07:17:33.654001+00:00`
**Environment:** Python `3.14.6`, PyTorch `2.14.1+cpu`, torchvision `0.29.1+cpu`, scikit-learn `1.9.1`, NumPy `2.5.3`, SciPy `1.18.1`, OpenCV `5.0.0`

---

## 1. Methodology & Latin-Balanced 5-Fold Split Design

To eliminate single-pair evaluation bias (`Pair 866_878`, 32 frames) without downloading unverified external data or touching original checkpoints/outputs, this experiment implements a **strict, zero-leakage 5-Fold Leave-One-Pair-Out (LOPO)** design across all 5 genuine FaceForensics++ (`c23`) bidirectional video pairs available on disk.

| Fold | Train Pairs (3 Pairs, 384 Frames) | Validation Pair (1 Pair, 128 Frames) | Held-Out Test Pair (1 Pair, 128 Frames) | Class Balance (Train / Val / Test) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | 183_253, 469_481, 585_599 | `672_720` | **`866_878`** | 192:192 / 64:64 / 64:64 |
| 2 | 183_253, 469_481, 866_878 | `585_599` | **`672_720`** | 192:192 / 64:64 / 64:64 |
| 3 | 183_253, 672_720, 866_878 | `469_481` | **`585_599`** | 192:192 / 64:64 / 64:64 |
| 4 | 585_599, 672_720, 866_878 | `183_253` | **`469_481`** | 192:192 / 64:64 / 64:64 |
| 5 | 469_481, 585_599, 672_720 | `866_878` | **`183_253`** | 192:192 / 64:64 / 64:64 |

- **Latin Balance:** Every pair appears exactly **3x in Train**, **1x in Validation** (checkpoint selection + Youden's $J$ threshold calibration), and **1x in Held-Out Test**.
- **Zero Leakage:** Pair IDs, source video IDs, atomic subject IDs (`183..878`), and image stems have empty intersections across splits in every fold (`leakage_audit.json`). Independent `StandardScaler`s are fit strictly on training samples per fold (max mean/var deviation verified `< 1e-4`).
- **Model Parity:** FFT-only (`158 -> 128 -> 64 -> 1`), ViT-only (`768 -> 256 -> 64 -> 1`), and Fusion (`926 -> 256 -> 64 -> 1`) trained from scratch (`seed=42`, `AdamW lr=1e-3 wd=1e-4`, `ReduceLROnPlateau`, `batch_size=16`, `max_epochs=50`, early stop `patience=10`, checkpoint selected by minimum `val_loss`).

---

## 2. Dataset & Extraction Audit

- **Requested:** `32` evenly spaced frames/video (`5%–95%` duration) across `20` videos (`640` target frames).
- **Extracted:** `640 / 640` (`0` failed frames; adjacent-offset replacement disabled).

---

## 3. Model Comparison: Pooled Out-of-Fold (N=640) vs. Macro Per-Pair (G=5)

> [!IMPORTANT]
> **Pooled OOF (`pooled_oof_N640`)** concatenates all 640 out-of-fold predictions across the 5 held-out test pairs into one global pool (`threshold = 0.50` or fold-specific `tau*_val`), whereas **Macro Per-Pair (`macro_per_pair_G5`)** averages each of the 5 held-out pairs equally (`Mean +/- SD`). Because all 5 pairs have equal size (128 frames each), accuracy/recall/specificity/FPR/FNR means agree cleanly with pooled values, while Precision, F1, ROC-AUC, and PR-AUC can differ between global pooling (across varying pair calibration scales) and per-pair evaluation.

| Aggregation | Model | Threshold | Acc | Prec | Rec | Spec | F1 | Bal Acc | ROC-AUC | PR-AUC | FPR | FNR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pooled_oof_N640 | fft_only | default_0.5 | 0.5531 | 0.5578 | 0.5125 | 0.5938 | 0.5342 | 0.5531 | 0.5615 | 0.5389 | 0.4062 | 0.4875 |
| pooled_oof_N640 | fft_only | calibrated_val | 0.5406 | 0.5243 | 0.8781 | 0.2031 | 0.6565 | 0.5406 | 0.5615 | 0.5389 | 0.7969 | 0.1219 |
| macro_per_pair_G5 | fft_only | default_0.5 | 0.5531 +/- 0.0498 | 0.6014 | 0.5125 | 0.5938 | 0.4992 +/- 0.1544 | 0.5531 | 0.5954 +/- 0.0569 | 0.5784 | 0.4062 | 0.4875 |
| macro_per_pair_G5 | fft_only | calibrated_val | 0.5406 +/- 0.0633 | 0.5238 | 0.8781 | 0.2031 | 0.6481 +/- 0.0877 | 0.5406 | 0.5954 +/- 0.0569 | 0.5784 | 0.7969 | 0.1219 |
| pooled_oof_N640 | vit_only | default_0.5 | 0.5594 | 0.5709 | 0.4781 | 0.6406 | 0.5204 | 0.5594 | 0.6055 | 0.6090 | 0.3594 | 0.5219 |
| pooled_oof_N640 | vit_only | calibrated_val | 0.5922 | 0.5808 | 0.6625 | 0.5219 | 0.6190 | 0.5922 | 0.6055 | 0.6090 | 0.4781 | 0.3375 |
| macro_per_pair_G5 | vit_only | default_0.5 | 0.5594 +/- 0.0464 | 0.5351 | 0.4781 | 0.6406 | 0.4147 +/- 0.3160 | 0.5594 | 0.7699 +/- 0.1043 | 0.7715 | 0.3594 | 0.5219 |
| macro_per_pair_G5 | vit_only | calibrated_val | 0.5922 +/- 0.0664 | 0.4660 | 0.6625 | 0.5219 | 0.5412 +/- 0.3085 | 0.5922 | 0.7699 +/- 0.1043 | 0.7715 | 0.4781 | 0.3375 |
| pooled_oof_N640 | fusion | default_0.5 | 0.6297 | 0.6456 | 0.5750 | 0.6844 | 0.6083 | 0.6297 | 0.6738 | 0.6597 | 0.3156 | 0.4250 |
| pooled_oof_N640 | fusion | calibrated_val | 0.6125 | 0.6091 | 0.6281 | 0.5969 | 0.6185 | 0.6125 | 0.6738 | 0.6597 | 0.4031 | 0.3719 |
| macro_per_pair_G5 | fusion | default_0.5 | 0.6297 +/- 0.1243 | 0.5471 | 0.5750 | 0.6844 | 0.5472 +/- 0.3166 | 0.6297 | 0.7452 +/- 0.1138 | 0.7429 | 0.3156 | 0.4250 |
| macro_per_pair_G5 | fusion | calibrated_val | 0.6125 +/- 0.1347 | 0.7279 | 0.6281 | 0.5969 | 0.5564 +/- 0.3052 | 0.6125 | 0.7452 +/- 0.1138 | 0.7429 | 0.4031 | 0.3719 |

---

## 4. Per-Pair Generalization Breakdown (G = 5 Held-Out Pairs)

| Model | Threshold | Fold / Pair | Threshold Used | Acc | Prec | Rec | Spec | F1 | ROC-AUC | PR-AUC | Mean Score (Real / DF) | CM `[TN, FP, FN, TP]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| fft_only | calibrated_val | F1 `866_878` | `0.3882` | 0.6172 | 0.5664 | 1.0000 | 0.2344 | 0.7232 | 0.6323 | 0.6163 | `0.436 / 0.465` | `[15, 49, 0, 64]` |
| fft_only | calibrated_val | F2 `672_720` | `0.3151` | 0.4844 | 0.4919 | 0.9531 | 0.0156 | 0.6489 | 0.5317 | 0.5329 | `0.683 / 0.705` | `[1, 63, 3, 61]` |
| fft_only | calibrated_val | F3 `585_599` | `0.0787` | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.6667 | 0.6279 | 0.5961 | `0.591 / 0.732` | `[0, 64, 0, 64]` |
| fft_only | calibrated_val | F4 `469_481` | `0.5199` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5356 | 0.4708 | `0.434 / 0.434` | `[32, 32, 32, 32]` |
| fft_only | calibrated_val | F5 `183_253` | `0.3629` | 0.6016 | 0.5607 | 0.9375 | 0.2656 | 0.7018 | 0.6492 | 0.6760 | `0.420 / 0.461` | `[17, 47, 4, 60]` |
| fft_only | default_0.5 | F1 `866_878` | `0.5000` | 0.5391 | 0.6316 | 0.1875 | 0.8906 | 0.2892 | 0.6323 | 0.6163 | `0.436 / 0.465` | `[57, 7, 52, 12]` |
| fft_only | default_0.5 | F2 `672_720` | `0.5000` | 0.5156 | 0.5096 | 0.8281 | 0.2031 | 0.6310 | 0.5317 | 0.5329 | `0.683 / 0.705` | `[13, 51, 11, 53]` |
| fft_only | default_0.5 | F3 `585_599` | `0.5000` | 0.6094 | 0.5833 | 0.7656 | 0.4531 | 0.6622 | 0.6279 | 0.5961 | `0.591 / 0.732` | `[29, 35, 15, 49]` |
| fft_only | default_0.5 | F4 `469_481` | `0.5000` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5356 | 0.4708 | `0.434 / 0.434` | `[32, 32, 32, 32]` |
| fft_only | default_0.5 | F5 `183_253` | `0.5000` | 0.6016 | 0.7826 | 0.2812 | 0.9219 | 0.4138 | 0.6492 | 0.6760 | `0.420 / 0.461` | `[59, 5, 46, 18]` |
| fusion | calibrated_val | F1 `866_878` | `0.5319` | 0.6484 | 0.6022 | 0.8750 | 0.4219 | 0.7134 | 0.7117 | 0.7780 | `0.676 / 0.804` | `[27, 37, 8, 56]` |
| fusion | calibrated_val | F2 `672_720` | `0.5288` | 0.5781 | 0.5806 | 0.5625 | 0.5938 | 0.5714 | 0.6646 | 0.5937 | `0.374 / 0.564` | `[38, 26, 28, 36]` |
| fusion | calibrated_val | F3 `585_599` | `0.1272` | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.6667 | 0.7175 | 0.6761 | `0.448 / 0.629` | `[0, 64, 0, 64]` |
| fusion | calibrated_val | F4 `469_481` | `0.3895` | 0.5078 | 1.0000 | 0.0156 | 1.0000 | 0.0308 | 0.6870 | 0.7162 | `0.049 / 0.093` | `[64, 0, 63, 1]` |
| fusion | calibrated_val | F5 `183_253` | `0.4900` | 0.8281 | 0.9565 | 0.6875 | 0.9688 | 0.8000 | 0.9453 | 0.9505 | `0.182 / 0.617` | `[62, 2, 20, 44]` |
| fusion | default_0.5 | F1 `866_878` | `0.5000` | 0.6094 | 0.5673 | 0.9219 | 0.2969 | 0.7024 | 0.7117 | 0.7780 | `0.676 / 0.804` | `[19, 45, 5, 59]` |
| fusion | default_0.5 | F2 `672_720` | `0.5000` | 0.5859 | 0.5846 | 0.5938 | 0.5781 | 0.5891 | 0.6646 | 0.5937 | `0.374 / 0.564` | `[37, 27, 26, 38]` |
| fusion | default_0.5 | F3 `585_599` | `0.5000` | 0.6172 | 0.6056 | 0.6719 | 0.5625 | 0.6370 | 0.7175 | 0.6761 | `0.448 / 0.629` | `[36, 28, 21, 43]` |
| fusion | default_0.5 | F4 `469_481` | `0.5000` | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.6870 | 0.7162 | `0.049 / 0.093` | `[64, 0, 64, 0]` |
| fusion | default_0.5 | F5 `183_253` | `0.5000` | 0.8359 | 0.9778 | 0.6875 | 0.9844 | 0.8073 | 0.9453 | 0.9505 | `0.182 / 0.617` | `[63, 1, 20, 44]` |
| vit_only | calibrated_val | F1 `866_878` | `0.5850` | 0.5938 | 0.5769 | 0.7031 | 0.4844 | 0.6338 | 0.6733 | 0.7531 | `0.673 / 0.762` | `[31, 33, 19, 45]` |
| vit_only | calibrated_val | F2 `672_720` | `0.4215` | 0.5938 | 0.5882 | 0.6250 | 0.5625 | 0.6061 | 0.6492 | 0.6011 | `0.354 / 0.508` | `[36, 28, 24, 40]` |
| vit_only | calibrated_val | F3 `585_599` | `0.2487` | 0.5859 | 0.5470 | 1.0000 | 0.1719 | 0.7072 | 0.7991 | 0.7970 | `0.330 / 0.411` | `[11, 53, 0, 64]` |
| vit_only | calibrated_val | F4 `469_481` | `0.2139` | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.8413 | 0.8319 | `0.011 / 0.035` | `[64, 0, 64, 0]` |
| vit_only | calibrated_val | F5 `183_253` | `0.5172` | 0.6875 | 0.6176 | 0.9844 | 0.3906 | 0.7590 | 0.8867 | 0.8741 | `0.539 / 0.651` | `[25, 39, 1, 63]` |
| vit_only | default_0.5 | F1 `866_878` | `0.5000` | 0.5938 | 0.5652 | 0.8125 | 0.3750 | 0.6667 | 0.6733 | 0.7531 | `0.673 / 0.762` | `[24, 40, 12, 52]` |
| vit_only | default_0.5 | F2 `672_720` | `0.5000` | 0.5391 | 0.5439 | 0.4844 | 0.5938 | 0.5124 | 0.6492 | 0.6011 | `0.354 / 0.508` | `[38, 26, 33, 31]` |
| vit_only | default_0.5 | F3 `585_599` | `0.5000` | 0.5469 | 1.0000 | 0.0938 | 1.0000 | 0.1714 | 0.7991 | 0.7970 | `0.330 / 0.411` | `[64, 0, 58, 6]` |
| vit_only | default_0.5 | F4 `469_481` | `0.5000` | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.8413 | 0.8319 | `0.011 / 0.035` | `[64, 0, 64, 0]` |
| vit_only | default_0.5 | F5 `183_253` | `0.5000` | 0.6172 | 0.5664 | 1.0000 | 0.2344 | 0.7232 | 0.8867 | 0.8741 | `0.539 / 0.651` | `[15, 49, 0, 64]` |

### Per-Video Failure Diagnosis Within Pairs (`Fusion`, `default_0.5` & `calibrated_val`)

| Pair | Video ID (`class`) | Samples | Mean Prob | Acc @ 0.50 | Acc @ tau*_val |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `183_253` | `183` (real) | 32 | 0.1500 | 0.9688 | 0.9688 |
| `183_253` | `183_253` (deepfake) | 32 | 0.4478 | 0.3750 | 0.3750 |
| `183_253` | `253` (real) | 32 | 0.2143 | 1.0000 | 0.9688 |
| `183_253` | `253_183` (deepfake) | 32 | 0.7866 | 1.0000 | 1.0000 |
| `469_481` | `469` (real) | 32 | 0.0971 | 1.0000 | 1.0000 |
| `469_481` | `469_481` (deepfake) | 32 | 0.1777 | 0.0000 | 0.0312 |
| `469_481` | `481` (real) | 32 | 0.0013 | 1.0000 | 1.0000 |
| `469_481` | `481_469` (deepfake) | 32 | 0.0093 | 0.0000 | 0.0000 |
| `585_599` | `585` (real) | 32 | 0.2223 | 1.0000 | 0.0000 |
| `585_599` | `585_599` (deepfake) | 32 | 0.4611 | 0.3438 | 1.0000 |
| `585_599` | `599` (real) | 32 | 0.6728 | 0.1250 | 0.0000 |
| `585_599` | `599_585` (deepfake) | 32 | 0.7977 | 1.0000 | 1.0000 |
| `672_720` | `672` (real) | 32 | 0.0437 | 1.0000 | 1.0000 |
| `672_720` | `672_720` (deepfake) | 32 | 0.6963 | 0.8750 | 0.8125 |
| `672_720` | `720` (real) | 32 | 0.7037 | 0.1562 | 0.1875 |
| `672_720` | `720_672` (deepfake) | 32 | 0.4318 | 0.3125 | 0.3125 |
| `866_878` | `866` (real) | 32 | 0.4284 | 0.5938 | 0.8438 |
| `866_878` | `866_878` (deepfake) | 32 | 0.6232 | 0.8438 | 0.7500 |
| `866_878` | `878` (real) | 32 | 0.9235 | 0.0000 | 0.0000 |
| `866_878` | `878_866` (deepfake) | 32 | 0.9851 | 1.0000 | 1.0000 |

---

## 5. Statistical Analysis & Exploratory Limitations

### A. Pooled Frame-Level Uncertainty (`N = 640`, Anti-Conservative Under Frame Autocorrelation)
- **Pooled ROC-AUC (`95%` Stratified Bootstrap CI, `B=10,000`):** Fusion = `0.6738` `[0.63145458984375, 0.7151855468749999]`, ViT-only = `0.6055` `[0.561630859375, 0.6483017578124999]`, FFT-only = `0.5615` `[0.51610302734375, 0.605722900390625]`.
- **Pooled Paired $\Delta$ROC-AUC (Fusion - FFT):** `+0.1123`, 95% Bootstrap CI `[0.05871069335937489, 0.1652744140625001]`, DeLong `z=4.1111` (`p=3.937e-05`).
- **Pooled Paired $\Delta$ROC-AUC (Fusion - ViT):** `+0.0683`, 95% Bootstrap CI `[0.040419433593749984, 0.09694482421874996]`, DeLong `z=4.7641` (`p=1.897e-06`).

### B. Pair-Level Exploratory Analysis (`G = 5` Independent Pairs, `df = 4`)
- **Per-Pair ROC-AUC Paired $t$-Test:** Fusion - FFT = `+0.1499` (`t=3.8503`, `p=0.0183`, 95% $t$-CI `[0.0418, 0.2579]`); Fusion - ViT = `-0.0247` (`t=-0.6125`, `p=0.5733`, 95% $t$-CI `[-0.1367, 0.0873]`).
- **Per-Pair Calibrated Accuracy Paired $t$-Test:** Fusion - FFT = `+0.0719` (`t=1.7102`, `p=0.1624`); Fusion - ViT = `+0.0203` (`t=0.5391`, `p=0.6184`).
- **Exact Pair-Cluster Bootstrap (`5^5 = 3,125` resamples):** $\Delta$ROC-AUC(Fusion - FFT) mean `+0.1198`, 95% CI `[0.0482, 0.2241]` (`prop<=0: 0.0000`); $\Delta$ROC-AUC(Fusion - ViT) mean `+0.0497`, 95% CI `[-0.0482, 0.1412]` (`prop<=0: 0.1718`).

> [!WARNING]
> **Critical Statistical Caveat:** Although 5-fold LOPO removes single-pair cherry-picking (`G=5` vs `G=1`), **5 independent video pairs remain severely underpowered for asymptotic cluster-level inference** (`df = 4`, only `126` distinct bootstrap multisets vs. `G >= 30–50` recommended). Pair-level confidence intervals and $p$-values must be treated strictly as **exploratory**, not definitive proof of population-level generalization.

### C. Visual Artifacts
- [pooled_confusion_matrices.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/confusion_matrices/pooled_confusion_matrices.png)
- [oof_roc_and_pr_curves.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/figures/oof_roc_and_pr_curves.png)
- [per_pair_performance_comparison.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/figures/per_pair_performance_comparison.png)

---

## 6. Per-Pair Failure Investigation & Publication Assessment

1. **Collapse of Single-Pair Optimism (`866_878`):** When expanded from `8` frames/video (`32` frames, prior AUC `0.9883`) to `32` frames/video (`128` frames), Fusion ROC-AUC on Fold 1 `866_878` drops to **`0.7117`**. Per-video diagnostics show Subject `878` (real) receives mean probability `0.9235` (`0%` accuracy at both thresholds), ranking above Deepfake `866_878` (`0.6232`), indicating memorization of subject-specific appearance/lighting cues from the `384` training frames.
2. **Inter-Subject Logit Shift & Validation Calibration Instability:**
   - **Pair `469_481` (Fold 4, worst thresholded accuracy):** Both ViT-only (`0.8413` ROC-AUC) and Fusion (`0.6870` ROC-AUC) separate real vs. deepfake frames in rank order within `469_481`, yet raw Fusion logits shift down to `0.049` (real) / `0.093` (deepfake). Because Validation Pair `183_253` yielded `tau* = 0.3895`, recall collapses to `1.56%` (`0.00%` at `0.50`) and accuracy stagnates at `50.78%` (`50.00%`). Notably, `469.mp4` (`854x480`) and `481` (`1280x720`) differ in source resolution/aspect domain from validation `183_253` (`1280x720`).
   - **Pair `585_599` (Fold 3):** Calibrating on low-probability Pair `469_481` drives Fusion `tau*` down to `0.1272`, causing `0.00%` specificity (`64/64` false positives) and `50.00%` accuracy on `585_599` (vs. `61.72%` at `0.50`).
   - **Pair `672_720` (Fold 2, lowest Fusion ROC-AUC `0.6646`):** Real frames of `720.mp4` (`656x480` SD source) receive mean Fusion score `0.7037` (`15.62%` real accuracy at `0.50`)—higher than Deepfake `720_672` (`0.4318`, `31.25%` deepfake accuracy).
3. **Pooled vs. Macro Divergence (`ViT-only` vs. `Fusion`):** ViT-only actually achieves higher macro-average per-pair ROC-AUC (`0.7699 +/- 0.1043`) than Fusion (`0.7452 +/- 0.1138`), whereas Fusion outperforms ViT-only on pooled OOF ROC-AUC (`0.6738` vs. `0.6055`) and pooled accuracy (`62.97%` vs. `55.94%`). Adding FFT mitigates extreme inter-identity probability scale drift across pairs, but across the `G = 5` independent pairs Fusion is **not** statistically superior to ViT-only (`paired t = -0.6125, p = 0.5733` on ROC-AUC; `p = 0.6184` on calibrated accuracy).
4. **Publication Readiness Verdict:** This 5-fold LOPO evaluation provides **much stronger, honest scientific evidence than the prior single-pair (`G=1`) test**, proving that the prior `0.9883` AUC did not generalize across unseen pairs (`macro ROC-AUC = 0.7452`, `pooled ROC-AUC = 0.6738`, `pooled Acc = 62.97%`). However, with only **$G = 5$ pairs** (20 videos, single Deepfakes manipulation family at `c23`) and non-significant pair-level gains over ViT-only, the current dataset does **not** yet support strong claims of general deepfake detection or publication at top forensic venues without scaling to `>= 30–50` diverse FF++ pairs and multi-manipulation benchmarks.

