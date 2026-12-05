# Diagnostic Audit & Validation-Tuned Improvement Report

## 1. Root-Cause Findings from 5-Fold LOPO Audit
- **Subject/Pair Variance Dominates Signal (`diagnostic_audit.json`):** Raw `FFT (158-d)` has $\eta^2_{\text{pair}}=0.2199$ and $\eta^2_{\text{subj}}=0.7448$ vs. $\eta^2_{\text{class}}=0.0148$ (`14.9x` pair-to-class ratio). Raw `ViT (768-d)` has $\eta^2_{\text{pair}}=0.4592$ and $\eta^2_{\text{subj}}=0.7864$ vs. $\eta^2_{\text{class}}=0.0038$ (`120.9x` ratio!).
- **Severe Resolution & Crop-Size Confounding:** Native YuNet face crop width `bbox_w` (`154–274 px`, spanning `656x480`, `854x480`, `1280x720`, `1920x1080`) has `r = -0.054` with ground-truth label yet **`r = +0.692` (`p = 2.5e-92`)** with `ViT-only` probability and **`r = +0.431` (`p = 2.9e-30`)** with `Fusion` probability.
- **Threshold Instability (`tau*_val`):** With `G=1` validation pair per fold, extreme pair logit shifts (`469_481` collapsed to `[0.001, 0.18]`, forcing Fold 3 `tau*=0.1272`) caused naive Youden calibration to degrade accuracy (`62.97% -> 61.25%` baseline Fusion; `50.00%` on `585_599`).
- **Fusion Overfitting & Modality Imbalance:** Baseline Fusion (`255k` params, `BatchNorm1d`, `W1` norm `9.2` ViT vs `4.1` FFT) reached `99.7–100%` train accuracy by epoch `1–4` (`best_epoch=1` on Fold 3) and degraded macro ROC-AUC vs ViT-only (`0.7452` vs `0.7699`).

## 2. Measurable Baseline vs. Improved Comparison (5-Fold LOPO, N = 640)

| Aggregation | Model | Threshold | Accuracy | Precision | Recall | Spec | F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pooled_oof_N640 | baseline_fft_only | default_0.5 | 0.5531 | 0.5578 | 0.5125 | 0.5938 | 0.5342 | 0.5615 | 0.5389 |
| pooled_oof_N640 | baseline_fft_only | calibrated_val | 0.5406 | 0.5243 | 0.8781 | 0.2031 | 0.6565 | 0.5615 | 0.5389 |
| macro_per_pair_G5 | baseline_fft_only | default_0.5 | 0.5531 | 0.6014 | 0.5125 | 0.5938 | 0.4992 | 0.5954 | 0.5784 |
| macro_per_pair_G5 | baseline_fft_only | calibrated_val | 0.5406 | 0.5238 | 0.8781 | 0.2031 | 0.6481 | 0.5954 | 0.5784 |
| pooled_oof_N640 | baseline_vit_only | default_0.5 | 0.5594 | 0.5709 | 0.4781 | 0.6406 | 0.5204 | 0.6055 | 0.6090 |
| pooled_oof_N640 | baseline_vit_only | calibrated_val | 0.5922 | 0.5808 | 0.6625 | 0.5219 | 0.6190 | 0.6055 | 0.6090 |
| macro_per_pair_G5 | baseline_vit_only | default_0.5 | 0.5594 | 0.5351 | 0.4781 | 0.6406 | 0.4147 | 0.7699 | 0.7715 |
| macro_per_pair_G5 | baseline_vit_only | calibrated_val | 0.5922 | 0.4660 | 0.6625 | 0.5219 | 0.5412 | 0.7699 | 0.7715 |
| pooled_oof_N640 | baseline_fusion | default_0.5 | 0.6297 | 0.6456 | 0.5750 | 0.6844 | 0.6083 | 0.6738 | 0.6597 |
| pooled_oof_N640 | baseline_fusion | calibrated_val | 0.6125 | 0.6091 | 0.6281 | 0.5969 | 0.6185 | 0.6738 | 0.6597 |
| macro_per_pair_G5 | baseline_fusion | default_0.5 | 0.6297 | 0.5471 | 0.5750 | 0.6844 | 0.5472 | 0.7452 | 0.7429 |
| macro_per_pair_G5 | baseline_fusion | calibrated_val | 0.6125 | 0.7279 | 0.6281 | 0.5969 | 0.5564 | 0.7452 | 0.7429 |
| pooled_oof_N640 | reg_fft | default_0.5 | 0.5578 | 0.5468 | 0.6750 | 0.4406 | 0.6042 | 0.5825 | 0.5329 |
| macro_per_pair_G5 | reg_fft | default_0.5 | 0.5578 | 0.5549 | 0.6750 | 0.4406 | 0.5975 | 0.6422 | 0.6308 |
| pooled_oof_N640 | reg_fft | calibrated_val | 0.5047 | 0.5035 | 0.6813 | 0.3281 | 0.5790 | 0.5825 | 0.5329 |
| macro_per_pair_G5 | reg_fft | calibrated_val | 0.5047 | 0.4025 | 0.6813 | 0.3281 | 0.4977 | 0.6422 | 0.6308 |
| pooled_oof_N640 | reg_fft | shrunk_val | 0.5437 | 0.5337 | 0.6937 | 0.3937 | 0.6033 | 0.5825 | 0.5329 |
| macro_per_pair_G5 | reg_fft | shrunk_val | 0.5437 | 0.5632 | 0.6937 | 0.3937 | 0.5593 | 0.6422 | 0.6308 |
| pooled_oof_N640 | reg_vit | default_0.5 | 0.5750 | 0.5870 | 0.5062 | 0.6438 | 0.5436 | 0.6275 | 0.6193 |
| macro_per_pair_G5 | reg_vit | default_0.5 | 0.5750 | 0.5498 | 0.5062 | 0.6438 | 0.4230 | 0.7937 | 0.7973 |
| pooled_oof_N640 | reg_vit | calibrated_val | 0.5687 | 0.5585 | 0.6562 | 0.4813 | 0.6034 | 0.6275 | 0.6193 |
| macro_per_pair_G5 | reg_vit | calibrated_val | 0.5687 | 0.4562 | 0.6562 | 0.4813 | 0.5229 | 0.7937 | 0.7973 |
| pooled_oof_N640 | reg_vit | shrunk_val | 0.6328 | 0.6316 | 0.6375 | 0.6281 | 0.6345 | 0.6275 | 0.6193 |
| macro_per_pair_G5 | reg_vit | shrunk_val | 0.6328 | 0.5261 | 0.6375 | 0.6281 | 0.5624 | 0.7937 | 0.7973 |
| pooled_oof_N640 | reg_balanced_fusion | default_0.5 | 0.6406 | 0.6172 | 0.7406 | 0.5406 | 0.6733 | 0.6833 | 0.6651 |
| macro_per_pair_G5 | reg_balanced_fusion | default_0.5 | 0.6406 | 0.6349 | 0.7406 | 0.5406 | 0.6645 | 0.7695 | 0.7586 |
| pooled_oof_N640 | reg_balanced_fusion | calibrated_val | 0.6328 | 0.5995 | 0.8000 | 0.4656 | 0.6854 | 0.6833 | 0.6651 |
| macro_per_pair_G5 | reg_balanced_fusion | calibrated_val | 0.6328 | 0.6048 | 0.8000 | 0.4656 | 0.6754 | 0.7695 | 0.7586 |
| pooled_oof_N640 | reg_balanced_fusion | shrunk_val | 0.6469 | 0.6073 | 0.8313 | 0.4625 | 0.7018 | 0.6833 | 0.6651 |
| macro_per_pair_G5 | reg_balanced_fusion | shrunk_val | 0.6469 | 0.6110 | 0.8313 | 0.4625 | 0.6960 | 0.7695 | 0.7586 |
| pooled_oof_N640 | improved_ln_fusion | default_0.5 | 0.6578 | 0.6712 | 0.6188 | 0.6969 | 0.6439 | 0.6945 | 0.7329 |
| macro_per_pair_G5 | improved_ln_fusion | default_0.5 | 0.6578 | 0.6823 | 0.6188 | 0.6969 | 0.6330 | 0.7475 | 0.7699 |
| pooled_oof_N640 | improved_ln_fusion | calibrated_val | 0.5922 | 0.5751 | 0.7063 | 0.4781 | 0.6339 | 0.6945 | 0.7329 |
| macro_per_pair_G5 | improved_ln_fusion | calibrated_val | 0.5922 | 0.5894 | 0.7063 | 0.4781 | 0.6192 | 0.7475 | 0.7699 |
| pooled_oof_N640 | improved_ln_fusion | shrunk_val | 0.6156 | 0.6016 | 0.6844 | 0.5469 | 0.6404 | 0.6945 | 0.7329 |
| macro_per_pair_G5 | improved_ln_fusion | shrunk_val | 0.6156 | 0.6022 | 0.6844 | 0.5469 | 0.6311 | 0.7475 | 0.7699 |

## 3. Exploratory Statistical Comparison (`statistical_comparison.json`)
- **Pooled DeLong (`Improved-LN-Fusion` vs `Baseline Fusion`):** `Delta AUC = +0.0207` (`z = 1.132`, `p = 0.2576`; note frame correlation).
- **Pair-Level `t`-Test (`G=5, df=4`, exploratory):** `Improved-LN-Fusion` vs `Baseline Fusion`: `ROC-AUC Delta = +0.0022` (`p = 0.9286`); `Acc@0.5 Delta = +0.0281` (`p = 0.2497`).
