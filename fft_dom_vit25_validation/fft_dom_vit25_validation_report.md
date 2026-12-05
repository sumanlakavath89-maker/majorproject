# Rigorous 5-Fold LOPO Validation Report: `fft_dom_vit25` vs. Frozen Controls

> **Scope & Epistemic Caveat:** Exploratory 5-fold LOPO evaluation ($G = 5$ independent video pairs, `Deepfakes` `c23` only). Zero models were retrained, zero test labels were used for threshold selection, and all uncertainty summaries (mean ± SD, min–max, wins/5) make **no statistical significance claims**.

## 1. Threshold Regimes & Verification
- **OOF Reproduction Check:** `fft_dom_vit25` max abs diff = `1.11e-16`; `vit_scale_residual` max abs diff = `1.11e-16`.
- **Leakage Verification:** All 5 `APPROVED_FOLDS` passed `verify_dataframe_fold_leakage` (`fold_leakage_verified: true`).

## 2. Pooled Clean & Quality-Group Performance (`fixed_0.50` vs `shrunk_val`)
| Model | Regime | Clean Acc / BalAcc | Clean Prec / Rec / Spec / F1 | Clean ROC / PR AUC | JPEG BalAcc | LowRes BalAcc | Blur BalAcc | Noise BalAcc | Combined BalAcc | Deg Mean ROC / PR AUC |
|---|---|---:|---|---|---|---|---|---|---|---|---|
| `fft_dom_vit25` | `fixed_0.50` | 68.0% / 68.0% | 82.5% / 45.6% / 90.3% / 0.588 | 0.754 / 0.777 | 67.3% | 60.5% | 58.3% | 60.5% | 49.8% | 0.708 / 0.721 |
| `mild_70_30` | `fixed_0.50` | 64.4% / 64.4% | 72.8% / 45.9% / 82.8% / 0.563 | 0.681 / 0.652 | 64.3% | 63.4% | 64.8% | 69.7% | 51.1% | 0.664 / 0.644 |
| `full_60_40` | `fixed_0.50` | 62.7% / 62.7% | 74.3% / 38.8% / 86.6% / 0.509 | 0.695 / 0.719 | 61.7% | 59.6% | 60.2% | 55.3% | 60.6% | 0.656 / 0.666 |
| `improved_ln_fusion` | `fixed_0.50` | 65.8% / 65.8% | 67.1% / 61.9% / 69.7% / 0.644 | 0.695 / 0.733 | 61.8% | 51.1% | 50.8% | 50.2% | 53.3% | 0.615 / 0.641 |
| `vit_scale_residual` | `fixed_0.50` | 66.2% / 66.2% | 73.6% / 50.6% / 81.9% / 0.600 | 0.728 / 0.658 | 65.3% | 57.7% | 55.8% | 62.8% | 59.1% | 0.677 / 0.638 |
| `fft_dom_vit25` | `youden_val` | 59.5% / 59.5% | 61.3% / 51.6% / 67.5% / 0.560 | 0.754 / 0.777 | 59.2% | 55.8% | 59.1% | 55.9% | 53.4% | 0.708 / 0.721 |
| `mild_70_30` | `youden_val` | 62.5% / 62.5% | 63.9% / 57.5% / 67.5% / 0.605 | 0.681 / 0.652 | 61.1% | 57.5% | 60.2% | 61.4% | 53.8% | 0.664 / 0.644 |
| `full_60_40` | `youden_val` | 59.8% / 59.8% | 58.1% / 70.9% / 48.8% / 0.639 | 0.695 / 0.719 | 59.2% | 51.0% | 51.4% | 51.4% | 54.7% | 0.656 / 0.666 |
| `improved_ln_fusion` | `youden_val` | 61.4% / 61.4% | 60.6% / 65.3% / 57.5% / 0.629 | 0.695 / 0.733 | 61.7% | 54.2% | 54.7% | 53.4% | 49.7% | 0.615 / 0.641 |
| `vit_scale_residual` | `youden_val` | 65.2% / 65.2% | 71.9% / 49.7% / 80.6% / 0.588 | 0.728 / 0.658 | 65.3% | 60.2% | 55.9% | 59.4% | 57.7% | 0.677 / 0.638 |
| `fft_dom_vit25` | `shrunk_val` | 66.6% / 66.6% | 80.1% / 44.1% / 89.1% / 0.569 | 0.754 / 0.777 | 67.2% | 59.4% | 57.5% | 58.1% | 49.8% | 0.708 / 0.721 |
| `mild_70_30` | `shrunk_val` | 65.6% / 65.6% | 74.3% / 47.8% / 83.4% / 0.582 | 0.681 / 0.652 | 64.7% | 61.5% | 62.8% | 69.7% | 51.1% | 0.664 / 0.644 |
| `full_60_40` | `shrunk_val` | 66.9% / 66.9% | 70.6% / 57.8% / 75.9% / 0.636 | 0.695 / 0.719 | 65.4% | 54.3% | 54.8% | 52.7% | 57.3% | 0.656 / 0.666 |
| `improved_ln_fusion` | `shrunk_val` | 63.6% / 63.6% | 63.2% / 65.0% / 62.2% / 0.641 | 0.695 / 0.733 | 61.6% | 52.5% | 53.4% | 52.0% | 54.2% | 0.615 / 0.641 |
| `vit_scale_residual` | `shrunk_val` | 65.9% / 65.9% | 73.2% / 50.3% / 81.6% / 0.596 | 0.728 / 0.658 | 65.4% | 58.4% | 57.5% | 61.7% | 59.8% | 0.677 / 0.638 |

## 3. Hotspot Pairs (`469_481` FNR, `866_878` FPR, `183_253` Degraded FPR)
| Model | Regime | `469_481` Clean FNR (Deg FNR) | `866_878` Clean FPR (Deg FPR) | `183_253` Clean FPR (Deg FPR) |
|---|---|---|---|---|
| `fft_dom_vit25` | `fixed_0.50` | 92.2% (68.8%) | 31.2% (47.1%) | 10.9% (59.0%) |
| `mild_70_30` | `fixed_0.50` | 100.0% (79.7%) | 62.5% (57.2%) | 7.8% (40.2%) |
| `full_60_40` | `fixed_0.50` | 100.0% (93.6%) | 48.4% (63.5%) | 3.1% (21.5%) |
| `improved_ln_fusion` | `fixed_0.50` | 57.8% (24.4%) | 39.1% (68.6%) | 29.7% (83.0%) |
| `vit_scale_residual` | `fixed_0.50` | 64.1% (64.8%) | 12.5% (15.2%) | 0.0% (3.3%) |
| `fft_dom_vit25` | `youden_val` | 93.8% (71.5%) | 21.9% (41.2%) | 50.0% (81.8%) |
| `mild_70_30` | `youden_val` | 98.4% (76.0%) | 70.3% (61.5%) | 10.9% (54.1%) |
| `full_60_40` | `youden_val` | 100.0% (92.2%) | 98.4% (99.0%) | 21.9% (68.4%) |
| `improved_ln_fusion` | `youden_val` | 62.5% (26.0%) | 23.4% (34.0%) | 54.7% (86.7%) |
| `vit_scale_residual` | `youden_val` | 50.0% (40.0%) | 0.0% (2.3%) | 0.0% (3.3%) |
| `fft_dom_vit25` | `shrunk_val` | 93.8% (70.1%) | 26.6% (44.3%) | 21.9% (68.6%) |
| `mild_70_30` | `shrunk_val` | 100.0% (77.3%) | 67.2% (60.0%) | 7.8% (46.3%) |
| `full_60_40` | `shrunk_val` | 100.0% (93.4%) | 81.2% (89.3%) | 6.2% (46.3%) |
| `improved_ln_fusion` | `shrunk_val` | 60.9% (25.6%) | 31.2% (53.9%) | 40.6% (84.4%) |
| `vit_scale_residual` | `shrunk_val` | 53.1% (54.9%) | 4.7% (8.6%) | 0.0% (3.3%) |

## 4. Paired Per-Pair Differences vs. `mild_70_30` ($G = 5$ Pairs, Uncertainty Only)
| Model | Regime | Metric | Mean Diff ± SD | Min to Max | Wins / 5 |
|---|---|---|---:|---:|---:|
| `fft_dom_vit25` | `fixed_0.50` | `d_clean_bal_acc` | +0.036 ± 0.039 | -0.031 to +0.070 | 4/5 |
| `fft_dom_vit25` | `fixed_0.50` | `d_clean_roc_auc` | -0.027 ± 0.069 | -0.135 to +0.055 | 1/5 |
| `fft_dom_vit25` | `fixed_0.50` | `d_deg_bal_acc` | -0.017 ± 0.040 | -0.079 to +0.025 | 1/5 |
| `fft_dom_vit25` | `fixed_0.50` | `d_deg_roc_auc` | -0.010 ± 0.048 | -0.064 to +0.068 | 1/5 |
| `full_60_40` | `fixed_0.50` | `d_clean_bal_acc` | -0.017 ± 0.055 | -0.086 to +0.062 | 1/5 |
| `full_60_40` | `fixed_0.50` | `d_clean_roc_auc` | +0.004 ± 0.046 | -0.063 to +0.056 | 3/5 |
| `full_60_40` | `fixed_0.50` | `d_deg_bal_acc` | -0.031 ± 0.051 | -0.105 to +0.024 | 1/5 |
| `full_60_40` | `fixed_0.50` | `d_deg_roc_auc` | -0.016 ± 0.045 | -0.079 to +0.041 | 2/5 |
| `improved_ln_fusion` | `fixed_0.50` | `d_clean_bal_acc` | +0.014 ± 0.041 | -0.055 to +0.047 | 4/5 |
| `improved_ln_fusion` | `fixed_0.50` | `d_clean_roc_auc` | -0.086 ± 0.106 | -0.224 to +0.039 | 1/5 |
| `improved_ln_fusion` | `fixed_0.50` | `d_deg_bal_acc` | -0.080 ± 0.065 | -0.188 to -0.024 | 0/5 |
| `improved_ln_fusion` | `fixed_0.50` | `d_deg_roc_auc` | -0.094 ± 0.071 | -0.179 to +0.004 | 1/5 |
| `vit_scale_residual` | `fixed_0.50` | `d_clean_bal_acc` | +0.019 ± 0.108 | -0.148 to +0.102 | 3/5 |
| `vit_scale_residual` | `fixed_0.50` | `d_clean_roc_auc` | -0.033 ± 0.146 | -0.234 to +0.150 | 2/5 |
| `vit_scale_residual` | `fixed_0.50` | `d_deg_bal_acc` | -0.021 ± 0.048 | -0.084 to +0.039 | 2/5 |
| `vit_scale_residual` | `fixed_0.50` | `d_deg_roc_auc` | -0.029 ± 0.093 | -0.176 to +0.077 | 2/5 |
| `fft_dom_vit25` | `youden_val` | `d_clean_bal_acc` | -0.030 ± 0.074 | -0.156 to +0.023 | 2/5 |
| `fft_dom_vit25` | `youden_val` | `d_clean_roc_auc` | -0.027 ± 0.069 | -0.135 to +0.055 | 1/5 |
| `fft_dom_vit25` | `youden_val` | `d_deg_bal_acc` | -0.020 ± 0.063 | -0.128 to +0.035 | 2/5 |
| `fft_dom_vit25` | `youden_val` | `d_deg_roc_auc` | -0.010 ± 0.048 | -0.064 to +0.068 | 1/5 |
| `full_60_40` | `youden_val` | `d_clean_bal_acc` | -0.027 ± 0.107 | -0.133 to +0.133 | 1/5 |
| `full_60_40` | `youden_val` | `d_clean_roc_auc` | +0.004 ± 0.046 | -0.063 to +0.056 | 3/5 |
| `full_60_40` | `youden_val` | `d_deg_bal_acc` | -0.046 ± 0.051 | -0.104 to +0.007 | 1/5 |
| `full_60_40` | `youden_val` | `d_deg_roc_auc` | -0.016 ± 0.045 | -0.079 to +0.041 | 2/5 |
| `improved_ln_fusion` | `youden_val` | `d_clean_bal_acc` | -0.011 ± 0.142 | -0.211 to +0.180 | 3/5 |
| `improved_ln_fusion` | `youden_val` | `d_clean_roc_auc` | -0.086 ± 0.106 | -0.224 to +0.039 | 1/5 |
| `improved_ln_fusion` | `youden_val` | `d_deg_bal_acc` | -0.028 ± 0.079 | -0.155 to +0.055 | 2/5 |
| `improved_ln_fusion` | `youden_val` | `d_deg_roc_auc` | -0.094 ± 0.071 | -0.179 to +0.004 | 1/5 |
| `vit_scale_residual` | `youden_val` | `d_clean_bal_acc` | +0.027 ± 0.201 | -0.219 to +0.242 | 3/5 |
| `vit_scale_residual` | `youden_val` | `d_clean_roc_auc` | -0.033 ± 0.146 | -0.234 to +0.150 | 2/5 |
| `vit_scale_residual` | `youden_val` | `d_deg_bal_acc` | +0.019 ± 0.105 | -0.094 to +0.175 | 3/5 |
| `vit_scale_residual` | `youden_val` | `d_deg_roc_auc` | -0.029 ± 0.093 | -0.176 to +0.077 | 2/5 |
| `fft_dom_vit25` | `shrunk_val` | `d_clean_bal_acc` | +0.009 ± 0.032 | -0.039 to +0.039 | 3/5 |
| `fft_dom_vit25` | `shrunk_val` | `d_clean_roc_auc` | -0.027 ± 0.069 | -0.135 to +0.055 | 1/5 |
| `fft_dom_vit25` | `shrunk_val` | `d_deg_bal_acc` | -0.019 ± 0.048 | -0.096 to +0.036 | 1/5 |
| `fft_dom_vit25` | `shrunk_val` | `d_deg_roc_auc` | -0.010 ± 0.048 | -0.064 to +0.068 | 1/5 |
| `full_60_40` | `shrunk_val` | `d_clean_bal_acc` | +0.013 ± 0.076 | -0.078 to +0.102 | 2/5 |
| `full_60_40` | `shrunk_val` | `d_clean_roc_auc` | +0.004 ± 0.046 | -0.063 to +0.056 | 3/5 |
| `full_60_40` | `shrunk_val` | `d_deg_bal_acc` | -0.039 ± 0.030 | -0.087 to -0.017 | 0/5 |
| `full_60_40` | `shrunk_val` | `d_deg_roc_auc` | -0.016 ± 0.045 | -0.079 to +0.041 | 2/5 |
| `improved_ln_fusion` | `shrunk_val` | `d_clean_bal_acc` | -0.020 ± 0.088 | -0.133 to +0.062 | 3/5 |
| `improved_ln_fusion` | `shrunk_val` | `d_clean_roc_auc` | -0.086 ± 0.106 | -0.224 to +0.039 | 1/5 |
| `improved_ln_fusion` | `shrunk_val` | `d_deg_bal_acc` | -0.064 ± 0.075 | -0.179 to +0.005 | 1/5 |
| `improved_ln_fusion` | `shrunk_val` | `d_deg_roc_auc` | -0.094 ± 0.071 | -0.179 to +0.004 | 1/5 |
| `vit_scale_residual` | `shrunk_val` | `d_clean_bal_acc` | +0.003 ± 0.127 | -0.195 to +0.148 | 3/5 |
| `vit_scale_residual` | `shrunk_val` | `d_clean_roc_auc` | -0.033 ± 0.146 | -0.234 to +0.150 | 2/5 |
| `vit_scale_residual` | `shrunk_val` | `d_deg_bal_acc` | -0.011 ± 0.035 | -0.073 to +0.009 | 4/5 |
| `vit_scale_residual` | `shrunk_val` | `d_deg_roc_auc` | -0.029 ± 0.093 | -0.176 to +0.077 | 2/5 |

## 5. Artifacts
- [condition_curves_validation.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/condition_curves_validation.png)
- [hotspot_error_comparison.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/hotspot_error_comparison.png)
- [pooled_condition_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/pooled_condition_metrics.csv)
- [quality_group_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/quality_group_summary.csv)
- [per_pair_clean_vs_degraded_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/per_pair_clean_vs_degraded_summary.csv)
- [paired_differences_vs_mild_70_30.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/paired_differences_vs_mild_70_30.csv)
- [pair_level_uncertainty_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/pair_level_uncertainty_summary.csv)
- [fold_thresholds_all_5_models.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/fold_thresholds_all_5_models.csv)
- [integrity_and_leakage_audit.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/integrity_and_leakage_audit.json)