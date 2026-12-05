# ViT Debiasing & Controlled Fusion 5-Fold LOPO Report

> **Scope & Epistemic Caveat:** Exploratory 5-fold LOPO evaluation ($G = 5$ independent video pairs, `Deepfakes` `c23` only). All feature projections, residualizations, and `StandardScaler` fits used training-fold data only; checkpoints were selected on validation pairs only; threshold `0.50` was fixed without test-label tuning.

## 1. Clean vs. Degraded Overall Performance (`tau = 0.50`)
| Config | Clean Acc | Clean BalAcc | Clean Prec / Rec / Spec | Clean F1 | Clean ROC / PR AUC | Deg Acc | Deg BalAcc | Deg F1 | Deg ROC / PR AUC |
|---|---:|---:|---|---:|---|---:|---:|---:|---|
| `improved_ln_fusion` | 65.8% | 65.8% | 67.1% / 61.9% / 69.7% | 0.644 | 0.695 / 0.733 | 55.2% | 55.2% | 0.648 | 0.615 / 0.641 |
| `mild_70_30` | 64.4% | 64.4% | 72.8% / 45.9% / 82.8% | 0.563 | 0.681 / 0.652 | 63.2% | 63.2% | 0.612 | 0.664 / 0.644 |
| `full_60_40` | 62.7% | 62.7% | 74.3% / 38.8% / 86.6% | 0.509 | 0.695 / 0.719 | 60.1% | 60.1% | 0.583 | 0.656 / 0.666 |
| `fft_dom_vit25` | 68.0% | 68.0% | 82.5% / 45.6% / 90.3% | 0.588 | 0.754 / 0.777 | 61.5% | 61.5% | 0.614 | 0.708 / 0.721 |
| `fft_dom_vit50` | 63.3% | 63.3% | 70.9% / 45.0% / 81.6% | 0.551 | 0.718 / 0.685 | 62.2% | 62.2% | 0.599 | 0.691 / 0.663 |
| `vit_top_pc_drop` | 64.4% | 64.4% | 68.4% / 53.4% / 75.3% | 0.600 | 0.718 / 0.728 | 61.0% | 61.0% | 0.595 | 0.690 / 0.703 |
| `vit_subj_nullspace` | 62.0% | 62.0% | 66.8% / 47.8% / 76.2% | 0.557 | 0.686 / 0.730 | 60.0% | 60.0% | 0.576 | 0.661 / 0.686 |
| `vit_scale_residual` | 66.2% | 66.2% | 73.6% / 50.6% / 81.9% | 0.600 | 0.728 / 0.658 | 61.1% | 61.1% | 0.552 | 0.677 / 0.638 |
| `quality_aware_geom` | 57.5% | 57.5% | 62.1% / 38.4% / 76.6% | 0.475 | 0.636 / 0.629 | 57.7% | 57.7% | 0.557 | 0.629 / 0.644 |

## 2. Problematic Pairs: `469_481` (FNR) & `866_878` (FPR)
| Config | `469_481` Clean FNR (AUC) | `469_481` Deg FNR (AUC) | `866_878` Clean FPR (AUC) | `866_878` Deg FPR (AUC) |
|---|---|---|---|---|
| `improved_ln_fusion` | 57.8% (0.633) | 24.4% (0.648) | 39.1% (0.739) | 68.6% (0.671) |
| `mild_70_30` | 100.0% (0.856) | 79.7% (0.779) | 62.5% (0.699) | 57.2% (0.667) |
| `full_60_40` | 100.0% (0.881) | 93.6% (0.820) | 48.4% (0.755) | 63.5% (0.671) |
| `fft_dom_vit25` | 92.2% (0.721) | 68.8% (0.715) | 31.2% (0.754) | 47.1% (0.735) |
| `fft_dom_vit50` | 100.0% (0.799) | 83.4% (0.783) | 68.8% (0.732) | 58.6% (0.661) |
| `vit_top_pc_drop` | 100.0% (0.750) | 89.5% (0.773) | 62.5% (0.752) | 54.5% (0.684) |
| `vit_subj_nullspace` | 90.6% (0.578) | 80.7% (0.683) | 45.3% (0.765) | 45.9% (0.683) |
| `vit_scale_residual` | 64.1% (0.623) | 64.8% (0.604) | 12.5% (0.850) | 15.2% (0.744) |
| `quality_aware_geom` | 100.0% (0.716) | 93.0% (0.736) | 90.6% (0.725) | 88.7% (0.733) |

## 3. ViT Identity-Clustering Check (OOF `clean_224`)
| Config | Silhouette Pair (5) | Silhouette Subject (10) | Silhouette Class (2) |
|---|---:|---:|---:|
| `fft_dom_vit25` | 0.3191 | 0.6846 | 0.0046 |
| `fft_dom_vit50` | 0.3191 | 0.6846 | 0.0046 |
| `vit_top_pc_drop` | 0.3462 | 0.7044 | 0.0055 |
| `vit_subj_nullspace` | 0.3428 | 0.7014 | 0.0054 |
| `vit_scale_residual` | 0.5003 | 0.7084 | 0.0031 |
| `quality_aware_geom` | 0.3191 | 0.6846 | 0.0046 |

## 4. Artifacts
- [debiasing_comparison_overview.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/vit_debiasing_fusion_experiment/debiasing_comparison_overview.png)
- [clean_vs_degraded_summary.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/vit_debiasing_fusion_experiment/clean_vs_degraded_summary.csv)
- [per_pair_clean_vs_degraded.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/vit_debiasing_fusion_experiment/per_pair_clean_vs_degraded.csv)
- [condition_metrics_all_configs.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/vit_debiasing_fusion_experiment/condition_metrics_all_configs.csv)
- [integrity_and_leakage_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/vit_debiasing_fusion_experiment/integrity_and_leakage_audit.json)