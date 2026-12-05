# Identity, Face-Scale, and Quality Bias Diagnostic Report

> **Scope & Epistemic Caveat:** All results below are **exploratory** ($G = 5$ independent video pairs, single manipulation method `Deepfakes` `c23`). No models were retrained, no test labels were used for tuning, and all original datasets, checkpoints, and feature caches remain untouched.

## 1. Methodological Validity & Artifact Availability
- **Frozen Fusion Models Verified:** `mild_70_30`, `full_60_40`, and `improved_ln_fusion` reproduced `clean_224` frozen OOF predictions across all 5 LOPO folds to `< 3e-8` max absolute difference.
- **Single-Modality Availability:** Frozen `FFT-only` and `ViT-only` OOF predictions exist **only on `clean_224`** (`independent_pair_evaluation/out_of_fold_predictions.csv` and `improved_lopo_evaluation/improved_oof_predictions.csv`). They are **not available** for `mild_70_30`, `full_60_40`, or the 8 degraded conditions; for those frozen fusion models, branch attribution is measured via exact input-gradient norms rather than fabricating single-modality predictions.
- **Face-Scale Normalization Validity:** Existing extracted PNGs are `224×224` crops warped from native `(bbox_w, bbox_h)` boxes (`145×197` up to `308×403`). Controlled normalization (`norm_aspect_pad_160` and `norm_aspect_pad_112`) restores each frame's native aspect ratio and **strictly downscales** (`160 < 197 < 224`) onto a border-mean `224×224` canvas without upscaling or inventing facial details.

## 2. Investigation A: Face-Scale Normalization
### Native Crop Geometry
| Pair | Video (Class) | Mean BBox W×H | Mean Area | Aspect Ratio (W/H) |
|---|---|---:|---:|---:|
| `183_253` | `183` (real) | `244.8×339.0` | 82992 | 0.722 |
| `183_253` | `183_253` (deepfake) | `236.5×329.2` | 77850 | 0.719 |
| `183_253` | `253` (real) | `274.2×354.1` | 97608 | 0.775 |
| `183_253` | `253_183` (deepfake) | `256.6×344.9` | 88568 | 0.746 |
| `469_481` | `469` (real) | `158.4×237.3` | 37642 | 0.669 |
| `469_481` | `469_481` (deepfake) | `160.5×232.7` | 37378 | 0.691 |
| `469_481` | `481` (real) | `156.6×209.0` | 32736 | 0.749 |
| `469_481` | `481_469` (deepfake) | `154.3×209.5` | 32360 | 0.737 |
| `585_599` | `585` (real) | `193.6×259.2` | 50192 | 0.747 |
| `585_599` | `585_599` (deepfake) | `188.6×255.5` | 48197 | 0.739 |
| `585_599` | `599` (real) | `200.2×270.8` | 54243 | 0.739 |
| `585_599` | `599_585` (deepfake) | `199.2×268.7` | 53544 | 0.742 |
| `672_720` | `672` (real) | `171.8×229.6` | 39467 | 0.749 |
| `672_720` | `672_720` (deepfake) | `170.3×227.4` | 38730 | 0.749 |
| `672_720` | `720` (real) | `165.9×229.2` | 38071 | 0.725 |
| `672_720` | `720_672` (deepfake) | `166.2×229.5` | 38171 | 0.725 |
| `866_878` | `866` (real) | `240.6×341.0` | 82061 | 0.706 |
| `866_878` | `866_878` (deepfake) | `242.4×328.3` | 79592 | 0.738 |
| `866_878` | `878` (real) | `269.8×383.6` | 103515 | 0.704 |
| `866_878` | `878_866` (deepfake) | `256.1×378.9` | 97035 | 0.676 |

### Before vs. After Aspect-Preserving Scale Normalization (REAL vs. FAKE Separately)
| Scope | Model | Class | `clean_224` Mean P (Err@0.5) | `norm_160` Mean P (Err@0.5) | `norm_112` Mean P (Err@0.5) |
|---|---|---|---:|---:|---:|
| `ALL` | `mild_70_30` | `real` | 0.249 (17.2%) | 0.222 (14.4%) | 0.229 (12.2%) |
| `ALL` | `mild_70_30` | `deepfake` | 0.466 (54.1%) | 0.321 (72.5%) | 0.296 (81.2%) |
| `ALL` | `full_60_40` | `real` | 0.301 (13.4%) | 0.279 (10.0%) | 0.315 (7.2%) |
| `ALL` | `full_60_40` | `deepfake` | 0.422 (61.3%) | 0.356 (75.6%) | 0.377 (79.1%) |
| `ALL` | `improved_ln_fusion` | `real` | 0.408 (30.3%) | 0.321 (19.1%) | 0.423 (32.2%) |
| `ALL` | `improved_ln_fusion` | `deepfake` | 0.584 (38.1%) | 0.465 (56.6%) | 0.518 (49.7%) |
| `469_481` | `mild_70_30` | `real` | 0.020 (0.0%) | 0.026 (0.0%) | 0.255 (20.3%) |
| `469_481` | `mild_70_30` | `deepfake` | 0.033 (100.0%) | 0.027 (100.0%) | 0.316 (71.9%) |
| `469_481` | `full_60_40` | `real` | 0.069 (0.0%) | 0.076 (0.0%) | 0.151 (3.1%) |
| `469_481` | `full_60_40` | `deepfake` | 0.081 (100.0%) | 0.084 (100.0%) | 0.199 (92.2%) |
| `469_481` | `improved_ln_fusion` | `real` | 0.336 (32.8%) | 0.158 (1.6%) | 0.427 (34.4%) |
| `469_481` | `improved_ln_fusion` | `deepfake` | 0.384 (57.8%) | 0.218 (92.2%) | 0.574 (40.6%) |
| `866_878` | `mild_70_30` | `real` | 0.646 (62.5%) | 0.419 (43.8%) | 0.217 (14.1%) |
| `866_878` | `mild_70_30` | `deepfake` | 0.875 (7.8%) | 0.512 (48.4%) | 0.313 (78.1%) |
| `866_878` | `full_60_40` | `real` | 0.497 (48.4%) | 0.402 (32.8%) | 0.415 (26.6%) |
| `866_878` | `full_60_40` | `deepfake` | 0.625 (25.0%) | 0.495 (51.6%) | 0.457 (76.6%) |
| `866_878` | `improved_ln_fusion` | `real` | 0.455 (39.1%) | 0.189 (6.2%) | 0.199 (3.1%) |
| `866_878` | `improved_ln_fusion` | `deepfake` | 0.664 (28.1%) | 0.390 (65.6%) | 0.253 (96.9%) |

## 3. Investigation B: Identity-Invariance Analysis
| Feature Space | Silhouette Pair (5) | Silhouette Subject (10) | Silhouette Class (2) | 1-NN Pair Purity | 1-NN Class Purity | PCA-5 $\eta^2$ Pair | PCA-5 $\eta^2$ Class |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fft_raw` | 0.0482 | 0.2864 | 0.0158 | 99.7% | 84.4% | 0.238 | 0.016 |
| `fft_l2` | -0.0161 | 0.3968 | 0.0166 | 99.7% | 84.1% | 0.231 | 0.011 |
| `vit_raw` | 0.2291 | 0.4542 | 0.0064 | 100.0% | 88.6% | 0.639 | 0.000 |
| `vit_l2` | 0.3191 | 0.6846 | 0.0046 | 100.0% | 88.6% | 0.635 | 0.001 |

### Within-Pair REAL vs. FAKE Separability
| Space | Pair | Centroid Cosine Sim | Within-Pair Cohen's $d$ | Within-Pair 1-NN Class Purity |
|---|---|---:|---:|---:|
| `fft_l2` | `183_253` | 0.9998 | 0.839 | 95.3% |
| `fft_l2` | `469_481` | 0.9999 | 1.270 | 94.5% |
| `fft_l2` | `585_599` | 0.9998 | 0.483 | 84.4% |
| `fft_l2` | `672_720` | 0.9999 | 1.053 | 53.1% |
| `fft_l2` | `866_878` | 0.9999 | 1.243 | 93.0% |
| `vit_l2` | `183_253` | 0.9791 | 1.870 | 99.2% |
| `vit_l2` | `469_481` | 0.9758 | 2.702 | 98.4% |
| `vit_l2` | `585_599` | 0.9883 | 2.704 | 75.0% |
| `vit_l2` | `672_720` | 0.9902 | 2.091 | 73.4% |
| `vit_l2` | `866_878` | 0.9839 | 1.206 | 96.9% |

## 4. Investigation C: Modality Contribution (`clean_224` + Fusion Gradient Attribution)
| Scope | Model | Modality | Acc@0.5 | FPR@0.5 | FNR@0.5 | ROC-AUC | `bbox_area` Pearson $r$ (ALL) |
|---|---|---|---:|---:|---:|---:|---:|
| `ALL` | `fft_only_mlp` | `FFT` | 55.3% | 40.6% | 48.8% | 0.562 | -0.180 |
| `ALL` | `vit_only_mlp` | `ViT` | 55.9% | 35.9% | 52.2% | 0.606 | +0.702 |
| `ALL` | `fusion_mlp` | `Fusion` | 63.0% | 31.6% | 42.5% | 0.674 | +0.439 |
| `ALL` | `reg_fft` | `FFT` | 55.8% | 55.9% | 32.5% | 0.583 | -0.097 |
| `ALL` | `reg_vit` | `ViT` | 57.5% | 35.6% | 49.4% | 0.627 | +0.662 |
| `ALL` | `reg_balanced_fusion` | `Fusion` | 64.1% | 45.9% | 25.9% | 0.683 | +0.246 |
| `ALL` | `improved_ln_fusion` | `Fusion` | 65.8% | 30.3% | 38.1% | 0.695 | +0.269 |
| `ALL` | `mild_70_30` | `Fusion` | 64.4% | 17.2% | 54.1% | 0.681 | +0.606 |
| `ALL` | `full_60_40` | `Fusion` | 62.7% | 13.4% | 61.3% | 0.695 | +0.560 |
| `469_481` | `fft_only_mlp` | `FFT` | 50.0% | 50.0% | 50.0% | 0.536 | -0.180 |
| `469_481` | `vit_only_mlp` | `ViT` | 50.0% | 0.0% | 100.0% | 0.841 | +0.702 |
| `469_481` | `fusion_mlp` | `Fusion` | 50.0% | 0.0% | 100.0% | 0.687 | +0.439 |
| `469_481` | `reg_fft` | `FFT` | 50.0% | 50.0% | 50.0% | 0.526 | -0.097 |
| `469_481` | `reg_vit` | `ViT` | 50.0% | 0.0% | 100.0% | 0.759 | +0.662 |
| `469_481` | `reg_balanced_fusion` | `Fusion` | 49.2% | 48.4% | 53.1% | 0.583 | +0.246 |
| `469_481` | `improved_ln_fusion` | `Fusion` | 54.7% | 32.8% | 57.8% | 0.633 | +0.269 |
| `469_481` | `mild_70_30` | `Fusion` | 50.0% | 0.0% | 100.0% | 0.856 | +0.606 |
| `469_481` | `full_60_40` | `Fusion` | 50.0% | 0.0% | 100.0% | 0.881 | +0.560 |
| `866_878` | `fft_only_mlp` | `FFT` | 53.9% | 10.9% | 81.2% | 0.632 | -0.180 |
| `866_878` | `vit_only_mlp` | `ViT` | 59.4% | 62.5% | 18.8% | 0.673 | +0.702 |
| `866_878` | `fusion_mlp` | `Fusion` | 60.9% | 70.3% | 7.8% | 0.712 | +0.439 |
| `866_878` | `reg_fft` | `FFT` | 62.5% | 40.6% | 34.4% | 0.722 | -0.097 |
| `866_878` | `reg_vit` | `ViT` | 58.6% | 79.7% | 3.1% | 0.718 | +0.662 |
| `866_878` | `reg_balanced_fusion` | `Fusion` | 56.2% | 87.5% | 0.0% | 0.919 | +0.246 |
| `866_878` | `improved_ln_fusion` | `Fusion` | 66.4% | 39.1% | 28.1% | 0.739 | +0.269 |
| `866_878` | `mild_70_30` | `Fusion` | 64.8% | 62.5% | 7.8% | 0.699 | +0.606 |
| `866_878` | `full_60_40` | `Fusion` | 63.3% | 48.4% | 25.0% | 0.755 | +0.560 |

### Visualizations & Artifacts
- [face_scale_normalization_effects.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/identity_quality_bias_experiment/face_scale_normalization_effects.png)
- [identity_vs_class_clustering.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/identity_quality_bias_experiment/identity_vs_class_clustering.png)
- [modality_contribution_diagnostics.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/identity_quality_bias_experiment/modality_contribution_diagnostics.png)
- [integrity_and_leakage_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/identity_quality_bias_experiment/integrity_and_leakage_audit.json)