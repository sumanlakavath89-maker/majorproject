# Degradation Feature Shift Analysis Report

> **Scope & Epistemic Caveat:** Exploratory analysis of `N = 20` videos (`640` aligned frames per condition, `G = 5` pairs, `Deepfakes` `c23` only). Zero retraining; modality contributions are computed via exact frozen-model weights and forward-pass counterfactual branch swaps, distinguishing correlation from causation.

## 1. FFT & ViT Feature Shift Summary (`REAL` vs. `DEEPFAKE`)
| Condition | Class | ViT Cosine Sim | ViT L2 Shift | FFT L2 Shift |
|---|---|---:|---:|---:|
| `compressed_mp4v` | `real` | 0.9863 | 0.1583 | 0.0143 |
| `compressed_mp4v` | `deepfake` | 0.9854 | 0.1641 | 0.0134 |
| `lowres_240p_mp4v` | `real` | 0.8970 | 0.4396 | 0.1018 |
| `lowres_240p_mp4v` | `deepfake` | 0.8919 | 0.4509 | 0.0979 |
| `combined_severe_video` | `real` | 0.7439 | 0.7028 | 0.1182 |
| `combined_severe_video` | `deepfake` | 0.7497 | 0.6953 | 0.1094 |

### Largest FFT Shifts (`combined_severe_video`, `REAL`)
| FFT Bin | Orig Raw Mean | Combined Raw Mean | Delta | Cohen's $d$ |
|---:|---:|---:|---:|---:|
| `41` | 6.378 | 4.886 | -1.493 | -4.40 |
| `37` | 6.574 | 5.000 | -1.574 | -4.21 |
| `44` | 6.023 | 4.454 | -1.570 | -4.13 |
| `34` | 6.881 | 5.454 | -1.426 | -3.85 |
| `48` | 5.871 | 4.447 | -1.424 | -3.84 |
| `51` | 5.547 | 4.096 | -1.451 | -3.66 |
| `45` | 6.383 | 5.293 | -1.090 | -3.43 |
| `46` | 6.254 | 5.165 | -1.090 | -3.35 |

## 2. Counterfactual Modality Contribution on `REAL` Frames (`ΔP(FAKE)`)
| Model | Condition | Subset (N) | Total ΔP | FFT-Only ΔP | ViT-Only ΔP | $\Delta h_{\text{fft}}$ L2 | $\Delta h_{\text{vit}}$ L2 |
|---|---|---|---:|---:|---:|---:|---:|
| `mild_70_30` | `compressed_mp4v` | `real` (320) | -0.010 | +0.002 | -0.012 | 0.068 | 0.065 |
| `mild_70_30` | `compressed_mp4v` | `real_flipped_to_fake` (3) | +0.266 | +0.114 | +0.145 | 0.072 | 0.058 |
| `mild_70_30` | `lowres_240p_mp4v` | `real` (320) | +0.060 | +0.062 | -0.001 | 0.239 | 0.188 |
| `mild_70_30` | `lowres_240p_mp4v` | `real_flipped_to_fake` (25) | +0.539 | +0.381 | +0.162 | 0.196 | 0.163 |
| `mild_70_30` | `combined_severe_video` | `real` (320) | +0.499 | +0.202 | +0.295 | 0.353 | 0.324 |
| `mild_70_30` | `combined_severe_video` | `real_flipped_to_fake` (205) | +0.715 | +0.309 | +0.422 | 0.377 | 0.343 |
| `fft_dom_vit25` | `compressed_mp4v` | `real` (320) | -0.007 | -0.004 | -0.003 | 0.846 | 0.445 |
| `fft_dom_vit25` | `compressed_mp4v` | `real_flipped_to_fake` (4) | +0.115 | +0.105 | +0.006 | 0.630 | 0.393 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | `real` (320) | +0.055 | +0.059 | +0.000 | 2.796 | 1.266 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | `real_flipped_to_fake` (25) | +0.396 | +0.274 | +0.076 | 2.410 | 1.149 |
| `fft_dom_vit25` | `combined_severe_video` | `real` (320) | +0.610 | +0.370 | +0.227 | 4.114 | 2.173 |
| `fft_dom_vit25` | `combined_severe_video` | `real_flipped_to_fake` (281) | +0.674 | +0.417 | +0.253 | 4.212 | 2.199 |
| `full_60_40` | `compressed_mp4v` | `real` (320) | -0.004 | +0.000 | -0.004 | 0.055 | 0.059 |
| `full_60_40` | `compressed_mp4v` | `real_flipped_to_fake` (5) | +0.041 | +0.012 | +0.030 | 0.044 | 0.060 |
| `full_60_40` | `lowres_240p_mp4v` | `real` (320) | +0.115 | +0.112 | -0.008 | 0.219 | 0.169 |
| `full_60_40` | `lowres_240p_mp4v` | `real_flipped_to_fake` (98) | +0.240 | +0.207 | +0.025 | 0.231 | 0.163 |
| `full_60_40` | `combined_severe_video` | `real` (320) | +0.224 | +0.099 | +0.098 | 0.293 | 0.276 |
| `full_60_40` | `combined_severe_video` | `real_flipped_to_fake` (155) | +0.368 | +0.155 | +0.169 | 0.304 | 0.287 |
| `improved_ln_fusion` | `compressed_mp4v` | `real` (320) | +0.008 | +0.003 | +0.004 | 0.085 | 0.063 |
| `improved_ln_fusion` | `compressed_mp4v` | `real_flipped_to_fake` (16) | +0.138 | +0.074 | +0.063 | 0.098 | 0.064 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | `real` (320) | +0.260 | +0.197 | +0.055 | 0.366 | 0.190 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | `real_flipped_to_fake` (153) | +0.422 | +0.321 | +0.104 | 0.359 | 0.191 |
| `improved_ln_fusion` | `combined_severe_video` | `real` (320) | +0.420 | +0.318 | +0.221 | 0.510 | 0.316 |
| `improved_ln_fusion` | `combined_severe_video` | `real_flipped_to_fake` (221) | +0.538 | +0.422 | +0.271 | 0.540 | 0.330 |
| `vit_scale_residual` | `compressed_mp4v` | `real` (320) | -0.002 | +0.000 | -0.002 | 0.862 | 1.948 |
| `vit_scale_residual` | `compressed_mp4v` | `real_flipped_to_fake` (6) | +0.247 | +0.008 | +0.245 | 0.884 | 2.019 |
| `vit_scale_residual` | `lowres_240p_mp4v` | `real` (320) | +0.556 | +0.012 | +0.542 | 3.113 | 29.117 |
| `vit_scale_residual` | `lowres_240p_mp4v` | `real_flipped_to_fake` (244) | +0.673 | +0.019 | +0.656 | 3.280 | 30.047 |
| `vit_scale_residual` | `combined_severe_video` | `real` (320) | +0.619 | +0.051 | +0.607 | 4.470 | 31.954 |
| `vit_scale_residual` | `combined_severe_video` | `real_flipped_to_fake` (262) | +0.725 | +0.049 | +0.711 | 4.363 | 32.607 |

## 3. Face Geometry Across Conditions
| Condition | Class | Mean BBox W×H | Mean Area | Mean Face Conf |
|---|---|---:|---:|---:|
| `original` | `real` | `207.6×285.3` | 61853 | 0.9417 |
| `original` | `deepfake` | `203.1×280.5` | 59142 | 0.9411 |
| `compressed_mp4v` | `real` | `207.6×284.8` | 61708 | 0.9417 |
| `compressed_mp4v` | `deepfake` | `203.2×280.3` | 59122 | 0.9410 |
| `lowres_240p_mp4v` | `real` | `73.5×99.1` | 7590 | 0.9325 |
| `lowres_240p_mp4v` | `deepfake` | `72.5×97.6` | 7342 | 0.9305 |
| `combined_severe_video` | `real` | `73.7×99.2` | 7609 | 0.9310 |
| `combined_severe_video` | `deepfake` | `73.2×98.8` | 7517 | 0.9293 |

## 4. Artifacts
- [pca_cross_condition_real_fake.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/pca_cross_condition_real_fake.png)
- [pca_cross_condition_by_pair.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/pca_cross_condition_by_pair.png)
- [modality_contribution_and_vit_cosine.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/modality_contribution_and_vit_cosine.png)
- [fft_feature_shift.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/fft_feature_shift.csv)
- [vit_embedding_shift.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/vit_embedding_shift.csv)
- [per_video_cosine_similarity.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/per_video_cosine_similarity.csv)
- [modality_contribution_shift.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/modality_contribution_shift.csv)
- [face_geometry_comparison.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/face_geometry_comparison.csv)
- [pair_feature_shift_comparison.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/pair_feature_shift_comparison.csv)
- [integrity_and_leakage_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/degradation_feature_shift_analysis/integrity_and_leakage_audit.json)