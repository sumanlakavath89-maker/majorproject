# Cross-Condition Feature Normalization Report

> **Methodological & Sample-Size Disclosure:** Because per-image FFT z-normalization, `RobustScaler`, bin-variance normalization, and ViT PCA whitening alter the input feature distribution, they are mathematically incompatible with frozen `mild_70_30` and `fft_dom_vit25` weights. Accordingly, each new normalization config was trained in isolation on the exact `mild_70_30` 5-fold LOPO training pool (`train-fold` scalers/PCA only) and compared against the untouched frozen baselines. With only **$G = 5$ pairs ($N = 20$ videos, `Deepfakes` `c23` only)**, all results are exploratory.

## 1. Video-Level Performance & REAL-Video Probability Shift (`tau = 0.50`)
| Model | Condition | BalAcc | Prec / Rec / Spec | REAL FPR / FAKE FNR | ΔP_real vs Orig | Video ROC / PR AUC | Frame ROC-AUC |
|---|---|---:|---|---|---|---|---|
| `mild_70_30` | `original` | 75.0% | 85.7% / 60.0% / 90.0% | 10.0% / 40.0% | +0.000 | 0.710 / 0.731 | 0.681 |
| `fft_dom_vit25` | `original` | 70.0% | 83.3% / 50.0% / 90.0% | 10.0% / 50.0% | +0.000 | 0.790 / 0.841 | 0.754 |
| `fft_znorm_vit_l2std` | `original` | 55.0% | 66.7% / 20.0% / 90.0% | 10.0% / 80.0% | +0.000 | 0.720 / 0.751 | 0.684 |
| `fft_znorm_vit25` | `original` | 70.0% | 83.3% / 50.0% / 90.0% | 10.0% / 50.0% | +0.000 | 0.790 / 0.841 | 0.754 |
| `fft_robust_vit_robust` | `original` | 55.0% | 60.0% / 30.0% / 80.0% | 20.0% / 70.0% | +0.000 | 0.710 / 0.726 | 0.698 |
| `fft_binvar_vit_l2std` | `original` | 55.0% | 57.1% / 40.0% / 70.0% | 30.0% / 60.0% | +0.000 | 0.680 / 0.683 | 0.695 |
| `fft_l2std_vit_whiten` | `original` | 65.0% | 66.7% / 60.0% / 70.0% | 30.0% / 40.0% | +0.000 | 0.680 / 0.680 | 0.658 |
| `fft_znorm_vit_whiten25` | `original` | 60.0% | 58.3% / 70.0% / 50.0% | 50.0% / 30.0% | +0.000 | 0.640 / 0.662 | 0.618 |
| `mild_70_30` | `compressed_mp4v` | 70.0% | 83.3% / 50.0% / 90.0% | 10.0% / 50.0% | -0.010 | 0.700 / 0.724 | 0.683 |
| `fft_dom_vit25` | `compressed_mp4v` | 70.0% | 83.3% / 50.0% / 90.0% | 10.0% / 50.0% | -0.007 | 0.790 / 0.841 | 0.759 |
| `fft_znorm_vit_l2std` | `compressed_mp4v` | 55.0% | 66.7% / 20.0% / 90.0% | 10.0% / 80.0% | -0.007 | 0.730 / 0.740 | 0.680 |
| `fft_znorm_vit25` | `compressed_mp4v` | 70.0% | 83.3% / 50.0% / 90.0% | 10.0% / 50.0% | -0.007 | 0.790 / 0.841 | 0.759 |
| `fft_robust_vit_robust` | `compressed_mp4v` | 55.0% | 60.0% / 30.0% / 80.0% | 20.0% / 70.0% | -0.008 | 0.700 / 0.717 | 0.697 |
| `fft_binvar_vit_l2std` | `compressed_mp4v` | 60.0% | 66.7% / 40.0% / 80.0% | 20.0% / 60.0% | -0.006 | 0.690 / 0.692 | 0.706 |
| `fft_l2std_vit_whiten` | `compressed_mp4v` | 65.0% | 66.7% / 60.0% / 70.0% | 30.0% / 40.0% | +0.005 | 0.670 / 0.665 | 0.656 |
| `fft_znorm_vit_whiten25` | `compressed_mp4v` | 65.0% | 61.5% / 80.0% / 50.0% | 50.0% / 20.0% | +0.001 | 0.650 / 0.667 | 0.627 |
| `mild_70_30` | `lowres_240p_mp4v` | 65.0% | 71.4% / 50.0% / 80.0% | 20.0% / 50.0% | +0.060 | 0.660 / 0.683 | 0.637 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | 75.0% | 100.0% / 50.0% / 100.0% | 0.0% / 50.0% | +0.055 | 0.740 / 0.811 | 0.738 |
| `fft_znorm_vit_l2std` | `lowres_240p_mp4v` | 65.0% | 80.0% / 40.0% / 90.0% | 10.0% / 60.0% | +0.026 | 0.620 / 0.688 | 0.639 |
| `fft_znorm_vit25` | `lowres_240p_mp4v` | 75.0% | 100.0% / 50.0% / 100.0% | 0.0% / 50.0% | +0.055 | 0.740 / 0.811 | 0.738 |
| `fft_robust_vit_robust` | `lowres_240p_mp4v` | 65.0% | 71.4% / 50.0% / 80.0% | 20.0% / 50.0% | +0.055 | 0.670 / 0.667 | 0.656 |
| `fft_binvar_vit_l2std` | `lowres_240p_mp4v` | 65.0% | 66.7% / 60.0% / 70.0% | 30.0% / 40.0% | +0.063 | 0.700 / 0.685 | 0.674 |
| `fft_l2std_vit_whiten` | `lowres_240p_mp4v` | 65.0% | 61.5% / 80.0% / 50.0% | 50.0% / 20.0% | +0.061 | 0.690 / 0.685 | 0.642 |
| `fft_znorm_vit_whiten25` | `lowres_240p_mp4v` | 55.0% | 53.3% / 80.0% / 30.0% | 70.0% / 20.0% | +0.068 | 0.630 / 0.713 | 0.625 |
| `mild_70_30` | `combined_severe_video` | 60.0% | 55.6% / 100.0% / 20.0% | 80.0% / 0.0% | +0.499 | 0.610 / 0.569 | 0.617 |
| `fft_dom_vit25` | `combined_severe_video` | 50.0% | 50.0% / 100.0% / 0.0% | 100.0% / 0.0% | +0.610 | 0.720 / 0.701 | 0.647 |
| `fft_znorm_vit_l2std` | `combined_severe_video` | 50.0% | 50.0% / 90.0% / 10.0% | 90.0% / 10.0% | +0.429 | 0.530 / 0.606 | 0.562 |
| `fft_znorm_vit25` | `combined_severe_video` | 50.0% | 50.0% / 100.0% / 0.0% | 100.0% / 0.0% | +0.610 | 0.720 / 0.701 | 0.647 |
| `fft_robust_vit_robust` | `combined_severe_video` | 50.0% | 50.0% / 90.0% / 10.0% | 90.0% / 10.0% | +0.416 | 0.590 / 0.635 | 0.577 |
| `fft_binvar_vit_l2std` | `combined_severe_video` | 45.0% | 47.1% / 80.0% / 10.0% | 90.0% / 20.0% | +0.355 | 0.600 / 0.634 | 0.574 |
| `fft_l2std_vit_whiten` | `combined_severe_video` | 55.0% | 52.9% / 90.0% / 20.0% | 80.0% / 10.0% | +0.256 | 0.580 / 0.559 | 0.587 |
| `fft_znorm_vit_whiten25` | `combined_severe_video` | 55.0% | 53.8% / 70.0% / 40.0% | 60.0% / 30.0% | +0.104 | 0.520 / 0.594 | 0.535 |

## 2. Artifacts
- [feature_stability_plots.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/feature_stability_plots.png)
- [probability_calibration_and_tradeoffs.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/probability_calibration_and_tradeoffs.png)
- [feature_stability_comparison.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/feature_stability_comparison.csv)
- [normalization_comparison_video_metrics.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/normalization_comparison_video_metrics.csv)
- [normalization_comparison_frame_metrics.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/normalization_comparison_frame_metrics.csv)
- [per_pair_normalization_metrics.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/per_pair_normalization_metrics.csv)
- [integrity_and_leakage_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/cross_condition_feature_normalization/integrity_and_leakage_audit.json)