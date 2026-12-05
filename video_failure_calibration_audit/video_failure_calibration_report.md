# Video Failure & Probability Calibration Audit Report

> **Scope & Rules:** Diagnostic audit of `video_level_robustness_evaluation/` (`N = 20` videos, `640` frames/condition, `5` frozen models). Zero retraining, zero synthetic data, and zero test-label selection.

- **Frame-to-Video Mean Parity:** Recomputed 12,800 frame probabilities match `video_level_predictions.csv` `prob_mean` to `6.89e-08` max abs diff.
- **Aggregation Flips (`tau = 0.50`):** Out of `400` `(model, condition, video)` tuples, `5` changed classification between `mean`, `median`, and `trimmed_mean`.

## 1. Cross-Condition Probability Shift (`mean` Video P(FAKE))
| Model | Condition | REAL Mean P (FPR@0.5) | DEEPFAKE Mean P (FNR@0.5) | FAKE - REAL Gap |
|---|---|---:|---:|---:|
| `mild_70_30` | `original` | 0.249 (10.0%) | 0.466 (40.0%) | +0.216 |
| `mild_70_30` | `compressed_mp4v` | 0.239 (10.0%) | 0.456 (50.0%) | +0.217 |
| `mild_70_30` | `lowres_240p_mp4v` | 0.309 (20.0%) | 0.478 (50.0%) | +0.169 |
| `mild_70_30` | `combined_severe_video` | 0.749 (80.0%) | 0.874 (0.0%) | +0.125 |
| `fft_dom_vit25` | `original` | 0.212 (10.0%) | 0.455 (50.0%) | +0.243 |
| `fft_dom_vit25` | `compressed_mp4v` | 0.205 (10.0%) | 0.452 (50.0%) | +0.247 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | 0.267 (0.0%) | 0.507 (50.0%) | +0.240 |
| `fft_dom_vit25` | `combined_severe_video` | 0.822 (100.0%) | 0.866 (0.0%) | +0.044 |
| `full_60_40` | `original` | 0.301 (10.0%) | 0.422 (60.0%) | +0.121 |
| `full_60_40` | `compressed_mp4v` | 0.297 (10.0%) | 0.422 (70.0%) | +0.125 |
| `full_60_40` | `lowres_240p_mp4v` | 0.416 (50.0%) | 0.519 (40.0%) | +0.103 |
| `full_60_40` | `combined_severe_video` | 0.525 (60.0%) | 0.542 (30.0%) | +0.017 |
| `improved_ln_fusion` | `original` | 0.408 (40.0%) | 0.584 (40.0%) | +0.175 |
| `improved_ln_fusion` | `compressed_mp4v` | 0.416 (40.0%) | 0.586 (40.0%) | +0.170 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | 0.669 (80.0%) | 0.747 (0.0%) | +0.079 |
| `improved_ln_fusion` | `combined_severe_video` | 0.829 (100.0%) | 0.837 (0.0%) | +0.009 |
| `vit_scale_residual` | `original` | 0.270 (10.0%) | 0.502 (50.0%) | +0.231 |
| `vit_scale_residual` | `compressed_mp4v` | 0.268 (10.0%) | 0.486 (60.0%) | +0.218 |
| `vit_scale_residual` | `lowres_240p_mp4v` | 0.826 (100.0%) | 0.886 (0.0%) | +0.060 |
| `vit_scale_residual` | `combined_severe_video` | 0.889 (100.0%) | 0.905 (0.0%) | +0.016 |

## 2. Pair Hotspots: `469_481` (FNR) & `866_878` (FPR) — Frame vs. Video (`fixed_0.50`)
| Model | Condition | `469_481` Frame FNR -> Video FNR (FN Videos) | `866_878` Frame FPR -> Video FPR (FP Videos) |
|---|---|---|---|
| `mild_70_30` | `original` | 100.0% -> 100.0% (`469_481,481_469`) | 62.5% -> 50.0% (`878`) |
| `mild_70_30` | `compressed_mp4v` | 100.0% -> 100.0% (`469_481,481_469`) | 62.5% -> 50.0% (`878`) |
| `mild_70_30` | `lowres_240p_mp4v` | 100.0% -> 100.0% (`469_481,481_469`) | 85.9% -> 100.0% (`866,878`) |
| `mild_70_30` | `combined_severe_video` | 1.6% -> 0.0% (`none`) | 100.0% -> 100.0% (`866,878`) |
| `fft_dom_vit25` | `original` | 92.2% -> 100.0% (`469_481,481_469`) | 31.2% -> 50.0% (`878`) |
| `fft_dom_vit25` | `compressed_mp4v` | 92.2% -> 100.0% (`469_481,481_469`) | 25.0% -> 50.0% (`878`) |
| `fft_dom_vit25` | `lowres_240p_mp4v` | 90.6% -> 100.0% (`469_481,481_469`) | 21.9% -> 0.0% (`none`) |
| `fft_dom_vit25` | `combined_severe_video` | 0.0% -> 0.0% (`none`) | 98.4% -> 100.0% (`866,878`) |
| `full_60_40` | `original` | 100.0% -> 100.0% (`469_481,481_469`) | 48.4% -> 50.0% (`878`) |
| `full_60_40` | `compressed_mp4v` | 100.0% -> 100.0% (`469_481,481_469`) | 46.9% -> 50.0% (`878`) |
| `full_60_40` | `lowres_240p_mp4v` | 100.0% -> 100.0% (`469_481,481_469`) | 76.6% -> 100.0% (`866,878`) |
| `full_60_40` | `combined_severe_video` | 98.4% -> 100.0% (`469_481,481_469`) | 100.0% -> 100.0% (`866,878`) |
| `improved_ln_fusion` | `original` | 57.8% -> 50.0% (`481_469`) | 39.1% -> 50.0% (`878`) |
| `improved_ln_fusion` | `compressed_mp4v` | 59.4% -> 50.0% (`481_469`) | 39.1% -> 50.0% (`878`) |
| `improved_ln_fusion` | `lowres_240p_mp4v` | 18.8% -> 0.0% (`none`) | 98.4% -> 100.0% (`866,878`) |
| `improved_ln_fusion` | `combined_severe_video` | 0.0% -> 0.0% (`none`) | 100.0% -> 100.0% (`866,878`) |
| `vit_scale_residual` | `original` | 64.1% -> 50.0% (`469_481`) | 12.5% -> 0.0% (`none`) |
| `vit_scale_residual` | `compressed_mp4v` | 64.1% -> 50.0% (`469_481`) | 17.2% -> 0.0% (`none`) |
| `vit_scale_residual` | `lowres_240p_mp4v` | 0.0% -> 0.0% (`none`) | 100.0% -> 100.0% (`866,878`) |
| `vit_scale_residual` | `combined_severe_video` | 0.0% -> 0.0% (`none`) | 100.0% -> 100.0% (`866,878`) |

## 3. Threshold Instability Across 5 Folds (`4` Validation Videos / Fold)
| Model | `youden_val` Min–Max (SD) | `shrunk_val` Min–Max (SD) |
|---|---:|---:|
| `mild_70_30` | 0.124–0.630 (0.206) | 0.312–0.565 (0.103) |
| `fft_dom_vit25` | 0.193–0.780 (0.232) | 0.346–0.640 (0.116) |
| `full_60_40` | 0.374–0.498 (0.045) | 0.437–0.499 (0.022) |
| `improved_ln_fusion` | 0.363–0.841 (0.193) | 0.431–0.670 (0.097) |
| `vit_scale_residual` | 0.123–0.907 (0.323) | 0.312–0.704 (0.162) |

## 4. Artifacts
- [probability_shift_by_condition.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/probability_shift_by_condition.png)
- [aggregation_and_pair_audit.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/aggregation_and_pair_audit.png)
- [threshold_instability_across_folds.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/threshold_instability_across_folds.png)
- [frame_level_probabilities.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/frame_level_probabilities.csv)
- [video_frame_distribution_stats.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/video_frame_distribution_stats.csv)
- [video_aggregation_comparison.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/video_aggregation_comparison.csv)
- [per_condition_probability_shift.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/per_condition_probability_shift.csv)
- [pair_error_audit.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/pair_error_audit.csv)
- [threshold_stability_audit.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/threshold_stability_audit.csv)
- [frame_quality_and_position_audit.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/frame_quality_and_position_audit.csv)
- [integrity_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_failure_calibration_audit/integrity_audit.json)