# Video-Level Robustness Evaluation Report

> **Methodological & Statistical Limitation:** This evaluation covers **20 genuine FaceForensics++ `c23` videos** (10 real, 10 deepfake) across **5 independent pairs** (4 videos per pair). Each LOPO fold has only **4 validation videos** (2 real, 2 deepfake), which is insufficient for reliable threshold calibration or statistical significance claims. Additionally, `ffmpeg` and `libopenh264` were unavailable in this environment; evaluation video copies used OpenCV's JPEG-independent `mp4v` (MPEG-4 Part 2) encoder at default VBR bitrate.

## 1. Video-Level Performance (`mean` Aggregation, `fixed_0.50` vs `shrunk_val`)
| Model | Condition | Regime | Acc / BalAcc | Prec / Rec / Spec / F1 | ROC-AUC / PR-AUC |
|---|---|---|---:|---|---|
| `mild_70_30` | `original` | `fixed_0.50` | 75.0% / 75.0% | 85.7% / 60.0% / 90.0% / 0.706 | 0.710 / 0.731 |
| `fft_dom_vit25` | `original` | `fixed_0.50` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.790 / 0.841 |
| `full_60_40` | `original` | `fixed_0.50` | 65.0% / 65.0% | 80.0% / 40.0% / 90.0% / 0.533 | 0.720 / 0.775 |
| `improved_ln_fusion` | `original` | `fixed_0.50` | 60.0% / 60.0% | 60.0% / 60.0% / 60.0% / 0.600 | 0.700 / 0.776 |
| `vit_scale_residual` | `original` | `fixed_0.50` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.740 / 0.700 |
| `mild_70_30` | `compressed_mp4v` | `fixed_0.50` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.700 / 0.724 |
| `fft_dom_vit25` | `compressed_mp4v` | `fixed_0.50` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.790 / 0.841 |
| `full_60_40` | `compressed_mp4v` | `fixed_0.50` | 60.0% / 60.0% | 75.0% / 30.0% / 90.0% / 0.429 | 0.730 / 0.781 |
| `improved_ln_fusion` | `compressed_mp4v` | `fixed_0.50` | 60.0% / 60.0% | 60.0% / 60.0% / 60.0% / 0.600 | 0.680 / 0.755 |
| `vit_scale_residual` | `compressed_mp4v` | `fixed_0.50` | 65.0% / 65.0% | 80.0% / 40.0% / 90.0% / 0.533 | 0.760 / 0.714 |
| `mild_70_30` | `lowres_240p_mp4v` | `fixed_0.50` | 65.0% / 65.0% | 71.4% / 50.0% / 80.0% / 0.588 | 0.660 / 0.683 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | `fixed_0.50` | 75.0% / 75.0% | 100.0% / 50.0% / 100.0% / 0.667 | 0.740 / 0.811 |
| `full_60_40` | `lowres_240p_mp4v` | `fixed_0.50` | 55.0% / 55.0% | 54.5% / 60.0% / 50.0% / 0.571 | 0.690 / 0.791 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | `fixed_0.50` | 60.0% / 60.0% | 55.6% / 100.0% / 20.0% / 0.714 | 0.660 / 0.747 |
| `vit_scale_residual` | `lowres_240p_mp4v` | `fixed_0.50` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.600 / 0.581 |
| `mild_70_30` | `combined_severe_video` | `fixed_0.50` | 60.0% / 60.0% | 55.6% / 100.0% / 20.0% / 0.714 | 0.610 / 0.569 |
| `fft_dom_vit25` | `combined_severe_video` | `fixed_0.50` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.720 / 0.701 |
| `full_60_40` | `combined_severe_video` | `fixed_0.50` | 55.0% / 55.0% | 53.8% / 70.0% / 40.0% / 0.609 | 0.570 / 0.678 |
| `improved_ln_fusion` | `combined_severe_video` | `fixed_0.50` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.570 / 0.644 |
| `vit_scale_residual` | `combined_severe_video` | `fixed_0.50` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.530 / 0.545 |
| `mild_70_30` | `original` | `shrunk_val` | 75.0% / 75.0% | 85.7% / 60.0% / 90.0% / 0.706 | 0.710 / 0.731 |
| `fft_dom_vit25` | `original` | `shrunk_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.790 / 0.841 |
| `full_60_40` | `original` | `shrunk_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.720 / 0.775 |
| `improved_ln_fusion` | `original` | `shrunk_val` | 65.0% / 65.0% | 63.6% / 70.0% / 60.0% / 0.667 | 0.700 / 0.776 |
| `vit_scale_residual` | `original` | `shrunk_val` | 60.0% / 60.0% | 66.7% / 40.0% / 80.0% / 0.500 | 0.740 / 0.700 |
| `mild_70_30` | `compressed_mp4v` | `shrunk_val` | 75.0% / 75.0% | 85.7% / 60.0% / 90.0% / 0.706 | 0.700 / 0.724 |
| `fft_dom_vit25` | `compressed_mp4v` | `shrunk_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.790 / 0.841 |
| `full_60_40` | `compressed_mp4v` | `shrunk_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.730 / 0.781 |
| `improved_ln_fusion` | `compressed_mp4v` | `shrunk_val` | 65.0% / 65.0% | 63.6% / 70.0% / 60.0% / 0.667 | 0.680 / 0.755 |
| `vit_scale_residual` | `compressed_mp4v` | `shrunk_val` | 55.0% / 55.0% | 60.0% / 30.0% / 80.0% / 0.400 | 0.760 / 0.714 |
| `mild_70_30` | `lowres_240p_mp4v` | `shrunk_val` | 70.0% / 70.0% | 75.0% / 60.0% / 80.0% / 0.667 | 0.660 / 0.683 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | `shrunk_val` | 75.0% / 75.0% | 100.0% / 50.0% / 100.0% / 0.667 | 0.740 / 0.811 |
| `full_60_40` | `lowres_240p_mp4v` | `shrunk_val` | 55.0% / 55.0% | 53.8% / 70.0% / 40.0% / 0.609 | 0.690 / 0.791 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | `shrunk_val` | 55.0% / 55.0% | 52.6% / 100.0% / 10.0% / 0.690 | 0.660 / 0.747 |
| `vit_scale_residual` | `lowres_240p_mp4v` | `shrunk_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.600 / 0.581 |
| `mild_70_30` | `combined_severe_video` | `shrunk_val` | 55.0% / 55.0% | 52.6% / 100.0% / 10.0% / 0.690 | 0.610 / 0.569 |
| `fft_dom_vit25` | `combined_severe_video` | `shrunk_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.720 / 0.701 |
| `full_60_40` | `combined_severe_video` | `shrunk_val` | 50.0% / 50.0% | 50.0% / 70.0% / 30.0% / 0.583 | 0.570 / 0.678 |
| `improved_ln_fusion` | `combined_severe_video` | `shrunk_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.570 / 0.644 |
| `vit_scale_residual` | `combined_severe_video` | `shrunk_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.530 / 0.545 |
| `mild_70_30` | `original` | `youden_val` | 70.0% / 70.0% | 75.0% / 60.0% / 80.0% / 0.667 | 0.710 / 0.731 |
| `fft_dom_vit25` | `original` | `youden_val` | 60.0% / 60.0% | 75.0% / 30.0% / 90.0% / 0.429 | 0.790 / 0.841 |
| `full_60_40` | `original` | `youden_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.720 / 0.775 |
| `improved_ln_fusion` | `original` | `youden_val` | 60.0% / 60.0% | 58.3% / 70.0% / 50.0% / 0.636 | 0.700 / 0.776 |
| `vit_scale_residual` | `original` | `youden_val` | 55.0% / 55.0% | 57.1% / 40.0% / 70.0% / 0.471 | 0.740 / 0.700 |
| `mild_70_30` | `compressed_mp4v` | `youden_val` | 80.0% / 80.0% | 87.5% / 70.0% / 90.0% / 0.778 | 0.700 / 0.724 |
| `fft_dom_vit25` | `compressed_mp4v` | `youden_val` | 65.0% / 65.0% | 80.0% / 40.0% / 90.0% / 0.533 | 0.790 / 0.841 |
| `full_60_40` | `compressed_mp4v` | `youden_val` | 70.0% / 70.0% | 83.3% / 50.0% / 90.0% / 0.625 | 0.730 / 0.781 |
| `improved_ln_fusion` | `compressed_mp4v` | `youden_val` | 60.0% / 60.0% | 58.3% / 70.0% / 50.0% / 0.636 | 0.680 / 0.755 |
| `vit_scale_residual` | `compressed_mp4v` | `youden_val` | 55.0% / 55.0% | 57.1% / 40.0% / 70.0% / 0.471 | 0.760 / 0.714 |
| `mild_70_30` | `lowres_240p_mp4v` | `youden_val` | 65.0% / 65.0% | 63.6% / 70.0% / 60.0% / 0.667 | 0.660 / 0.683 |
| `fft_dom_vit25` | `lowres_240p_mp4v` | `youden_val` | 75.0% / 75.0% | 85.7% / 60.0% / 90.0% / 0.706 | 0.740 / 0.811 |
| `full_60_40` | `lowres_240p_mp4v` | `youden_val` | 55.0% / 55.0% | 53.8% / 70.0% / 40.0% / 0.609 | 0.690 / 0.791 |
| `improved_ln_fusion` | `lowres_240p_mp4v` | `youden_val` | 60.0% / 60.0% | 55.6% / 100.0% / 20.0% / 0.714 | 0.660 / 0.747 |
| `vit_scale_residual` | `lowres_240p_mp4v` | `youden_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.600 / 0.581 |
| `mild_70_30` | `combined_severe_video` | `youden_val` | 55.0% / 55.0% | 52.6% / 100.0% / 10.0% / 0.690 | 0.610 / 0.569 |
| `fft_dom_vit25` | `combined_severe_video` | `youden_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.720 / 0.701 |
| `full_60_40` | `combined_severe_video` | `youden_val` | 50.0% / 50.0% | 50.0% / 70.0% / 30.0% / 0.583 | 0.570 / 0.678 |
| `improved_ln_fusion` | `combined_severe_video` | `youden_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.570 / 0.644 |
| `vit_scale_residual` | `combined_severe_video` | `youden_val` | 50.0% / 50.0% | 50.0% / 100.0% / 0.0% / 0.667 | 0.530 / 0.545 |

## 2. Aggregation Comparison (`original`, `fixed_0.50`)
| Model | Mean BalAcc (AUC) | Median BalAcc (AUC) | Trimmed Mean BalAcc (AUC) |
|---|---:|---:|---:|
| `mild_70_30` | 75.0% (0.710) | 75.0% (0.710) | 75.0% (0.710) |
| `fft_dom_vit25` | 70.0% (0.790) | 70.0% (0.810) | 70.0% (0.790) |
| `full_60_40` | 65.0% (0.720) | 60.0% (0.720) | 65.0% (0.720) |
| `improved_ln_fusion` | 60.0% (0.700) | 60.0% (0.710) | 60.0% (0.700) |
| `vit_scale_residual` | 70.0% (0.740) | 70.0% (0.760) | 70.0% (0.750) |

## 3. What Is and Is Not Demonstrated
- **Demonstrated:** End-to-end execution of the frozen YuNet + FFT + ViT + MLP pipeline on actual H.264 `c23` videos and MPEG-4 (`mp4v`) degraded/downscaled video copies across 5 LOPO pairs without retraining or leakage.
- **Not Demonstrated:** Broad video-level generalization or production robustness—$N = 20$ videos ($G = 5$ pairs, `Deepfakes` `c23` only, 4 validation videos/fold) is far too small for reliable threshold tuning or statistical significance, and `mp4v` default VBR does not test low-bitrate H.264/H.265 CRF sweeps.

## 4. Artifacts
- [video_condition_robustness.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/video_condition_robustness.png)
- [video_vs_frame_comparison.png](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/video_vs_frame_comparison.png)
- [video_level_predictions.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/video_level_predictions.csv)
- [video_condition_metrics.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/video_condition_metrics.csv)
- [video_per_pair_metrics.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/video_per_pair_metrics.csv)
- [frame_extraction_and_video_audit.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/frame_extraction_and_video_audit.csv)
- [compression_settings_and_mapping.csv](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/compression_settings_and_mapping.csv)
- [integrity_and_leakage_audit.json](file:///C:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/video_level_robustness_evaluation/integrity_and_leakage_audit.json)