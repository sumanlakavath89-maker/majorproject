# Complete Project Architecture & Module Inventory

## 1. System Architecture Diagram

```mermaid
flowchart TD
    A["Input Media (Image / Group Photo / Video)"] --> B["YuNet Face Detector (face_detection_yunet.onnx)"]
    B --> C["25% Margin Crop + 224x224 LANCZOS RGB"]
    C --> D["2D FFT Radial Log-Power (158-d) [fourier/]"]
    C --> E["Frozen ViT-B/16 [CLS] Token (768-d) [vit/]"]
    D --> F["926-d Fused Feature Vector"]
    E --> F
    F --> G{"Model Mode [inference/predictor.py]"}
    G -- "legacy (default)" --> H["StandardScaler + MultimodalFusionClassifier (best_checkpoint.pt)"]
    G -- "mild_70_30 (opt-in)" --> I["normalize_sample_modalities + 5-Fold BalancedLayerNormFusionMLP Ensemble"]
    H --> J["Score & Verdict (tau = 0.50)"]
    I --> J
    J --> K["CLI [main.py] & Web Lab [inference/web_demo.py]"]
```

---

## 2. Core Python Module Inventory

| Package / Area | Key Files | Responsibility | Status |
|---|---|---|---|
| **Entry Point** | `main.py` | CLI for Phases 1–5 & `--demo`, `--model-mode {legacy,mild_70_30}` | Active |
| **Preprocessing** | `preprocessing/{video_dataset.py,preprocess_images.py,split_dataset.py,dataset_statistics.py}` | FF++ `c23` frame extraction (`0.80` YuNet), 224×224 crops, `manifest.json` | Active (Phase 1) |
| **Fourier Branch** | `fourier/{fft_analysis.py,radial_spectrum.py,fft_pipeline.py,fft_visualization.py}` | 2D FFT, radial power spectrum (`158` bins), log-power | Active |
| **ViT Branch** | `vit/{vit_extractor.py,vit_pipeline.py,vit_storage.py,vit_visualization.py}` | Frozen `ViT-B/16` (`IMAGENET1K_V1`), `768`-d `[CLS]` extraction | Active |
| **Fusion & Training** | `fusion/{dataset.py,model.py,trainer.py,evaluator.py,pipeline.py}` | Phase 4 `MultimodalFusionClassifier`, `verify_split_leakage()` | Active (`legacy`) |
| **Inference & Web** | `inference/{predictor.py,image_inference.py,group_photo_inference.py,video_inference.py,web_demo.py}` | `DeepfakePredictor`, single/group/video detectors, `ThreadingHTTPServer` UI | Active |
| **Duplicate Inference** | `inference/group_inference.py` | Legacy duplicate `GroupPhotoDeepfakeDetector` (`0.55` threshold, old schema) | **Duplicate** (used only by `test_inference.py` & `test_group_detection.py`) |
| **LOPO & Research** | `independent_pair_evaluation/`, `improved_lopo_evaluation/`, `clean_degradation_balanced_evaluation/`, `degradation_aware_evaluation/`, `vit_debiasing_fusion_experiment/`, `video_level_robustness_evaluation/`, `threshold_stability_evaluation/`, `video_failure_calibration_audit/`, `degradation_feature_shift_analysis/`, `cross_condition_feature_normalization/`, `identity_quality_bias_experiment/`, `pair_failure_analysis/`, `fft_dom_vit25_validation/` | 5-fold LOPO training, 8-condition degradations, debiasing, video robustness, calibration & shift audits | Historical Research |
| **Early / Ad-Hoc** | `ablation_study/`, `robustness_experiment/` | Early ablation & robustness experiments | Superseded by LOPO suite |
| **External Eval** | `external_dataset_evaluation/{dataset_adapters.py,extract_external_features.py,run_external_evaluation.py,visualize_external_results.py}` | Celeb-DF v2, DFDC, DeeperForensics-1.0 frozen evaluation | Active (Stages 1–9) |
| **Tests** | `tests/{test_fourier.py,test_vit.py,test_fusion.py,test_inference.py,test_mild_70_30_integration.py,test_external_evaluation.py}` | Automated unit & integration tests (`116` cases) | Active |
| **Root Scripts** | `check_test_scores.py`, `create_group_test_samples.py`, `generate_project_pdfs.py`, `test_group_detection.py`, `test_yunet_small.py` | One-off utilities / old manual tests | Outdated / Hardcoded paths |

---

## 3. Dependencies (`requirements.txt`)
Core dependencies: `opencv-python>=4.8.0`, `numpy>=1.24.0`, `pillow>=10.0.0`, `pandas>=2.0.0`, `scikit-learn>=1.3.0`, `matplotlib>=3.7.0`, `tqdm>=4.66.0`, `scipy>=1.10.0`, `torch>=2.0.0`, `torchvision>=0.15.0`. Tested on Python `3.14.6` (Windows).
