# Stage 8 — Model & API Consistency Report

---

## 1. Live Server Configurations (`/api/status`)

| Endpoint | Model Mode | `model_label` | Architecture & Checkpoint | Scaler / Normalization | `n_ensemble_folds` | `feature_dimension` |
|---|---|---|---|---|---:|---:|
| `http://127.0.0.1:8080` | `legacy` (default) | `Legacy Phase 4 Fusion (best_checkpoint.pt)` | `MultimodalFusionClassifier` (`outputs/fusion/checkpoints/best_checkpoint.pt`) | `outputs/fusion/checkpoints/scaler.pkl` (`StandardScaler`) | `1` | `926` (`158` FFT + `768` ViT) |
| `http://127.0.0.1:8081` | `mild_70_30` (experimental) | `Provisional 5-Fold LOPO Ensemble — Experimental` | `BalancedLayerNormFusionMLP` (`clean_degradation_balanced_evaluation/folds/mild_70_30/fold_{1..5}/checkpoints/model.pt`) | Per-fold `scalers.pkl` + `normalize_sample_modalities()` | `5` | `926` (`158` FFT + `768` ViT) |

---

## 2. Preprocessing & Response-Schema Consistency
- **Single-Image, Group-Image & Video Parity:** All three detectors (`ImageDeepfakeDetector`, `GroupPhotoDeepfakeDetector`, `VideoDeepfakeDetector`) resize crops to `224×224` `LANCZOS` RGB (`MARGIN_RATIO = 0.25`) and call `DeepfakePredictor.predict_face_crop()`, guaranteeing identical `926`-d feature extraction (`compute_2d_fft` + `compute_radial_power_spectrum(158)` + `ViTFeatureExtractor`) and identical `tau = 0.50` / `is_calibrated = False` semantics.
- **Backend Logs:** Both `task-1766.log` (`8080`) and `task-1767.log` (`8081`) recorded zero Python exceptions or tracebacks across all 28 live HTTP requests.
