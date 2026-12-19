# Stage 8 — Video Analysis Validation

> **Scope:** Read-only end-to-end validation of `VideoDeepfakeDetector` (`inference/video_inference.py`) via `/api/predict` on both live servers: `legacy` (`8080`) and `mild_70_30` (`8081`).

---

## 1. Pipeline Verification
- **Sampling & Preprocessing:** `VideoDeepfakeDetector` samples `8` frames uniformly by default, detects faces via YuNet (`0.75`, `MARGIN_RATIO = 0.25`), resizes to `224×224` `LANCZOS` RGB, and extracts `926`-d FFT+ViT features via `DeepfakePredictor.predict_face_crop()`.
- **Aggregation:** Reports `mean_score` and `vote_ratio` across all valid detected frames, plus `per_frame_results[]` with frame thumbnails.
- **Zero-Face Handling:** Returns `status = "NO_FACE_DETECTED"`, `prediction = "INDETERMINATE"`, `per_frame_results = []`.

---

## 2. Live API Test Results (`POST /api/predict`, `tau = 0.50`)

| Case | Ground Truth | Mode | HTTP / Status | Prediction | `mean_score` | `vote_ratio` | Frames Processed |
|---|---|---|---|---|---:|---:|---:|
| `866.mp4` | `REAL` (FF++ `c23`) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` *(FP)* | `0.5711` | `0.875` | `8` |
| `866.mp4` | `REAL` (FF++ `c23`) | `mild_70_30` | `200` / `SUCCESS` | `REAL` | `0.1490` | `0.000` | `8` |
| `866_878.mp4` | `DEEPFAKE` (FF++ `c23`) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` | `0.6690` | `1.000` | `8` |
| `866_878.mp4` | `DEEPFAKE` (FF++ `c23`) | `mild_70_30` | `200` / `SUCCESS` | `DEEPFAKE` | `0.7910` | `1.000` | `8` |
| `compressed_mp4v/866.mp4` | `REAL` (`mp4v`) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` *(FP)* | `0.5830` | `0.875` | `8` |
| `compressed_mp4v/866.mp4` | `REAL` (`mp4v`) | `mild_70_30` | `200` / `SUCCESS` | `REAL` | `0.1109` | `0.000` | `8` |
| `compressed_mp4v/866_878.mp4` | `DEEPFAKE` (`mp4v`) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` | `0.6843` | `1.000` | `8` |
| `compressed_mp4v/866_878.mp4` | `DEEPFAKE` (`mp4v`) | `mild_70_30` | `200` / `SUCCESS` | `DEEPFAKE` | `0.7739` | `1.000` | `8` |
| `lowres_240p_mp4v/866.mp4` | `REAL` (`240p`) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` *(FP)* | `0.8796` | `1.000` | `8` |
| `lowres_240p_mp4v/866.mp4` | `REAL` (`240p`) | `mild_70_30` | `200` / `SUCCESS` | `REAL` | `0.3502` | `0.250` | `8` |
| `video_no_faces.mp4` (16 frames) | `NO_FACE` | `legacy` | `200` / `NO_FACE_DETECTED` | `INDETERMINATE` | `None` | `None` | `0` |
| `video_no_faces.mp4` (16 frames) | `NO_FACE` | `mild_70_30` | `200` / `NO_FACE_DETECTED` | `INDETERMINATE` | `None` | `None` | `0` |
| `video_short_8frames.mp4` (8 frames) | `REAL` (short clip) | `legacy` | `200` / `SUCCESS` | `DEEPFAKE` *(FP)* | `0.5751` | `1.000` | `8` |
| `video_short_8frames.mp4` (8 frames) | `REAL` (short clip) | `mild_70_30` | `200` / `SUCCESS` | `REAL` | `0.1631` | `0.000` | `8` |

---

## 3. Observations & Limitations
- **Runtime Stability:** All 14 video requests decoded, sampled, cropped, and returned HTTP `200` with zero crashes or memory errors.
- **Model Accuracy Difference:** `legacy` (`8080`) misclassified all 4 genuine `866` videos (original, `mp4v`, `240p`, short) as `DEEPFAKE` (`mean = 0.571–0.880`), whereas `mild_70_30` (`8081`) classified all 4 genuine videos as `REAL` (`0.111–0.350`) and both fake videos as `DEEPFAKE` (`0.774–0.791`). *(Note: `866_878` is one of the 5 FF++ pairs present in 3 of the 5 `mild_70_30` ensemble folds, so this validates runtime consistency rather than unseen generalization.)*
- **API Field Note:** Video `/api/predict` responses populate `mean_score` and `vote_ratio`, while `score` and `median_score` are `None` (the frontend falls back to `data.mean_score`).
