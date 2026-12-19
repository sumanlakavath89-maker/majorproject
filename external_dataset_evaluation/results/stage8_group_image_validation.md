# Stage 8 — Group Image Analysis Validation

> **Scope:** Read-only end-to-end validation of `GroupPhotoDeepfakeDetector` (`inference/group_photo_inference.py`) and `/api/predict` (`inference/web_demo.py`) across both live servers: `legacy` (`8080`) and `mild_70_30` (`8081`).

---

## 1. Pipeline Verification
- **Multi-Face Detection & Preprocessing:** YuNet (`MIN_FACE_CONFIDENCE = 0.60`, fallback `0.35`, `MARGIN_RATIO = 0.25`, `224×224` `LANCZOS` RGB crop) via `detect_group_faces()` / `_detect_all_faces()`.
- **Feature Contract:** `158`-d 2D-FFT RPS + `768`-d ViT-B/16 `[CLS]` = `926`-d vector extracted once per face crop via `DeepfakePredictor.predict_face_crop()`.
- **Schema Normalization:** `_format_group_result()` returns consistent `group_mode`, `total_faces`, `faces_analyzed`, `real_count`, `deepfake_count`, `group_verdict`, `annotated_base64`, and `faces[]` (`face_id`, `verdict`, `score`, `box`, `confidence_percent`, `warnings`).

---

## 2. Live API Test Results (`POST /api/predict`, `tau = 0.50`)

| Case | Ground Truth | Mode | HTTP / Status | `group_mode` | `total_faces` | Verdict (`score`) | Per-Face `(verdict, score)` |
|---|---|---|---|---|---:|---|---|
| `group_01_all_real.png` | `ALL_REAL` (2 faces) | `legacy` | `200` / `SUCCESS` | `True` | `2` | `REAL` (`0.0`) | `(REAL, 0.3935)`, `(REAL, 0.4391)` |
| `group_01_all_real.png` | `ALL_REAL` (2 faces) | `mild_70_30` | `200` / `SUCCESS` | `True` | `2` | `REAL` (`0.0`) | `(REAL, 0.0900)`, `(REAL, 0.2564)` |
| `group_02_all_deepfake.png` | `ALL_DEEPFAKE` (2 faces) | `legacy` | `200` / `SUCCESS` | `True` | `2` | `DEEPFAKE` (`0.8368`) | `(DEEPFAKE, 0.8368)`, `(DEEPFAKE, 0.7217)` |
| `group_02_all_deepfake.png` | `ALL_DEEPFAKE` (2 faces) | `mild_70_30` | `200` / `SUCCESS` | `True` | `2` | `DEEPFAKE` (`0.9133`) | `(DEEPFAKE, 0.9133)`, `(DEEPFAKE, 0.9038)` |
| `group_03_mixed_authentic_and_fake.png` | `MIXED` (`R, F, R`) | `legacy` | `200` / `SUCCESS` | `True` | `3` | `DEEPFAKE` (`0.8477`) | `(REAL, 0.3718)`, `(DEEPFAKE, 0.8477)`, `(REAL, 0.4824)` |
| `group_03_mixed_authentic_and_fake.png` | `MIXED` (`R, F, R`) | `mild_70_30` | `200` / `SUCCESS` | `True` | `3` | `DEEPFAKE` (`0.924`) | `(REAL, 0.0960)`, `(DEEPFAKE, 0.9240)`, `(REAL, 0.2739)` |
| `ff_real_866_f0025.png` | `REAL` (1 face) | `legacy` | `200` / `SUCCESS` | `False` | `N/A` | `REAL` (`0.4263`) | Single-face path (`ImageDeepfakeDetector`) |
| `ff_real_866_f0025.png` | `REAL` (1 face) | `mild_70_30` | `200` / `SUCCESS` | `False` | `N/A` | `REAL` (`0.1089`) | Single-face path (`ImageDeepfakeDetector`) |
| `group_05_no_faces.png` | `NO_FACE` (0 faces) | `legacy` | `200` / `NO_FACE_DETECTED` | `False` | `N/A` | `INDETERMINATE` (`0.0`) | `faces=[]` |
| `group_05_no_faces.png` | `NO_FACE` (0 faces) | `mild_70_30` | `200` / `NO_FACE_DETECTED` | `False` | `N/A` | `INDETERMINATE` (`0.0`) | `faces=[]` |
| `group_04_edge_cases_small_and_blurred.png` | `EDGE_CASES` (3 faces) | `legacy` | `200` / `SUCCESS` | `True` | `3` | `DEEPFAKE` (`0.9571`) | `(REAL, 0.4676)`, `(DEEPFAKE, 0.9571)`, `(DEEPFAKE, 0.8737)` |
| `group_04_edge_cases_small_and_blurred.png` | `EDGE_CASES` (3 faces) | `mild_70_30` | `200` / `SUCCESS` | `True` | `3` | `REAL` (`0.0`) | `(REAL, 0.1224)`, `(REAL, 0.4105)`, `(REAL, 0.0806)` |
| `group_03_lowres_compressed.jpg` (50% + q=35) | `MIXED_COMPRESSED` | `legacy` | `200` / `SUCCESS` | `True` | `3` | `DEEPFAKE` (`0.907`) | `(DEEPFAKE, 0.5442)`, `(DEEPFAKE, 0.7768)`, `(DEEPFAKE, 0.9070)` |
| `group_03_lowres_compressed.jpg` (50% + q=35) | `MIXED_COMPRESSED` | `mild_70_30` | `200` / `SUCCESS` | `True` | `3` | `DEEPFAKE` (`0.8932`) | `(REAL, 0.0930)`, `(REAL, 0.3270)`, `(DEEPFAKE, 0.8932)` |

---

## 3. Observations & Limitations
- All 7 group/single/no-face scenarios executed cleanly with HTTP `200`, accurate face counts, bounding boxes, and zero crashes or schema errors.
- **Compression Robustness Difference:** On `group_03_lowres_compressed.jpg`, `legacy` produced 2 false-positive faces (`0.5442`, `0.7768`), whereas `mild_70_30` preserved the exact `[REAL, REAL, DEEPFAKE]` separation.
- **Note:** When a group photo is `ALL_REAL` (`deepfake_count == 0`), top-level `score` reports `max_deepfake_score = 0.0` while per-face scores are available in `faces[]`.
