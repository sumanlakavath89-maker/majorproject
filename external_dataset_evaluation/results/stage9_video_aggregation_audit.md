# Stage 9 — Video-Level Prediction & Aggregation Audit

> **Scope:** Strictly read-only audit of `VideoDeepfakeDetector.detect_video()` (`inference/video_inference.py`) and `/api/predict` (`inference/web_demo.py`) across `legacy` and `mild_70_30` modes.

---

## 1. Implementation Trace (`inference/video_inference.py`)
1. **Frame Sampling (`#L223-L228`):**
   - Computes `start_frame = max(1, int(total_frames * 0.05))` and `end_frame = min(total_frames - 2, int(total_frames * 0.95))`.
   - If `start_frame >= end_frame` (e.g., `<= 3` frames), falls back to `[total_frames // 2]`. Otherwise uses `np.linspace(start_frame, end_frame, k_frames, dtype=int)` (`k_frames = 8` default).
   - **Short-Video Duplicate-Sampling Limitation:** On an 8-frame video (`video_short_8frames.mp4`), `np.linspace(1, 6, 8, dtype=int)` produces `[1, 1, 2, 3, 3, 4, 5, 6]` (`6` unique indices sampled `8` times), double-counting frames `1` and `3` in `mean_score` and `vote_ratio`.
2. **Face Detection & Failed Frames (`#L230-L251`):**
   - Runs YuNet (`0.75`, `MARGIN_RATIO = 0.25`) on sampled frames; frames without valid faces are skipped (not padded). If `0` faces are detected across all sampled frames, returns `status = "NO_FACE_DETECTED"`, `prediction = "INDETERMINATE"`, `frames_with_faces = 0`.
3. **Aggregation & Decision Rule (`#L285-L293`):**
   - Computes `mean_score = float(np.mean(scores))`, `vote_ratio = vote_count / len(predictions)`, and `max_score = float(np.max(scores))`.
   - **Note:** `median` and `trimmed_mean` are implemented in the research `run_video_level_robustness.py` pipeline, **not** in `VideoDeepfakeDetector` (`aggregation_method = "mean_score_and_majority_vote"`).
   - **Decision Rule:** `final_prediction = "DEEPFAKE" if (mean_score >= 0.50 or vote_ratio >= 0.50) else "REAL"`.
4. **Confidence Score & API Consistency:**
   - `mean_score` is explicitly documented as uncalibrated (`is_calibrated = False`).
   - `web_demo.py#L2492-L2495` calls `detect_video()` directly; all 14 live API responses matched `detect_video()` outputs exactly (`matches_live_api = True`).
   - Minor note: `video_inference.py` still hardcodes `RESEARCH_PROTOTYPE_DISCLAIMER` even when `predictor.model_mode == "mild_70_30"`.

---

## 2. Verified Test Matrix (`stage9_frame_probability_analysis.csv`)

| Mode | Case | Sampled / Unique / Faces | Reported `mean_score` | Computed `median` | `vote_ratio` | Verdict | Math & API Match |
|---|---|---|---:|---:|---:|---|---|
| `legacy` | `orig_real_866` | `8 / 8 / 8` | `0.5711` | `0.5812` | `0.875` | `DEEPFAKE` *(FP)* | `True / True` |
| `legacy` | `comp_real_866` | `8 / 8 / 8` | `0.5830` | `0.5815` | `0.875` | `DEEPFAKE` *(FP)* | `True / True` |
| `legacy` | `lowres_240p_real_866` | `8 / 8 / 8` | `0.8796` | `0.8902` | `1.000` | `DEEPFAKE` *(FP)* | `True / True` |
| `legacy` | `orig_fake_866_878` | `8 / 8 / 8` | `0.6690` | `0.6689` | `1.000` | `DEEPFAKE` | `True / True` |
| `legacy` | `comp_fake_866_878` | `8 / 8 / 8` | `0.6843` | `0.6900` | `1.000` | `DEEPFAKE` | `True / True` |
| `legacy` | `video_short_8frames` | `8 / 6 / 8` | `0.5751` | `0.5795` | `1.000` | `DEEPFAKE` *(FP)* | `True / True` |
| `legacy` | `video_no_faces` | `8 / 0 / 0` | `NaN` | `NaN` | `NaN` | `INDETERMINATE` | `True / True` |
| `mild_70_30` | `orig_real_866` | `8 / 8 / 8` | `0.1490` | `0.1613` | `0.000` | `REAL` | `True / True` |
| `mild_70_30` | `comp_real_866` | `8 / 8 / 8` | `0.1109` | `0.0918` | `0.000` | `REAL` | `True / True` |
| `mild_70_30` | `lowres_240p_real_866` | `8 / 8 / 8` | `0.3502` | `0.3302` | `0.250` | `REAL` | `True / True` |
| `mild_70_30` | `orig_fake_866_878` | `8 / 8 / 8` | `0.7910` | `0.7771` | `1.000` | `DEEPFAKE` | `True / True` |
| `mild_70_30` | `comp_fake_866_878` | `8 / 8 / 8` | `0.7739` | `0.7767` | `1.000` | `DEEPFAKE` | `True / True` |
| `mild_70_30` | `video_short_8frames` | `8 / 6 / 8` | `0.1631` | `0.1445` | `0.000` | `REAL` | `True / True` |
| `mild_70_30` | `video_no_faces` | `8 / 0 / 0` | `NaN` | `NaN` | `NaN` | `INDETERMINATE` | `True / True` |
