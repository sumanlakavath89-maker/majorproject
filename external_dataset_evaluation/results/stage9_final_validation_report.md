# Stage 9 — Final Video Validation Report

## Verdict
**`PASS WITH LIMITATIONS`**

---

## 1. Mathematical & Logical Consistency
- Across all `14` audited runs (`7` videos × `2` modes), `VideoDeepfakeDetector.detect_video()` (`inference/video_inference.py`) and `/api/predict` (`inference/web_demo.py`) are **100% mathematically consistent**:
  - `reported_mean_prob` matches `np.mean(frame_scores)` to `< 1e-4`.
  - `reported_prediction` matches `(mean_score >= 0.50 or vote_ratio >= 0.50)` in every case.
  - Zero-face videos cleanly return `NO_FACE_DETECTED` / `INDETERMINATE`.
  - Live `/api/predict` responses match direct `detect_video()` calls across every video and model mode.

---

## 2. Documented Implementation Limitations
1. **Short-Video Frame Deduplication Missing:** For clips with fewer frames than `k_frames` (e.g., `video_short_8frames.mp4`), `np.linspace(start_frame, end_frame, 8, dtype=int)` repeats indices (`6` unique frames sampled `8` times), giving duplicate frames 2× weight in `mean_score` and `vote_ratio`.
2. **No `median` / `trimmed_mean` in Production `VideoDeepfakeDetector`:** Only `mean_score` and `vote_ratio` are computed in `inference/video_inference.py`, whereas `median` and `10% trimmed_mean` are computed in the research evaluation scripts.
3. **Dual OR Rule Sensitivity:** `mean_score >= 0.50 or vote_ratio >= 0.50` can trigger `DEEPFAKE` even when `mean_score < 0.50` if exactly half the frames exceed `0.50`.
4. **Disclaimer Label in `video_inference.py`:** `detect_video()` returns `RESEARCH_PROTOTYPE_DISCLAIMER` rather than `EXPERIMENTAL_MILD_DISCLAIMER` when `model_mode == "mild_70_30"`.
