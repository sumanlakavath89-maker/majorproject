# Stage 8 — Final Validation Summary

## Final Verdict
**`2. PASS WITH LIMITATIONS — Workflows operate but documented limitations remain.`**

---

## 1. Evidence Summary
- **Group Image Workflow (14/14 live API calls HTTP `200`):** Multi-face detection, single-face fallback, zero-face `NO_FACE_DETECTED` handling, bounding boxes, per-face verdicts/scores, and low-res/compressed handling all operate without crashes or schema mismatches across both `legacy` (`8080`) and `mild_70_30` (`8081`).
- **Video Workflow (14/14 live API calls HTTP `200`):** Original, `mp4v`-compressed, `240p` low-res, 8-frame short, and zero-face videos all decode, sample, crop, and return consistent `mean_score`, `vote_ratio`, `per_frame_results[]`, or `NO_FACE_DETECTED` responses.
- **Regression Test Suite (`116 / 116` total tests passing):**
  - `python -m pytest tests/ -v` (sandboxed): **`111 passed, 5 skipped`** (`75.95s`; 5 `TestWebDemoEndpoints` skipped due to sandbox loopback socket restriction).
  - `python -m pytest tests/test_inference.py -k TestWebDemoEndpoints -v` (outside sandbox): **`5 passed`** (`18.80s`).

---

## 2. Documented Limitations
1. **`legacy` (`8080`) False Positives Under Compression/Video:** `legacy` misclassified all 4 genuine `866` videos and 2 compressed faces in `group_03_lowres_compressed.jpg` as `DEEPFAKE` at `tau = 0.50`.
2. **Provisional `mild_70_30` (`8081`) Calibration & Scope:** `mild_70_30` remains an uncalibrated experimental 5-fold ensemble (`is_calibrated = false`); as shown in Stages 2–6, it exhibits `52.25%` real-video FPR on Celeb-DF v2 at `tau = 0.50`.
3. **Browser DevTools Automation:** Live Chrome DOM inspection was unavailable because Chrome remote debugging (`DevToolsActivePort`) was inactive; UI compatibility was verified via live HTTP API tests and `tests/test_mild_70_30_integration.py`.
