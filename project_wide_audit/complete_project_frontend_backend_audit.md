# Complete Project Frontend & Backend Audit

## 1. Routes & Server Architecture (`inference/web_demo.py`)
- **Server:** `ThreadingHTTPServer` (`web_demo.py#L2783-L2787`) serving HTML/JS/CSS inline (`HTML_TEMPLATE`) + JSON/media APIs.
- **Port Configuration:** `legacy` default on `8080` (`--demo-port`, fallback `8085` on `OSError`); `mild_70_30` tested on `8081` (`--model-mode mild_70_30 --demo-port 8081`).
- **Endpoints:**
  - `GET /` — Serves single-page forensic UI.
  - `GET /api/status` — Reports `status`, `model_mode`, `model_label`, `n_ensemble_folds`, `is_calibrated`, `feature_dimension`, `components`.
  - `GET /api/sample-media?key=...` — Whitelisted via `BENCHMARK_SAMPLES` (`real_image`, `fake_image`, `real_video`, `fake_video`, `group_sample`).
  - `POST /api/predict` — Unified handler for single-image, group-photo (`len(detected_faces) > 1`), and video inference.
  - `POST /api/predict-group` — Dedicated group-photo endpoint (not called by frontend JS, which routes everything through `/api/predict`).

---

## 2. Verified Frontend & Backend Issues
1. **Leaked Temp Uploads (`BUG-001`, High):** `"outputs/demo_uploads" in str(target_file_path)` (`#L2556`, `#L2628`) never matches Windows backslashes (`outputs\demo_uploads\...`), leaving `81` files (`74.53 MB`) on disk.
2. **Concurrent Filename Collision (`BUG-002`, High):** `upload_{os.getpid()}_{raw_fname}` (`#L2491`, `#L2600`) shares the same PID across all `ThreadingHTTPServer` worker threads.
3. **Multipart Binary Trimming (`BUG-003`, Medium):** `file_bytes.rstrip(b"\r\n-")` (`#L2483`, `#L2595`) can corrupt binary files ending in `0x0A`, `0x0D`, or `0x2D`.
4. **Inconsistent Preview & Score Fields:**
   - Group-photo path in `_handle_predict` (`#L2503-L2508`) returns early without calling `_generate_previews()`, and sets `score = max_deepfake_score` (`0.0` when `ALL_REAL`).
   - Video path (`detect_video()`) returns `mean_score` instead of `score`, relying on frontend fallback `data.score !== undefined ? data.score : (data.mean_score || 0.0)` (`#L2164`).
   - Group UI (`renderResults` `#L2216-L2270`) was fixed in commit `bb5c05b` and now safely handles `faces`, `per_face_results`, `NO_FACE_DETECTED`, and `ERROR`.
5. **No Automated Live-Browser DOM Coverage:** `chrome_devtools` MCP could not attach (`DevToolsActivePort` inactive); frontend JS rendering was verified via code inspection and API contract tests rather than live browser DOM assertions.
