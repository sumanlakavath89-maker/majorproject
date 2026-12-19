# Complete Project Test Coverage Audit

## 1. Automated Test Suite Results (`tests/`)
Verified in Stage 8 (`pytest`, zero code edits since):
- **`python -m pytest tests/ -v` (sandboxed):** **`111 passed, 5 skipped`** (`75.95s`).
  - `tests/test_external_evaluation.py`: `9 passed`
  - `tests/test_fourier.py`: `45 passed`
  - `tests/test_fusion.py`: `13 passed`
  - `tests/test_vit.py`: `18 passed`
  - `tests/test_mild_70_30_integration.py`: `8 passed`
  - `tests/test_inference.py`: `18 passed, 5 skipped` (`TestWebDemoEndpoints` skipped due to sandbox loopback socket restriction)
- **`python -m pytest tests/test_inference.py -k TestWebDemoEndpoints -v` (outside sandbox):** **`5 passed`** (`18.80s`).
- **Combined Total:** **`116 passed, 0 failed`** when run with loopback socket access.

---

## 2. Coverage Gaps & Misleading / Outdated Tests
1. **Unused Duplicate Module Tested (`BUG-005`):** `tests/test_inference.py#L43` imports `GroupPhotoDeepfakeDetector` from `inference/group_inference.py` (which the app does **not** use), rather than `inference/group_photo_inference.py` (covered by `test_mild_70_30_integration.py`).
2. **Untested Root Scripts:** `test_group_detection.py` and `test_yunet_small.py` in repo root are standalone manual scripts outside `tests/` and are not executed by `pytest`.
3. **Missing Automated Coverage For:**
   - Concurrent multipart uploads to `web_demo.py` (`BUG-002` filename race condition).
   - Temp-file cleanup verification in `outputs/demo_uploads/` (`BUG-001` leaked `81` files undetected by tests).
   - Live browser DOM/JS execution (no Playwright/Selenium/DevTools DOM test; JS `renderResults()` was only verified by static inspection and API contract tests).
   - Short-video (`< 8` frames) duplicate-index check in `VideoDeepfakeDetector` (`BUG-004`).
   - Corrupted/truncated `.mp4` upload handling and malformed `Content-Length` HTTP `400` handling (`BUG-008`).
