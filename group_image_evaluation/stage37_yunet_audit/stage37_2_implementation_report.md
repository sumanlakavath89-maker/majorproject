# Stage 37.2 — Controlled Mixed-Scale YuNet Implementation Report

**Status:** COMPLETE — All Regression & Live HTTP Tests Passed (No Checkpoints, Scalers, Features, Datasets, or `MIN_FACE_DIM = 20` Modified; Not Committed/Pushed)

---

## 1. Modified & Added File Inventory

| File | Change Type | Exact Scope |
|---|---|---|
| `DeepfakeDetection/inference/group_photo_inference.py` | Modified | Added `MIXED_SCALE_THRESHOLD = 0.50`, `MIXED_SCALE_NMS_IOU = 0.35`, `_extract_face_records()`, `_compute_iou()`, `_merge_detections_nms()`, and updated `_detect_all_faces()` to run native `0.60` + `0.50` + IoU NMS `0.35` with `FALLBACK_THRESHOLD = 0.45` exclusively on empty combined results. Preserved `MIN_FACE_DIM = 20`. |
| `DeepfakeDetection/tests/test_stage37_mixed_scale_yunet.py` | Created | Added 6 focused regression tests covering constants, NMS deduplication, mixed-scale large+small recovery, small-face-only crop, zero-face controls, and empty-only fallback. |
| `DeepfakeDetection/group_image_evaluation/stage37_yunet_audit/stage37_2_implementation_report.md` | Created | This implementation, benchmark, and test report. |

**Untouched by design:** `inference/group_inference.py`, `MIN_FACE_DIM = 20`, all model checkpoints, scalers, FFT/ViT features, datasets, GT manifests, and Stage 34 frozen evidence.

---

## 2. Implementation Summary (`inference/group_photo_inference.py`)

1. **Primary Pass (`0.60`):** Preserved `cv2.FaceDetectorYN_create(..., score_threshold=self.min_face_confidence)` (`0.60`).
2. **Secondary Mixed-Scale Pass (`0.50`):** When `self.min_face_confidence > MIXED_SCALE_THRESHOLD` (`0.50`), runs a second native-resolution `detector.detect(img_bgr)` pass at `0.50` **even when primary detections already exist**.
3. **IoU-Based NMS (`0.35`):** `_merge_detections_nms()` sorts combined detections by `(confidence, is_primary)` descending and suppresses overlapping duplicates with `IoU >= 0.35`.
4. **Empty-Only Fallback (`0.45`):** `FALLBACK_THRESHOLD = 0.45` runs **exclusively** when `not face_records` (both `0.60` and `0.50` passes returned empty).
5. **Crop Filter Preserved:** `MIN_FACE_DIM = 20` in `_crop_face()` was left unchanged.

---

## 3. Before / After Detection Benchmark (`127` Manifest Images)

### A. Natural Group Photographs (`12` images, `292` YuNet-`0.50`-assisted GT faces, with `MIN_FACE_DIM = 20`)

| Size Bucket | GT | Stage 37 Before (TP / Recall) | Stage 37.2 After (TP / Recall) | Stage 37.2 Raw `_detect_all_faces()` (before `MIN_FACE_DIM=20`) |
|---|---:|---|---|---|
| `8–16px` | 46 | `6` (`0.1304`) | **`7` (`0.1522`)** | `46 / 46` (`1.0000`) |
| `17–24px` | 45 | `43` (`0.9556`) | **`45 / 45` (`1.0000`)** | `45 / 45` (`1.0000`) |
| `25–32px` | 96 | `94` (`0.9792`) | **`96 / 96` (`1.0000`)** | `96 / 96` (`1.0000`) |
| `33–48px` | 89 | `87` (`0.9775`) | **`89 / 89` (`1.0000`)** | `89 / 89` (`1.0000`) |
| `>48px` | 16 | `16` (`1.0000`) | **`16 / 16` (`1.0000`)** | `16 / 16` (`1.0000`) |
| **Total** | **292** | `246` (`0.8425`), `FP = 0` | **`253` (`0.8664`), `FP = 0`, `Prec = 1.0000`** | `292 / 292` (`1.0000`), `FP = 0` |

- Every single missed face in the `17–24px`, `25–32px`, and `33–48px` buckets (`6` faces across `nat_group_01, 03, 05, 08`) plus `1` additional `8–16px` face (`>= 20px` padded) was recovered, raising recall on `>= 17px` natural faces to **`246 / 246` (`100%`)** with **`0` extra false positives** against GT.

### B. Synthetic Scenes (`110` images, `766` exact GT faces) & Zero-Face Controls (`5` images)

| Subset | Stage 37 Before | Stage 37.2 After (`MIN_FACE_DIM = 20`) | Latency (`ms/img`) |
|---|---|---|---|
| **Synthetic (`110` imgs, `766` GT)** | `766/766` (`1.0000`), `FP = 0` | **`766/766` (`1.0000`), `Prec = 1.0000`, `FP = 0`** | `69.2 ms/img` (`62.3 ms/img` raw) vs `39.8 ms/img` |
| **Zero-Face Controls (`5` imgs)** | `0/5` FPs | **`0/5` FPs** | `141.8 ms/img` |
| **Natural (`12` imgs)** | `248.7 ms/img` (cold) | `106.0 ms/img` (warm) | — |

---

## 4. Test Results & Call-Site Compatibility

All **43 unique tests** across four suites passed with zero failures:

| Test Suite | Scope | Result | Notes |
|---|---|---|---|
| `tests.test_stage37_mixed_scale_yunet` | Constants, NMS dedup, large+small recovery, small-only, zero-face, empty fallback | **6 / 6 OK** | Sandboxed |
| `tests.test_stage11_fixes` | `DEFAULT_YUNET_THRESHOLDS`, upload cleanup, multipart, short video | **6 / 6 OK** | Sandboxed |
| `tests.test_mild_70_30_integration` | `group_01`–`group_05` active group inference, `/api/predict` & `/api/predict-group` in `legacy` & `mild_70_30`, zero-face handling | **8 / 8 OK** | Sandboxed |
| `tests.test_inference` (non-HTTP) | Legacy image, video, group (`group_01`–`group_05`), error handling, feature dims | **18 / 18 OK** | `TestWebDemoEndpoints` skipped in sandbox |
| `tests.test_inference.TestWebDemoEndpoints` | Live HTTP `/`, `/api/status`, `/api/sample-media`, `/api/predict` (image & video) | **5 / 5 OK** | Executed outside sandbox (`BypassSandbox: true`, `7.076s`) |

**Call-site compatibility verified:** `inference/web_demo.py` (lines 58, 2596, 2819), `main.py` (line 786), `inference/__init__.py` (`DEFAULT_YUNET_THRESHOLDS["group"] == 0.60`), and `GroupPhotoDeepfakeDetector.detect_group_faces()` alias all work without signature changes.

---

## 5. Remaining Limitations

1. **`MIN_FACE_DIM = 20` preserved:** As required in Stage 37.2, `39` of the `46` `8–16px` detections in `nat_group_12` / `nat_group_09` are still filtered out at crop time (`_crop_face()`) because their `25%`-padded crop is `< 20px` (`7/46 = 15.22%` kept).
2. **Low-light unvalidated:** As established in Stage 37, `0/127` images represent `severe_low_light`; low-light detection remains unvalidated pending a genuine low-light dataset.
3. **Natural GT bias:** Natural-photo metrics are measured against YuNet-`0.50`-assisted GT (`292` faces), which includes `nat_group_08` graffiti text (`#8`) and `3` clutter artifacts (`#15, #16, #19`) from `0.50–0.58`.
