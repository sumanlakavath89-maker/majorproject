# Stage 37.7 — Critical Abstention UI and Error Response Fixes Report

**Status:** COMPLETE — **GO** (`50 / 50` Automated & Live HTTP Tests Passed; `0` Failures, `0` Skipped; Not Committed/Pushed)

---

## 1. Modified & Created File Inventory

| File | Change Type | Exact Scope |
|---|---|---|
| `DeepfakeDetection/inference/web_demo.py` | Modified | **DEFECT-01 fix (`displayResults`, lines 2180–2210):** Added explicit `isInsufficient` guard (`status === 'INSUFFICIENT_EVIDENCE'`, `classification_status === 'INSUFFICIENT_EVIDENCE'`, `overall_verdict === 'INSUFFICIENT_EVIDENCE'`, `group_verdict === 'INSUFFICIENT_EVIDENCE'`, or `prediction === 'INDETERMINATE'`). Renders neutral amber `verdict-hero-card warn` with headline `INSUFFICIENT EVIDENCE (LOW RESOLUTION)` and `scoreNum.textContent = 'N/A'` while preserving `ERROR`, `NO_FACE_DETECTED`, `REAL`, and `DEEPFAKE` handling and continuing into `groupFacesCard` rendering. |
| `DeepfakeDetection/inference/group_photo_inference.py` | Modified | **DEFECT-02 fix (`_error_response` & `detect_group_photo`, lines 320–410):** Extracted static `_error_response()` helper so all 5 early `ERROR` returns (missing file, 0-byte file, unreadable/corrupted image, unsupported input type, empty decoded array) include `classification_status: "ERROR"`, `detected_face_count: 0`, `total_faces_detected: 0`, `classified_face_count: 0`, `faces_analyzed: 0`, `faces_skipped: 0`, `abstained_face_count: 0`, `abstention_reasons: {}`, `overall_verdict: "INDETERMINATE"`, `prediction: "INDETERMINATE"`, `per_face_results: []`, and `annotated_image_b64: None`. |
| `DeepfakeDetection/tests/test_stage37_mixed_scale_yunet.py` | Modified | Added `test_frontend_hero_banner_handles_insufficient_evidence` and `test_direct_error_response_schema_consistency` in `TestLowResAbstentionIntegration`. |
| `DeepfakeDetection/group_image_evaluation/stage37_yunet_audit/stage37_7_critical_defect_fixes_report.md` | Created | This defect-fix and verification report. |

**Untouched by design:** `MIN_FACE_DIM = 20`, YuNet thresholds (`0.60`, `0.50`, `0.45`) and NMS (`0.35`), all model checkpoints, scalers, FFT/ViT features, datasets, annotations, and Stage 34 frozen evidence.

---

## 2. Before / After Behavior

| Defect | Before Stage 37.7 | After Stage 37.7 |
|---|---|---|
| **DEFECT-01 (`web_demo.py` Hero Banner on `INSUFFICIENT_EVIDENCE`)** | `isFake = data.prediction === 'DEEPFAKE'` evaluated to `false` on `INDETERMINATE`, rendering a green `verdict-hero-card real` banner with `'AUTHENTIC / REAL MEDIA'` and `'0.0000'`. | `isInsufficient` renders neutral amber `verdict-hero-card warn` with `'INSUFFICIENT EVIDENCE (LOW RESOLUTION)'` and `'N/A'`, never showing `AUTHENTIC / REAL MEDIA`, `DEEPFAKE`, or `0.0000`, while still rendering `groupFacesCard` amber face boxes and `ABSTAIN_LOW_RES` cards. |
| **DEFECT-02 (`group_photo_inference.py` Direct `ERROR` Schema)** | Early `ERROR` returns omitted `classification_status`, `detected_face_count`, `classified_face_count`, `abstained_face_count`, `abstention_reasons`, and count/list fields. | All 5 early `ERROR` paths return `_error_response()` with full schema parity (`classification_status="ERROR"`, zero counts, `overall_verdict="INDETERMINATE"`, `per_face_results=[]`, `annotated_image_b64=None`). |

---

## 3. Exact Test Results (`50 / 50` Passed, `0` Failures, `0` Skipped)

| Test Suite | Tests | Result | Notes |
|---|---:|---|---|
| `tests.test_stage37_mixed_scale_yunet` | 13 | **13 / 13 OK** | Covers all 5 statuses, `INSUFFICIENT_EVIDENCE` hero banner, no green `REAL` styling, no `0.0000` score, normal `REAL`/`DEEPFAKE` banners, direct `ERROR` schema consistency, mixed-scale YuNet, zero-face controls |
| `tests.test_stage11_fixes` | 6 | **6 / 6 OK** | Sandboxed |
| `tests.test_mild_70_30_integration` | 8 | **8 / 8 OK** | `legacy` & `mild_70_30` parity, `group_01`–`group_05`, `/api/predict` & `/api/predict-group` |
| `tests.test_inference` (including `TestWebDemoEndpoints` live HTTP) | 23 | **23 / 23 OK** | Executed outside sandbox (`BypassSandbox: true`, `18.097s`); covers image, video, group, error handling, and live HTTP endpoints |
| **Total** | **50** | **50 / 50 OK** | **0 failures, 0 skips** |
