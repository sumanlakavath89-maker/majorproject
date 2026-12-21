# Stage 37.5 — Low-Resolution Abstention Implementation and Integration Report

**Status:** COMPLETE — All 48 Regression & Live HTTP Endpoint Tests Passed (No Checkpoints, Scalers, Features, Datasets, `MIN_FACE_DIM = 20`, or Thresholds Modified; Not Committed/Pushed)

---

## 1. Modified & Created File Inventory

| File | Change Type | Exact Scope |
|---|---|---|
| `DeepfakeDetection/inference/group_photo_inference.py` | Modified | Added `ABSTENTION_PREDICTION = "ABSTAIN_LOW_RES"`, `ABSTENTION_REASON_LOW_RES = "BELOW_MIN_CROP_DIMENSION"`, `ABSTENTION_COLOR_BGR = (0, 180, 255)`. Replaced silent omission of `< MIN_FACE_DIM = 20` crops in `detect_group_photo()` with explicit `ABSTAIN_LOW_RES` records (`score=None`, `abstained=True`). Updated `_annotate_image()` to render neutral amber `LOW-RES (ABSTAIN)` boxes. Added `detected_face_count`, `classified_face_count`, `abstained_face_count`, `abstention_reasons`, and `classification_status` (`CLASSIFIED`, `PARTIAL_ABSTENTION`, `INSUFFICIENT_EVIDENCE`, `NO_FACE_DETECTED`, `ERROR`). Preserved `MIN_FACE_DIM = 20`. |
| `DeepfakeDetection/inference/web_demo.py` | Modified | Guarded `_format_group_result()` against nullable `score=None`, preserved/populated all new count/status fields, mapped `INSUFFICIENT_EVIDENCE` to `prediction="INDETERMINATE"` (never `REAL` or `DEEPFAKE`), added `.frame-card.abstain` / `.frame-badge.abstain` amber CSS, added `groupStatAbstain` pill, and rendered `Score: N/A (Low Res)` in JS. |
| `DeepfakeDetection/main.py` | Modified | Updated `run_group_photo_inference()` CLI output to print `Classification Status`, `Faces Abstained`, and `N/A (ABSTAIN)` when `score` is `None`. |
| `DeepfakeDetection/tests/test_stage37_mixed_scale_yunet.py` | Modified | Added `TestLowResAbstentionIntegration` (5 tests: normal `CLASSIFIED`, mixed `PARTIAL_ABSTENTION`, all-low-res `INSUFFICIENT_EVIDENCE` + `_format_group_result` nullable-score check, zero-face `NO_FACE_DETECTED`, and frontend amber CSS/JS verification). |
| `DeepfakeDetection/group_image_evaluation/stage37_yunet_audit/stage37_5_abstention_implementation_report.md` | Created | This implementation and verification report. |

**Untouched by design:** `MIN_FACE_DIM = 20`, `inference/group_inference.py`, all model checkpoints, scalers, FFT/ViT features, datasets, annotations, and Stage 34 frozen evidence.

---

## 2. Implemented Behavior Summary

1. **All-Low-Resolution Images:** When `detected_face_count > 0` and `classified_face_count == 0` (all detected faces have padded crops `< 20px`), `detect_group_photo()` returns:
   - `status = "INSUFFICIENT_EVIDENCE"`
   - `classification_status = "INSUFFICIENT_EVIDENCE"`
   - `overall_verdict = "INSUFFICIENT_EVIDENCE"`
   - `prediction = "INDETERMINATE"` (never `REAL` or `DEEPFAKE`)
   - `annotated_image_b64` with neutral amber `F{idx}: LOW-RES (ABSTAIN)` boxes.
2. **Mixed-Resolution Images:** Valid faces (`>= 20px` padded) are classified (`REAL`/`DEEPFAKE`), while `< 20px` faces appear in `per_face_results` / `faces` with `prediction = "ABSTAIN_LOW_RES"`, `abstained = True`, `score = None`, `classification_status = "PARTIAL_ABSTENTION"`, and `classified_face_count + abstained_face_count == detected_face_count`.
3. **Normal & Zero-Face Images:** Normal group photos report `classification_status = "CLASSIFIED"`, `abstained_face_count = 0`; zero-face images report `NO_FACE_DETECTED` and `INDETERMINATE`.

---

## 3. Verification & Test Results (`48 / 48` Passed, `0` Skipped)

| Test Suite | Tests | Result | Environment |
|---|---:|---|---|
| `tests.test_stage37_mixed_scale_yunet` (`TestMixedScaleYuNet` + `TestLowResAbstentionIntegration`) | 11 | **11 / 11 OK** | Sandboxed |
| `tests.test_stage11_fixes` | 6 | **6 / 6 OK** | Sandboxed |
| `tests.test_mild_70_30_integration` (includes `/api/predict` & `/api/predict-group` in `legacy` & `mild_70_30`) | 8 | **8 / 8 OK** | Sandboxed |
| `tests.test_inference` (includes `TestGroupPhotoDeepfakeDetector`, `TestImageInference`, `TestVideoInference`, & `TestWebDemoEndpoints` live HTTP) | 23 | **23 / 23 OK** | Outside sandbox (`BypassSandbox: true`, `18.186s`) |
| **Total** | **48** | **48 / 48 OK** | **0 failures, 0 skips** |

---

## 4. Remaining Limitations

1. **Classification floor remains `MIN_FACE_DIM = 20`:** Candidate threshold `28–32px` padded was intentionally not changed in Stage 37.5 and remains pending an independent non-Stage-33C validation set.
2. **Severe low-light detection:** Remains unvalidated (`0/127` severe low-light images in the current manifest).
