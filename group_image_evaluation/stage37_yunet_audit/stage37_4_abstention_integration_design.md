# Stage 37.4 — Low-Resolution Abstention Design and Integration Audit

**Status:** DESIGN COMPLETE — Awaiting Explicit User Approval (Strictly Read-Only; No Source Code, Models, Thresholds, Datasets, or Checkpoints Modified)

---

## 1. End-to-End Group-Photo Inference Trace

| Stage | File & Function (Lines) | Current Behavior |
|---|---|---|
| **1. Detection** | `inference/group_photo_inference.py`: `_detect_all_faces()` (lines 146–205) | Primary YuNet (`0.60`) + secondary (`0.50`) + IoU NMS (`0.35`); `0.45` fallback only if combined list is empty. Returns `face_records` sorted by area descending. |
| **2. Zero-Detection Gate** | `detect_group_photo()` (lines 389–410) | If `not face_records`, returns `status="NO_FACE_DETECTED"`, `overall_verdict="INDETERMINATE"`, `total_faces_detected=0`. |
| **3. Crop Filtering** | `_crop_face()` (lines 207–250), `detect_group_photo()` (lines 415–428) | Applies `25%` margin (`margin_ratio=0.25`) and checks `crop_bgr.shape[0] < MIN_FACE_DIM or crop_bgr.shape[1] < MIN_FACE_DIM` (`MIN_FACE_DIM = 20`). **If below 20px, returns `(None, None)`, increments `skipped += 1`, and `continue`s — silently discarding the face from `per_face_results` and `_annotate_image()`.** |
| **4. Classification** | `detect_group_photo()` (lines 430–460) | Calls `self.predictor.predict_face_crop(pil_crop)` (224×224 LANCZOS, 926-d FFT+ViT). |
| **5. All-Skipped Gate** | `detect_group_photo()` (lines 465–484) | If `faces_analyzed == 0` (all detected faces were `< 20px`), returns `status="NO_FACE_DETECTED"` and `overall_verdict="INDETERMINATE"` (reusing `"NO_FACE_DETECTED"` even though `total_faces_detected > 0`). |
| **6. Aggregation** | `detect_group_photo()` (lines 486–519) | `overall_verdict = "DEEPFAKE"` if `deepfake_count > 0` else `"REAL"`; annotates only `per_face_results` in `_annotate_image()` (lines 252–307). |
| **7. API & UI** | `inference/web_demo.py`: `_format_group_result()` (lines 2679–2733), frontend JS (lines 2219–2268) | Normalizes `per_face_results` into `faces`, computes `total_faces`, `group_verdict`, `annotated_base64`, `prediction`, `score`, and renders face cards + summary pills. |
| **8. CLI Consumer** | `main.py`: `run_group_photo_inference()` (lines 765–825) | Prints `total_faces_detected`, `faces_analyzed`, `faces_skipped`, `overall_verdict`, and per-face `score:.4f`. |

---

## 2. Where `< MIN_FACE_DIM = 20` Faces Are Silently Discarded

1. **`_crop_face()` (`group_photo_inference.py:239-245`):** Returns `(None, None)` when padded crop height or width is `< 20px`.
2. **`detect_group_photo()` (`group_photo_inference.py:421-428`):** Drops the face from `per_face_results`, increments `skipped` (which mixes tiny crops with inference exceptions), and excludes the box from `_annotate_image()` (`lines 252-307`), so users see no bounding box or explanation for missed background faces.

---

## 3. Explicit `ABSTAIN_LOW_RES` Outcome Design (Without Altering Current Production Behavior Yet)

- **Face-level schema for abstained faces:**
  - `prediction`: `"ABSTAIN_LOW_RES"` (and `verdict`: `"ABSTAIN_LOW_RES"` in `_format_group_result`)
  - `abstained`: `True` (and `False` for classified faces)
  - `abstention_reason`: `"BELOW_MIN_CROP_DIMENSION"` (or `"CROP_BELOW_20PX_PADDED"`)
  - `score`: `None` (never `0.0`, avoiding confusion with `0.0` = high-confidence `REAL`)
  - `raw_logit`: `None`, `crop_size`: `[padded_w, padded_h]`, `bbox`: `[x, y, w, h]`, `padded_bbox`: `[x1, y1, x2, y2]`, `face_confidence`: `round(conf, 4)`
- **Visual annotation (`_annotate_image()`):** Draw a neutral **amber/gray** box (`BGR: (0, 180, 255)` or `(160, 160, 160)`) with label `F{idx}: LOW-RES (ABSTAIN)` so users see the face was detected but intentionally withheld from classification.

---

## 4. Frontend & API Consumer Audit (Risks Identified)

1. **`web_demo.py:_format_group_result()` (`line 2694`):**
   - Currently executes `score_val = float(face.get("score", 0.0))`. If `face["score"]` is `None`, `float(None)` raises **`TypeError`**!
   - **Fix design:** Guard with `isinstance(face.get("score"), (int, float))` -> `score_val = float(...)` else `None`, and set `confidence_percent = None` for abstained faces.
2. **`web_demo.py:_format_group_result()` (`lines 2722-2730`):**
   - Currently only checks `if status in ("NO_FACE_DETECTED", "NO_FACES_DETECTED", "ERROR"):`; otherwise sets `prediction = "DEEPFAKE" if deepfake_count > 0 else "REAL"`.
   - **Critical risk:** An all-low-res image with `status="INSUFFICIENT_EVIDENCE"` and `deepfake_count=0` would be mislabeled **`"REAL"`** unless `"INSUFFICIENT_EVIDENCE"` is added to the indeterminate branch!
3. **`web_demo.py` Frontend JS (`lines 2224-2268`):**
   - `rawFaces.length > 1` or `data.group_mode` opens `groupFacesCard`.
   - Line `2249`: `card.className = 'frame-card ' + (isFaceFake ? 'fake' : 'real');` would style `ABSTAIN_LOW_RES` as green (`real`) and display `0.0%`.
   - **Fix design:** Add `.frame-card.abstain` (neutral amber/gray), display `Abstained (Low Res)` instead of `%` when `face.abstained || faceVerdict === 'ABSTAIN_LOW_RES'`, and display `Abstained (Low Res): N` pill alongside Authentic/Manipulated.
4. **`main.py` (`lines 803-809`):**
   - `f"{score:.4f}"` would raise `TypeError` when `score is None`; guard with `"N/A (ABSTAIN_LOW_RES)"` when `score is None`.

---

## 5. Backward-Compatible API Response Fields

All existing keys (`status`, `total_faces_detected`, `faces_analyzed`, `faces_skipped`, `overall_verdict`, `deepfake_count`, `real_count`, `max_deepfake_score`, `per_face_results`, `faces`, `total_faces`, `group_verdict`, `annotated_image_b64`, `annotated_base64`, `prediction`, `score`) are **preserved**; the following backward-compatible fields are added:

| Field | Type | Meaning |
|---|---|---|
| `detected_face_count` | `int` | Alias/explicit count matching `total_faces_detected` |
| `classified_face_count` | `int` | Count of faces actually classified (`REAL` + `DEEPFAKE`, matching `faces_analyzed`) |
| `abstained_face_count` | `int` | Count of faces abstained due to low resolution (`ABSTAIN_LOW_RES`) |
| `abstention_reasons` | `dict[str, int]` | Breakdown, e.g. `{"BELOW_MIN_CROP_DIMENSION": 38}` |
| `classification_status` | `str` | One of `"CLASSIFIED"`, `"PARTIAL_ABSTENTION"`, `"INSUFFICIENT_EVIDENCE"`, `"NO_FACE_DETECTED"`, `"ERROR"` |

---

## 6. Mixed-Resolution & All-Low-Resolution Aggregation Rules

1. **Zero faces detected (`detected_face_count == 0`):**
   - `status = "NO_FACE_DETECTED"`, `classification_status = "NO_FACE_DETECTED"`, `overall_verdict = "INDETERMINATE"`, `prediction = "INDETERMINATE"`, `score = 0.0`.
2. **All faces abstained (`detected_face_count > 0` and `classified_face_count == 0`):**
   - **Never report `REAL` or `DEEPFAKE`.**
   - `status = "INSUFFICIENT_EVIDENCE"`, `classification_status = "INSUFFICIENT_EVIDENCE"`, `overall_verdict = "INSUFFICIENT_EVIDENCE"` (and top-level `prediction = "INDETERMINATE"`, `score = 0.0`), with annotated image still showing amber `LOW-RES (ABSTAIN)` boxes!
3. **Mixed resolution (`classified_face_count > 0` and `abstained_face_count > 0`):**
   - Aggregate `deepfake_count`, `real_count`, and `max_deepfake_score` **strictly over classified faces**.
   - `overall_verdict = "DEEPFAKE"` if `deepfake_count > 0` else `"REAL"`.
   - `classification_status = "PARTIAL_ABSTENTION"`, with explicit `abstained_face_count` and `message` noting that `K` low-resolution face(s) were not classified.
4. **All faces classified (`classified_face_count > 0` and `abstained_face_count == 0`):**
   - `classification_status = "CLASSIFIED"`, identical to current behavior.

---

## 7. Validation Protocol for Candidate `28–32px` Padded Threshold

To evaluate raising the classification floor from `20px` to `28–32px` padded without touching locked Stage 33C:
1. Build a **new, independent evaluation set** of `25–30` CC0/public-domain natural multi-face photos + `10` non-test FF++ frames downsampled cleanly to `20px`, `24px`, `28px`, `32px`, and `48px` padded crops.
2. Sweep `MIN_FACE_DIM` candidates (`20`, `24`, `28`, `32`) **only on this independent validation set**, measuring:
   - Coverage (`classified_face_count / detected_face_count`)
   - Selective FPR on real crops & selective balanced accuracy on classified crops
   - Whole-scene `INSUFFICIENT_EVIDENCE` rate
3. Freeze the selected threshold before any future test-set evaluation.

---

## 8. Regression Test Plan

1. **Mixed-resolution group photo:** Verify `>= 20px` faces are classified (`REAL`/`DEEPFAKE`, non-null `score`), `< 20px` faces appear in `per_face_results` / `faces` with `prediction="ABSTAIN_LOW_RES"`, `abstained=True`, `score=None`, `classification_status="PARTIAL_ABSTENTION"`, and `classified_face_count + abstained_face_count == detected_face_count`.
2. **All-low-resolution photo:** Verify `detected_face_count > 0`, `classified_face_count == 0`, `abstained_face_count == detected_face_count`, `overall_verdict == "INSUFFICIENT_EVIDENCE"`, `prediction == "INDETERMINATE"` (NOT `REAL` or `DEEPFAKE`), and `annotated_image_b64` is non-empty.
3. **Zero-face photo:** Verify `status == "NO_FACE_DETECTED"`, `detected_face_count == 0`, `abstained_face_count == 0`, `overall_verdict == "INDETERMINATE"`.
4. **Normal group photo (`group_01`–`group_03`):** Verify `abstained_face_count == 0`, `classification_status == "CLASSIFIED"`, and unchanged `REAL`/`DEEPFAKE` predictions.
5. **Web API serialization (`_format_group_result` & `/api/predict`):** Verify `score=None` on abstained faces never raises `TypeError` and all backward-compatible keys exist.

---

## 9. Staged Implementation Plan (Exact Files & Functions — Pending Approval)

| Stage | File & Function | Change |
|---|---|---|
| **Step 1** | `inference/group_photo_inference.py`: `_crop_face()`, `_annotate_image()`, `detect_group_photo()` | Return padded dimensions/reason on `< MIN_FACE_DIM`; emit `ABSTAIN_LOW_RES` records; draw neutral amber boxes; implement `INSUFFICIENT_EVIDENCE` / `PARTIAL_ABSTENTION` / `CLASSIFIED` status and new count fields. |
| **Step 2** | `inference/web_demo.py`: `_format_group_result()` & frontend JS (`groupFacesCard` rendering) | Guard `float(score)` for `None`; map `INSUFFICIENT_EVIDENCE` to `prediction="INDETERMINATE"`; render `.frame-card.abstain` and abstained count pill. |
| **Step 3** | `main.py`: `run_group_photo_inference()` | Guard `score is None` in CLI per-face printout and display `abstained_face_count` + `classification_status`. |
| **Step 4** | `tests/test_stage37_mixed_scale_yunet.py` & `tests/test_mild_70_30_integration.py` | Add mixed-res, all-low-res, zero-face, and API serialization regression tests. |
