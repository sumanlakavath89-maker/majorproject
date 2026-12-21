# Stage 37 — YuNet Face Detection Robustness Audit

**Status:** PASS WITH LIMITATIONS (Read-Only Audit Complete; No Code or Thresholds Modified)

---

## 1. Active Pipeline Identification

An audit of the repository's group-image inference entry points confirms two separate implementations:

1. **Active Production Pipeline — `DeepfakeDetection/inference/group_photo_inference.py`** (`GroupPhotoDeepfakeDetector`)
   - Imported and used by:
     - `inference/web_demo.py` (line 58)
     - `main.py` (line 772)
     - `inference/__init__.py` (line 18)
     - `tests/test_mild_70_30_integration.py` (line 25)
     - `tests/test_stage11_fixes.py` (line 22)
   - Configuration & detection logic (`_detect_all_faces()`):
     - `min_face_confidence = 0.60`
     - `FALLBACK_THRESHOLD = 0.45`
     - `MIN_FACE_DIM = 20`
     - `margin_ratio = 0.25`
     - Uses `cv2.FaceDetectorYN_create(str(self.yunet_model_path), "", (w_orig, h_orig), score_threshold=self.min_face_confidence)` (OpenCV defaults: `nms_threshold = 0.3`, `top_k = 5000`).
     - Fallback `detector.setScoreThreshold(FALLBACK_THRESHOLD)` runs **only** when `(faces is None or len(faces) == 0)`.
     - Clamps bounding boxes to `[0, w_orig] × [0, h_orig]` and sorts detections by area descending.
     - Applies **no** CLAHE, gamma correction, or image-pyramid enhancement.

2. **Legacy Duplicate — `DeepfakeDetection/inference/group_inference.py`**
   - Not used in production (`web_demo.py` or `main.py`); referenced only by `test_group_detection.py` (line 21) and `tests/test_inference.py` (line 43).
   - Uses `min_face_confidence = 0.55`, fallback `0.40`, custom `_non_max_suppression_boxes(..., iou_thresh=0.40)`, `min_face_size = 32`, and `blur_threshold = 50.0` (Laplacian variance).

---

## 2. Dataset & Ground-Truth (GT) Inventory

All `127` images in `DeepfakeDetection/group_image_evaluation/group_gt_manifest.json` plus `DeepfakeDetection/dataset/group_samples/group_04_edge_cases_small_and_blurred.png` were audited (`scratch/stage37_yunet_audit.py`, exit code `0`):

- **Synthetic scenes (`766` exact GT faces):** Generated composited scenes with exact bounding-box ground truth (`synthetic_base`: `50` images; `synthetic_degraded`: `60` images).
- **Natural control scenes (`292` YuNet-0.50-assisted GT faces):** `12` natural group photographs (`nat_group_01` through `nat_group_12`, `natural_real_control`). Because their GT annotations were generated with YuNet at threshold `0.50`, unassisted tiny crowd faces missed by YuNet-0.50 are absent from GT; reported natural-photo recall therefore represents an upper bound relative to YuNet-0.50.
- **Zero-face controls:** `5` images (`zero_face_control`).
- **Supporting audit CSVs:**
  - `DeepfakeDetection/group_image_evaluation/stage37_yunet_audit/stage37_size_bucket_audit.csv`
  - `DeepfakeDetection/group_image_evaluation/stage37_yunet_audit/stage37_lighting_audit.csv`

---

## 3. Test Methodology

1. Evaluated the active YuNet pipeline (`score_threshold = 0.60`, fallback `0.45` only on zero detections, `MIN_FACE_DIM = 20`, `25%` margin) across all `127` manifest images, stratified by GT face-size bucket (`8–16px`, `17–24px`, `25–32px`, `33–48px`, `>48px`).
2. Computed lighting distribution across `normal_lighting`, `moderate_low_light`, `severe_low_light`, and `uneven_or_backlit` categories.
3. Tested mixed-scale fallback activation on `group_04_edge_cases_small_and_blurred.png` (at `0.60`, `0.45`, `0.35`, and active `0.60 + fallback 0.45`) and across all `12` natural mixed-scale photographs (`nat_group_01`–`nat_group_12`), comparing actual `det@0.60` against `det@0.45`.

---

## 4. Size-Bucket & Lighting Results

### A. Small-Face Detection by Size Bucket

#### Synthetic Scenes (Exact GT — `766` faces)
| Size Bucket | GT | TP | Missed | FP | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8–16px` | 0 | 0 | 0 | 0 | N/A | N/A |
| `17–24px` | 43 | 43 | 0 | 0 | 1.0000 | 1.0000 |
| `25–32px` | 25 | 25 | 0 | 0 | 1.0000 | 1.0000 |
| `33–48px` | 2 | 2 | 0 | 0 | 1.0000 | 1.0000 |
| `>48px` | 696 | 696 | 0 | 0 | 1.0000 | 1.0000 |

#### Natural Scenes (YuNet-0.50 Assisted GT — `292` faces)
| Size Bucket | GT | TP | Missed | FP | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8–16px` | 46 | 6 | 40 | 0 | 1.0000 | **0.1304** |
| `17–24px` | 45 | 43 | 2 | 0 | 1.0000 | 0.9556 |
| `25–32px` | 96 | 94 | 2 | 0 | 1.0000 | 0.9792 |
| `33–48px` | 89 | 87 | 2 | 0 | 1.0000 | 0.9775 |
| `>48px` | 16 | 16 | 0 | 0 | 1.0000 | 1.0000 |

- **Key finding:** On natural photographs, `8–16px` recall collapses to **`13.04%` (`6/46` detected, `40` missed)**. Because natural GT was assisted by YuNet at `0.50`, true unassisted recall on `8–16px` crowd faces is even lower.

### B. Lighting Distribution & Low-Light Validation Gap

| Dataset Category | Lighting Category | Image Count |
| :--- | :--- | ---: |
| `natural_real_control` | `moderate_low_light` | 1 |
| `natural_real_control` | `normal_lighting` | 6 |
| `natural_real_control` | `uneven_or_backlit` | 5 |
| `synthetic_base` | `moderate_low_light` | 45 |
| `synthetic_base` | `normal_lighting` | 1 |
| `synthetic_base` | `uneven_or_backlit` | 4 |
| `synthetic_degraded` | `moderate_low_light` | 60 |
| `zero_face_control` | `normal_lighting` | 4 |
| `zero_face_control` | `uneven_or_backlit` | 1 |

- **Critical Limitation:** **`0/127` images** fall into `severe_low_light` (`mean_y < 55`). Furthermore, `45/50` `synthetic_base` and `60/60` `synthetic_degraded` images only classify as `moderate_low_light` due to their dark `(36, 36, 36)` compositing canvas background rather than dark face illumination. Among natural images, only `1` is `moderate_low_light`, `6` are `normal_lighting`, `5` are `uneven_or_backlit`, and `0` are `severe_low_light`. **Low-light validation is NOT complete.**

---

## 5. Missed-Face & Mixed-Scale Examples

### A. Mixed-Scale Natural Photographs (`nat_group_01`–`nat_group_12`)
Across all `12/12` natural group photos, `used_fb` was `False` because at least one foreground/mid-sized face passed `0.60`, preventing `FALLBACK_THRESHOLD = 0.45` from executing:

- `nat_group_01`: `gt = 21`, `det@0.60 = 20` (`used_fb = False`), `det@0.45 = 21` (**`1` missed by fallback gate**)
- `nat_group_02`: `gt = 28`, `det@0.60 = 28` (`used_fb = False`), `det@0.45 = 30` (`2` additional detections at `0.45`)
- `nat_group_03`: `gt = 56`, `det@0.60 = 53` (`used_fb = False`), `det@0.45 = 56` (**`3` missed by fallback gate**)
- `nat_group_04`: `gt = 18`, `det@0.60 = 18` (`used_fb = False`), `det@0.45 = 18`
- `nat_group_05`: `gt = 29`, `det@0.60 = 28` (`used_fb = False`), `det@0.45 = 29` (**`1` missed by fallback gate**)
- `nat_group_06`: `gt = 16`, `det@0.60 = 16` (`used_fb = False`), `det@0.45 = 16`
- `nat_group_07`: `gt = 15`, `det@0.60 = 15` (`used_fb = False`), `det@0.45 = 15`
- `nat_group_08`: `gt = 12`, `det@0.60 = 11` (`used_fb = False`), `det@0.45 = 12` (**`1` missed by fallback gate**)
- `nat_group_09`: `gt = 19`, `det@0.60 = 19` (`used_fb = False`), `det@0.45 = 20` (`1` additional detection at `0.45`)
- `nat_group_10`: `gt = 7`, `det@0.60 = 7` (`used_fb = False`), `det@0.45 = 7`
- `nat_group_11`: `gt = 20`, `det@0.60 = 20` (`used_fb = False`), `det@0.45 = 23` (`3` additional detections at `0.45`)
- `nat_group_12`: `gt = 51`, `det@0.60 = 44` (`used_fb = False`), `det@0.45 = 59` (**`15` additional candidate detections at `0.45` blocked by fallback gate**)

In total, `27` additional candidate faces across `nat_group_01, 02, 03, 05, 08, 09, 11, 12` were suppressed because `used_fb` never triggered.

### B. `group_04_edge_cases_small_and_blurred.png`
- `thresh = 0.60` (no fallback): `detected = 3`, boxes `[([415, 78, 236, 332], 0.95), ([59, 75, 242, 344], 0.94), ([867, 151, 31, 41], 0.919)]`
- `thresh = 0.45` (no fallback): `detected = 3` (identical boxes/scores)
- `thresh = 0.35` (no fallback): `detected = 3` (identical boxes/scores)
- Active pipeline (`0.60 + fallback 0.45`): `used_fallback = False`, `detected = 3`

---

## 6. Current Implementation Weaknesses

1. **Zero-detection-only fallback gate:** In `inference/group_photo_inference.py`, `FALLBACK_THRESHOLD = 0.45` is gated on `faces is None or len(faces) == 0`. In mixed-scale scenes where large foreground faces score `>= 0.60`, smaller or lower-confidence background faces (`0.45–0.59`) are never recovered.
2. **Small-face drop-off (`8–16px`):** `MIN_FACE_DIM = 20` (after `25%` margin) combined with `score_threshold = 0.60` yields `13.04%` (`6/46`) recall on `8–16px` natural faces.
3. **No illumination normalization or multi-scale tiling:** `_detect_all_faces()` runs single-pass native-resolution YuNet without optional gamma/CLAHE or tiled/upscaled pass for dense crowds.
4. **Duplicate legacy module:** `inference/group_inference.py` remains in the codebase with different thresholds (`0.55` / `0.40`, `min_face_size = 32`, custom NMS `0.40`), creating maintenance drift risk.

---

## 7. Comparison with Stage 33D Evaluation Context

- Stage 37 audited the exact `127`-image manifest (`group_gt_manifest.json`) evaluated in Stage 33D, isolating **detector-only** recall/precision across face-size buckets rather than downstream classifier metrics.
- Whereas synthetic `17–24px`, `25–32px`, `33–48px`, and `>48px` boxes achieved `1.0000` detection recall and precision (`766/766`), natural crowded photos expose two detector-stage gaps not visible in synthetic scenes: `0` synthetic faces exist in `8–16px`, and natural mixed-scale crowds suffer from the zero-detection-only fallback gate (`0/12` fallback activations).

---

## 8. Priority-Ranked Improvements (Pending User Approval)

1. **P1 — Fix mixed-scale fallback logic (or tiled/lowered secondary pass with NMS):** Decouple low-confidence/small-face recovery from `len(faces) == 0` so background faces in mixed-scale scenes are not suppressed when foreground faces are detected.
2. **P2 — Acquire genuine low-light & severe-low-light GT dataset:** Collect and annotate real low-light / backlit multi-face photographs (`mean_y < 55` and moderate low light) before making any low-light robustness claims.
3. **P3 — Improve `8–16px` small-face detection & review `MIN_FACE_DIM = 20`:** Evaluate upscaled/tiled YuNet inference (with NMS deduplication) on `8–16px` faces, balancing recall against downstream classifier false-positive risk on tiny crops.
4. **P4 — Deprecate or unify `inference/group_inference.py`:** Consolidate tests onto `GroupPhotoDeepfakeDetector` in `inference/group_photo_inference.py` so only one group detector implementation is maintained.

---

## 9. Audit Verdict & Limitations

- **Verdict:** **PASS WITH LIMITATIONS**
- **Verified Limitations:**
  1. `0/127` images represent `severe_low_light`; synthetic `moderate_low_light` classifications (`45` base, `60` degraded) reflect the `(36, 36, 36)` compositing background rather than low-light faces. Low-light robustness remains **unvalidated**.
  2. Natural photo GT (`292` faces across `nat_group_01`–`nat_group_12`) is YuNet-0.50-assisted rather than manually exhaustive, so `8–16px` recall (`13.04%`) is an upper bound.
  3. No source code, thresholds, datasets, or checkpoints were modified during this audit.
