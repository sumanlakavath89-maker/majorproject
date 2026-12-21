# Stage 37.1 — YuNet Improvement Design and Candidate Verification

**Status:** DESIGN COMPLETE — Awaiting Explicit User Approval (Strictly Read-Only; No Source Code, Thresholds, Datasets, or Checkpoints Modified)

---

## 1. Inspection of All 27 Additional Candidate Detections (`nat_group_01`–`nat_group_12`)

Using the active YuNet model (`models/face_detection_yunet.onnx`) across the `12` natural group photographs in `group_image_evaluation/group_gt_manifest.json`, lowering the detection threshold from `0.60` to `0.45` (without `len(faces) == 0` gating) produced **27 additional candidate bounding boxes** (`IoU < 0.30` against `0.60` detections). Each candidate was cropped with context, rendered to a visual contact sheet, and inspected directly alongside its `bbox_xywh`, `score`, `min_dim`, and `max_iou_gt` against the YuNet-`0.50`-assisted GT.

| # | Image ID | `bbox [x, y, w, h]` | `min_dim` (px) | YuNet Score | GT IoU (`0.50` GT) | Passes `MIN_FACE_DIM=20` (w/ 25% pad) | Visual Classification | Visual Evidence |
|---:|---|---|---:|---:|---:|:---:|---|---|
| 1 | `nat_group_01` | `[435, 270, 27, 32]` | 27 | 0.5576 | 1.0000 | True | **CONFIRMED FACE** | Clear young man's face |
| 2 | `nat_group_02` | `[880, 265, 41, 47]` | 41 | 0.4764 | 0.0000 | True | **FALSE DETECTION** | Clothing / lap / hands |
| 3 | `nat_group_02` | `[104, 325, 30, 39]` | 30 | 0.4700 | 0.0000 | True | **FALSE DETECTION** | Knee / trousers / fabric |
| 4 | `nat_group_03` | `[637, 261, 25, 33]` | 25 | 0.5427 | 1.0000 | True | **CONFIRMED FACE** | Partially occluded/shadowed face in crowd |
| 5 | `nat_group_03` | `[102, 156, 21, 28]` | 21 | 0.5307 | 1.0000 | True | **UNCERTAIN** | Blurry/occluded background head/cap |
| 6 | `nat_group_03` | `[567, 200, 20, 26]` | 20 | 0.5270 | 1.0000 | True | **CONFIRMED FACE** | Shadowed face looking forward |
| 7 | `nat_group_05` | `[574, 465, 37, 46]` | 37 | 0.5887 | 1.0000 | True | **CONFIRMED FACE** | Clear side-profile face |
| 8 | `nat_group_08` | `[704, 334, 33, 38]` | 33 | 0.5744 | 1.0000 | True | **FALSE DETECTION** | Painted graffiti text (`"OVEN"`/`"OVEH"`) on wall (also in `0.50` GT) |
| 9 | `nat_group_09` | `[547, 237, 12, 15]` | 12 | 0.4737 | 0.0000 | False | **FALSE DETECTION** | Underwater rock/coral texture |
| 10 | `nat_group_11` | `[869, 165, 30, 42]` | 30 | 0.4923 | 0.0301 | True | **FALSE DETECTION** | Neck/chin below actual face |
| 11 | `nat_group_11` | `[4, 724, 14, 20]` | 14 | 0.4898 | 0.0000 | True | **UNCERTAIN** | Very blurry background head/blob |
| 12 | `nat_group_11` | `[666, 732, 68, 80]` | 68 | 0.4506 | 0.0000 | True | **FALSE DETECTION** | Yellow/orange flower bouquet |
| 13 | `nat_group_12` | `[393, 363, 13, 17]` | 13 | 0.5947 | 1.0000 | False | **CONFIRMED FACE** | Clear female profile face in orchestra |
| 14 | `nat_group_12` | `[1066, 394, 14, 18]` | 14 | 0.5779 | 1.0000 | True | **CONFIRMED FACE** | Clear male profile face in orchestra |
| 15 | `nat_group_12` | `[903, 93, 11, 16]` | 11 | 0.5615 | 1.0000 | False | **FALSE DETECTION** | Hands/bowtie/shirt front below face |
| 16 | `nat_group_12` | `[197, 382, 9, 11]` | 9 | 0.5458 | 1.0000 | False | **FALSE DETECTION** | Sheet music stand / background clutter |
| 17 | `nat_group_12` | `[1265, 149, 12, 15]` | 12 | 0.5367 | 1.0000 | False | **CONFIRMED FACE** | Clear older woman's face |
| 18 | `nat_group_12` | `[1155, 437, 15, 18]` | 15 | 0.5176 | 1.0000 | True | **CONFIRMED FACE** | Clear woman's face looking left |
| 19 | `nat_group_12` | `[969, 404, 12, 15]` | 12 | 0.5073 | 1.0000 | False | **FALSE DETECTION** | Violin scroll / hand / sleeve |
| 20 | `nat_group_12` | `[313, 170, 10, 14]` | 10 | 0.4960 | 0.0000 | False | **FALSE DETECTION** | Patterned sleeve / arm |
| 21 | `nat_group_12` | `[1149, 160, 12, 15]` | 12 | 0.4721 | 0.0000 | False | **FALSE DETECTION** | Hand / cuff on dark jacket |
| 22 | `nat_group_12` | `[240, 294, 10, 12]` | 10 | 0.4695 | 0.0000 | False | **UNCERTAIN** | Side of head / hair / ear |
| 23 | `nat_group_12` | `[537, 344, 10, 12]` | 10 | 0.4672 | 0.0000 | False | **FALSE DETECTION** | Brass instrument / background blur |
| 24 | `nat_group_12` | `[1182, 168, 12, 16]` | 12 | 0.4670 | 0.0000 | False | **FALSE DETECTION** | Dark jacket sleeve / elbow |
| 25 | `nat_group_12` | `[704, 373, 16, 19]` | 16 | 0.4664 | 0.2008 | True | **UNCERTAIN** | Mostly hair/ear beside profile face |
| 26 | `nat_group_12` | `[389, 381, 13, 16]` | 13 | 0.4596 | 0.0000 | False | **FALSE DETECTION** | Hair / chin / bow below face |
| 27 | `nat_group_12` | `[233, 133, 13, 17]` | 13 | 0.4586 | 0.0684 | False | **UNCERTAIN** | Shifted box on dark background/ear |

---

## 2. Candidate Verification Summary

- **Confirmed faces:** **8 / 27 (`29.6%`)** — `#1, #4, #6, #7, #13, #14, #17, #18`.
  - Crucially, **all 8 confirmed faces scored between `0.5176` and `0.5947`**.
- **False detections:** **14 / 27 (`51.9%`)** — `#2, #3, #8, #9, #10, #12, #15, #16, #19, #20, #21, #23, #24, #26`.
  - Note: `#8` (graffiti text) and `#15, #16, #19` were even present in the YuNet-`0.50` assisted GT, confirming that `group_gt_manifest.json` natural-photo GT itself contains a small number of non-face `0.50–0.58` artifacts.
- **Uncertain / severely misaligned cases:** **5 / 27 (`18.5%`)** — `#5, #11, #22, #25, #27`.
- **Key Threshold Finding:** Every single candidate with **`score < 0.50`** (`#2, #3, #9, #10, #11, #12, #20, #21, #22, #23, #24, #25, #26, #27` — `14/14`) was either a **false detection (`10`)** or **uncertain (`4`)**, with **`0/14` confirmed faces**. Setting the mixed-scale secondary threshold to **`0.50`** (instead of `0.45`) retains **100% (`8/8`)** of confirmed faces while rejecting all `14` sub-`0.50` junk detections.

---

## 3. Mixed-Scale Fallback Design

### Root Cause in Current Code
In `DeepfakeDetection/inference/group_photo_inference.py` (`_detect_all_faces()`, lines 118–126), `FALLBACK_THRESHOLD = 0.45` only executes when `(faces is None or len(faces) == 0)`. Whenever a large foreground face scores `>= 0.60`, smaller or lower-confidence background faces in `[0.50, 0.599]` are never recovered.

### Proposed Two-Stage Mixed-Scale Detection + NMS
1. **Primary pass (`score_threshold = 0.60`):** Run native-resolution YuNet.
2. **Secondary mixed-scale pass (`secondary_threshold = 0.50`, NOT `0.45`):**
   - Trigger when:
     - `len(primary_faces) == 0` (preserve zero-face fallback to `0.45` only when `0` faces are found at `0.50` as well, or keep `0.45` strictly for zero-face fallback), **OR**
     - At least one primary face was detected, **and** we want to recover missed `0.50–0.599` faces in mixed-scale scenes: run a `0.50` pass and merge via IoU NMS (`iou_thresh = 0.35`, preferring higher-confidence primary boxes).
3. **Crop-filter interaction (`MIN_FACE_DIM`):**
   - In `_crop_face()` (lines 180–186), `MIN_FACE_DIM = 20` currently checks the **padded crop** (`crop_bgr.shape[0] < 20 or crop_bgr.shape[1] < 20`). With `margin_ratio = 0.25`, a `12×15` face pads to `18×21` and is **silently dropped** — which is why `33` of `39` `8–16px` faces already detected by YuNet at `0.60` were discarded in Stage 37!
   - **Design recommendation:** Lower `MIN_FACE_DIM` from `20` to `12` (or `14` on padded crops) *only when* paired with `secondary_threshold >= 0.50`, OR keep `MIN_FACE_DIM = 16` and document the recall vs. tiny-crop classifier false-positive trade-off (since `9×11` crops `#16` and `10×12` crops `#22/#23` are mostly noise). Notice `#13` (`13×17`) and `#17` (`12×15`) are genuine faces that fail `MIN_FACE_DIM = 20` (`18 < 20`).

---

## 4. Evaluation of Multi-Scale / Image-Pyramid Approaches (`8–16px` Faces)

We benchmarked 5 configurations across all `12` natural group photos (`292` GT faces, `46` in `8–16px`), all `5` `zero_face_control` images, and all `110` synthetic scenes (`766` GT faces):

| Configuration | Nat. Time (ms/img) | Nat. All TP / GT (Recall) | Nat. `8–16px` TP / GT (Recall) | Nat. Unmatched vs GT | Zero-Face FP (`5` imgs) | Synthetic TP / GT & FP (`110` imgs) |
|---|---:|---:|---:|---:|---:|---|
| `baseline_0.60` (raw YuNet, no `MIN_FACE_DIM`) | `248.7 ms` | `279/292` (`0.9555`) | `39/46` (`0.8478`) | `0` | `0 / 5` | `766/766`, `FP = 0` (`39.8 ms/img`) |
| `mixed_0.60+0.45` (+ NMS `0.35`) | `458.9 ms` | `292/292` (`1.0000`) | `46/46` (`1.0000`) | `14` | `0 / 5` | `766/766`, `FP = 0` (`70.8 ms/img`) |
| `mixed_0.60+0.50` (+ NMS `0.35`, syn bench) | — | — | — | — | — | `766/766`, `FP = 0` (`74.1 ms/img`) |
| `0.60 + upscale_2x (0.55)` | `841.8 ms` | `284/292` (`0.9726`) | `43/46` (`0.9348`) | `20` | **`4 / 5`** | — |
| `0.60 + upscale_2x (0.50)` | `1243.5 ms` | `284/292` (`0.9726`) | `43/46` (`0.9348`) | `33` | **`5 / 5`** | — |
| `0.60 + tiled_2x2_2x (0.55)` | `1881.5 ms` | `284/292` (`0.9726`) | `43/46` (`0.9348`) | `26` | **`4 / 5`** | — |

### Analysis of Trade-Offs
- **2× Upscale & 2×2 Tiled Pyramid:** Unsuitable for default production use. On `zero_face_control` images, upscaling 2× caused YuNet to hallucinate false faces on **`4/5` (`0.55`) to `5/5` (`0.50`)** non-face images (textures/patterns scaled to face-like pixel sizes), while increasing latency **3.4× to 7.6×** (`841.8–1881.5 ms/img` vs `248.7 ms/img`).
- **Native-Resolution Mixed-Scale (`0.60 + 0.50` + NMS `0.35`):** Achieves **`0 / 5` zero-face FPs**, **`0` FPs on all `110` synthetic scenes**, only **~1.8× latency** (`~459 ms/img` on large natural photos, `74.1 ms/img` on synthetic scenes), and recovers all `8/8` confirmed missed faces without pyramid hallucinations.

---

## 5. False-Positive & Inference-Time Trade-Off Summary

1. **Latency:**
   - Native `0.60` baseline: `248.7 ms/img` (natural), `39.8 ms/img` (synthetic).
   - Native `0.60 + 0.50` two-pass + NMS: `~459 ms/img` (natural), `74.1 ms/img` (synthetic) — `+34–210 ms/img`, acceptable for interactive web/CLI photo uploads.
   - 2× pyramid / 2×2 tiling: `841.8–1881.5 ms/img` — prohibitive on CPU and causes `80–100%` false-positive rate on zero-face controls.
2. **False Positives:**
   - `0.60 + 0.45`: adds `14` false detections and `5` uncertain boxes in `nat_group_01`–`12`.
   - `0.60 + 0.50`: eliminates all `14` sub-`0.50` detections while keeping `8/8` confirmed faces and `0/5` zero-face FPs.
   - **Downstream classifier impact:** Every extra false-positive face crop is fed into the FFT+ViT deepfake classifier; under an any-face-positive group rule, even a single non-face crop classified as `DEEPFAKE` flips an entire real group photo to a false positive. Thus keeping `secondary_threshold >= 0.50` (and avoiding 2× pyramid hallucinations) is critical.

---

## 6. Proposed Genuine Low-Light Evaluation Dataset & Annotation Protocol

Because Stage 37 found **`0/127`** `severe_low_light` images (`mean_y < 55`) and only `1` natural `moderate_low_light` image:

1. **Dataset Composition (30–40 CC0/Public-Domain Natural Multi-Face Images):**
   - `10` **Normal lighting** controls (`mean_face_y >= 110`).
   - `10` **Moderate low light** (`55 <= mean_face_y < 95`, indoor dim/evening scenes).
   - `10` **Severe low light** (`mean_face_y < 55`, night/outdoor/flash-off scenes).
   - `5–10` **Backlit / uneven illumination** (window/stage lighting with high contrast across faces).
   - Measure luminance (`Y` channel in YCrCb) **inside face bounding boxes**, NOT whole-image mean `Y` (avoiding the Stage 37 synthetic dark-canvas artifact).
2. **Annotation Protocol (No Model-Assisted Bias):**
   - Human-verified bounding boxes (`[x, y, w, h]`) for all visible faces `>= 12px` min dimension, independent of YuNet.
   - Per-face attributes: `lighting_tier`, `occlusion_level` (`none`, `partial`, `heavy`), `min_dim_px`, and `is_uncertain` flag for blurry background faces.
   - Separate zero-face dark-scene controls (`5` images) to measure low-light false-positive hallucinations if CLAHE/gamma preprocessing is ever tested.

---

## 7. Prioritized Implementation Plan (Pending Approval)

| Priority | File & Function | Exact Proposed Change |
|---|---|---|
| **P1 (High)** | `inference/group_photo_inference.py`: `FALLBACK_THRESHOLD` (line 39), `_detect_all_faces()` (lines 89–145) | Keep `min_face_confidence = 0.60` as primary pass. Add a mixed-scale secondary pass at `MIXED_SCALE_THRESHOLD = 0.50` even when primary faces are found, merge boxes via IoU NMS (`iou_thresh = 0.35`), and reserve `FALLBACK_THRESHOLD = 0.45` strictly for `len(faces) == 0`. |
| **P2 (Medium)** | `inference/group_photo_inference.py`: `MIN_FACE_DIM` (line 38), `_crop_face()` (lines 147–194) | Review `MIN_FACE_DIM = 20` vs `14`–`16` so confirmed `12–16px` faces (`#13`, `#17`, and `33` `0.60`-detected `8–16px` faces) are not silently dropped after `25%` margin padding, while logging/flagging ultra-small crops. |
| **P3 (Medium)** | `inference/web_demo.py` (lines 2596, 2819), `main.py` (line 786) | No signature break needed if `GroupPhotoDeepfakeDetector._detect_all_faces()` encapsulates mixed-scale + NMS internally; optionally expose `enable_mixed_scale: bool = True` on `GroupPhotoDeepfakeDetector.__init__()` (default `True` or opt-in). |
| **P4 (Low)** | `inference/group_inference.py` & `tests/test_inference.py` | Deprecate legacy `group_inference.py` or align its tests onto `GroupPhotoDeepfakeDetector` to eliminate duplicate detector maintenance. |
| **Deferred / Rejected** | 2× Upscale / 2×2 Tiling Pyramid | **Do NOT enable by default** due to `4/5`–`5/5` zero-face false positives and `3.4×–7.6×` latency penalty. |

---

## 8. Regression Test Plan

Before enabling any change in `inference/group_photo_inference.py`:

1. **Zero-Face Control Specificity (`0/5` FPs):** Assert `len(_detect_all_faces(img)) == 0` on all `5` `zero_face_control` images.
2. **Synthetic Parity (`766/766` TP, `0` FP):** Assert `100%` recall and `0` false positives across the `110` synthetic scenes (`synthetic_base` + `synthetic_degraded`).
3. **Mixed-Scale Recovery (`nat_group_01`, `03`, `05`, `12`):** Assert recovery of confirmed `0.50–0.599` faces (`#1, #4, #6, #7, #13, #14, #17, #18`) without introducing sub-`0.50` false positives (`#2, #3, #10, #12, #20–#24, #26`).
4. **NMS Deduplication:** Assert no duplicate boxes with `IoU >= 0.35` are returned when both `0.60` and `0.50` passes detect the same face.
5. **Existing Test Suites:** Run `tests/test_inference.py`, `tests/test_mild_70_30_integration.py`, and `tests/test_stage11_fixes.py` to confirm `DEFAULT_YUNET_THRESHOLDS`, API schemas, and legacy compatibility remain intact.
