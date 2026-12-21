# Stage 37.3 — Small-Face Crop and Classification Feasibility Audit

**Status:** AUDIT COMPLETE — Awaiting Explicit User Approval (Strictly Read-Only; No Source Code, Thresholds, Datasets, Checkpoints, or Historical Evidence Modified)

---

## 1. Inventory of All 39 Filtered Natural-Image Detections (`< MIN_FACE_DIM = 20`)

Running the Stage 37.2 `GroupPhotoDeepfakeDetector._detect_all_faces()` across the `12` natural group photographs (`nat_group_01`–`nat_group_12`) produces **39 detections** that are subsequently filtered out by `_crop_face()` because their `25%`-padded crop has `width < 20` or `height < 20`:

- **Distribution by image:** `1` in `nat_group_11` (`10×13`, padded `14×19`), `38` in `nat_group_12` (`9–13px` width × `10–18px` height, padded `13–19px` width × `14–26px` height).
- **Upscaling factor required to reach `224×224`:** **`11.79×` to `17.23×` linear** (**`139×` to `297×` pixel-area expansion**).
- **Crop sharpness (`Laplacian` variance on raw padded crop):** Spans `173.2` (`#15`) to `32,631.0` (`#36`), reflecting steep single-pixel contrast steps and JPEG/edge sharpness rather than true facial detail.

| # | Image ID | Raw `bbox [x,y,w,h]` | Padded `W×H` (px) | Scale to 224 | YuNet Conf | Raw `Laplacian` Var |
|---:|---|---|---|---:|---:|---:|
| 1 | `nat_group_11` | `[98, 185, 10, 13]` | `14×19` | `16.00×` | `0.6585` | `1479.2` |
| 2 | `nat_group_12` | `[1065, 393, 13, 18]` | `19×26` | `11.79×` | `0.5779` | `6015.5` |
| 3 | `nat_group_12` | `[364, 278, 13, 17]` | `19×25` | `11.79×` | `0.8396` | `16886.5` |
| 4 | `nat_group_12` | `[210, 143, 13, 16]` | `19×24` | `11.79×` | `0.8477` | `5958.5` |
| 5 | `nat_group_12` | `[795, 148, 13, 16]` | `19×24` | `11.79×` | `0.8357` | `8128.1` |
| 6 | `nat_group_12` | `[1161, 139, 13, 16]` | `19×24` | `11.79×` | `0.7517` | `4961.2` |
| 7 | `nat_group_12` | `[393, 363, 13, 16]` | `19×24` | `11.79×` | `0.5947` | `20244.3` |
| 8 | `nat_group_12` | `[167, 311, 13, 15]` | `19×21` | `11.79×` | `0.8129` | `17620.3` |
| 9–16 | `nat_group_12` | `w=12, h=14..16` (8 crops) | `18×20`–`18×24` | `12.44×` | `0.6334`–`0.8548` | `173.2`–`13885.1` |
| 17–30 | `nat_group_12` | `w=11, h=13..15` (14 crops) | `15×19`–`15×21` | `14.93×` | `0.5073`–`0.8688` | `277.3`–`21859.1` |
| 31–34 | `nat_group_12` | `w=10, h=13` (4 crops) | `14×19` | `16.00×` | `0.6556`–`0.8087` | `514.2`–`12546.4` |
| 35–39 | `nat_group_12` | `w=9, h=10..13` (5 crops) | `13×14`–`13×19` | `17.23×` | `0.5458`–`0.7832` | `2552.3`–`32631.0` |

*(Full per-crop rows are recorded in the Stage 37.3 diagnostic log; `#18` and `#39` are also confirmed non-face clutter from Stage 37.1: `#15` hands/shirt and `#16` music stand.)*

---

## 2. Technical Feasibility of Resizing `< 20px` Crops to `224×224`

Resizing `13×14` to `19×26` crops to `224×224` is **NOT technically defensible for forensic deepfake classification**:

1. **Extreme information deficit:** A `10×13` face has only `130` raw pixels (`0.26%` of `224×224 = 50,176` pixels). Upscaling `11.79×–17.23×` invents `99.3%–99.7%` of output pixels via interpolation.
2. **Nyquist limit & FFT distortion:** FaceForensics++ training crops are typically `>= 100px` face crops where genuine facial skin texture and manipulation blending/compression artifacts occupy mid-to-high spatial frequencies. Upscaling a `14–19px` crop by `12×–17×` shifts interpolation kernels and block edges into the FFT radial spectrum (`fft_high_ratio = 0.1743` on `<20px` crops vs `0.1200` on `>= 48px` natural faces).

---

## 3. Visual & Quantitative Interpolation Comparison

Visual inspection of `#1` (`14×19`) through `#8` (`19×21`) across `NEAREST`, `BILINEAR`, `BICUBIC`, and `LANCZOS`:

- **`NEAREST`:** Severe staircase blockiness; completely destroys continuous facial contours.
- **`BILINEAR`:** Heavy smoothing/smearing (`#1 14×19` is an unrecognizable blur).
- **`BICUBIC` & `LANCZOS`:** Slightly crisper silhouettes than Bilinear, but **visible ringing/halo artifacts** along high-contrast edges (e.g., `#7 19×24` profile edge against dark background; `#3 19×25` hairline). Neither recovers skin texture or manipulation cues.

| Interpolation (`39` Real Crops) | `legacy` Mean Prob (`± std`) | `legacy` FP (`>= 0.50`) | `mild_70_30` Mean Prob (`± std`) | `mild_70_30` FP (`>= 0.50`) | Mean `fft_high_ratio` |
|---|---:|---:|---:|---:|---:|
| **`LANCZOS`** | `0.8477 ± 0.1359` | **`38 / 39` (`97.4%`)** | `0.8279 ± 0.1612` | **`37 / 39` (`94.9%`)** | `0.1743` |
| **`BICUBIC`** | `0.8268 ± 0.1463` | **`37 / 39` (`94.9%`)** | `0.8154 ± 0.1645` | **`37 / 39` (`94.9%`)** | `0.1739` |
| **`BILINEAR`** | `0.8278 ± 0.1426` | **`37 / 39` (`94.9%`)** | `0.7959 ± 0.1816` | **`36 / 39` (`92.3%`)** | `0.1758` |
| **Reference: `>= 48px` (`19` Real Crops)** | `0.8811` | `19 / 19` | `0.6617` | `16 / 19` | `0.1200` |

**Conclusion:** Interpolation choice (`Lanczos` vs `Bicubic` vs `Bilinear`) does **not** fix the failure: `mild_70_30` false-positive rate on these tiny real crops is **`92.3%–94.9%`** (mean `0.7959–0.8279`, significantly higher than `0.6617` on `>= 48px` crops in the same photos).

---

## 4. Classifier Feasibility & Risks (`FFT + ViT`)

1. **Can FFT + ViT meaningfully classify `< 20px` padded crops?** **NO.** Both `legacy` (`97.4%` FP) and `mild_70_30` (`94.9%` FP) saturate toward high `DEEPFAKE` probabilities on genuine real crowd faces because `12×–17×` upscaling + `25%` background inclusion shifts both ViT CLS embeddings (out-of-distribution blur/upscale) and FFT high-frequency ratios (`0.174` vs `0.120`).
2. **False-positive & group-verdict risk:** Under an any-face-positive group rule, passing even one of these `39` tiny crops into the classifier virtually guarantees a whole-scene false positive (`94.9%–97.4%` per-face FP rate).
3. **Unreliable confidence:** High confidence (`~0.83`–`0.85` mean probability) on `< 20px` crops reflects out-of-distribution upscaling artifacts, not genuine manipulation evidence.

---

## 5. Evaluation of a Separate Abstention / Quality-Gate Approach

Rather than silently dropping `< 20px` faces (hiding them from users) OR classifying them (causing `~95%` false positives):

- **Recommended approach: Explicit `LOW_RESOLUTION_ABSTAIN` / `TOO_SMALL_TO_CLASSIFY` face-level status.**
  1. **Keep `MIN_FACE_DIM = 20` (or raise reliable classification floor to `MIN_CLASSIFY_FACE_DIM = 32` padded / `>= 24px` raw face)** as the hard classification gate — do **not** run FFT+ViT classification on `< 20px` padded crops.
  2. **Surface detected-but-unclassifiable faces transparently:** Return them in `faces` with `prediction: "ABSTAIN_LOW_RES"` (or `quality_status: "BELOW_MIN_RESOLUTION"`), `abstained: True`, `score: None`, and draw a neutral gray/amber bounding box on the annotated image instead of silently discarding them or falsely flagging them as `DEEPFAKE`.
  3. **Group-level aggregation:** Exclude `ABSTAIN_LOW_RES` faces from the `DEEPFAKE`/`REAL` vote count and report `faces_detected`, `faces_analyzed`, and `faces_abstained_low_res` separately.

---

## 6. Controlled Evaluation Protocol (No Locked Stage 33C Tuning)

To validate any future abstention/quality-gate update without touching or tuning on Stage 33C:

1. **Dataset:** Collect `20–30` newly sourced CC0/public-domain natural multi-face photographs (disjoint from `nat_group_01`–`nat_group_12` and Stage 33C) containing mixed foreground (`>= 48px`) and background (`10–30px`) faces, plus `10` synthetic multi-scale downsampled FF++ frames (from non-test identities) where ground-truth `REAL`/`FAKE` labels are known at `12px`, `16px`, `24px`, `32px`, and `48px`.
2. **Protocol:** Measure per-size-bucket:
   - Detection recall & precision.
   - Abstention rate & coverage (`faces_analyzed / faces_detected`).
   - Selective FPR and selective balanced accuracy on analyzed faces (`>= MIN_CLASSIFY_FACE_DIM`).
3. **Rule:** Never tune `MIN_FACE_DIM` or classifier thresholds on Stage 33C (`group_gt_manifest.json`).

---

## 7. Recommended Minimum Crop Dimensions & Proposed Implementation Plan (Pending Approval)

- **Recommended Minimum Crop Dimensions:**
  - **Hard floor (current):** `MIN_FACE_DIM = 20` padded (`~16px` raw face) — **do NOT lower** for classification.
  - **Recommended future reliable floor:** Test `MIN_CLASSIFY_DIM = 28`–`32` padded (`~22–26px` raw face, `<= 8×` upscale to `224`) for `ABSTAIN_LOW_RES` gating in a controlled non-Stage-33C study.
- **Proposed Implementation Plan (if approved later):**
  1. `inference/group_photo_inference.py` (`_crop_face()`, `detect_group_photo()`, `_annotate_image()`): Instead of returning `(None, None)` silently when `crop_bgr.shape < MIN_FACE_DIM`, return a structured `ABSTAIN_LOW_RES` face record (`score=None`, `abstained=True`) and render a distinct neutral box.
  2. `inference/web_demo.py`: Update group-photo response serializer and UI badge to display `ABSTAIN (Low Res)` without counting abstentions as `REAL` or `DEEPFAKE`.
  3. `tests/test_stage37_mixed_scale_yunet.py`: Add unit tests verifying `ABSTAIN_LOW_RES` accounting and zero classifier calls on `< MIN_FACE_DIM` crops.

---

## 8. Limitations

1. All `39` filtered natural crops are `REAL` controls (`38` from `nat_group_12`, `1` from `nat_group_11`); no `FAKE` `< 20px` natural crops exist to measure FNR at `< 20px`.
2. Diagnostic classifier scores (`94.9%–97.4%` FP) reflect frozen `legacy` and `mild_70_30` behavior on real crowd crops without retraining or threshold tuning.
