# Stage 33C — Leak-Free Group Image Dataset Preparation Report

**Status:** **COMPLETE & VERIFIED** — All `127` images and `1,058` face annotations pass readability, bounding-box, and zero-leakage checks.  
**Scope:** Dataset preparation only. No models were trained or modified, no checkpoints/scalers/historical results were altered, and nothing was pushed to GitHub.

---

## 1. Deliverables (`DeepfakeDetection/group_image_evaluation/`)

- **Scripts:**
  - [prepare_sources.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/prepare_sources.py) (resumable source acquisition)
  - [build_group_dataset.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/build_group_dataset.py) (scene compositing, degradation generation, audits)
- **Manifests & Audits:**
  - [group_gt_manifest.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/group_gt_manifest.json) (`127` images, `1,058` faces)
  - [source_license_manifest.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/source_license_manifest.csv) & [download_audit.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/download_audit.json)
  - [leakage_audit.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/leakage_audit.json)
  - [annotation_integrity_report.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/annotation_integrity_report.json)

---

## 2. Source Acquisition & License Verification

| Source Category | Acquired / Expected | Failures | Source & License |
| :--- | :---: | :---: | :--- |
| Unseen Stage 26 FF++ Pairs (`c23`, `original` + `Deepfakes`) | `128 / 128` videos (`32` pairs, `64` actors) | `0` | Official FF++ EU2 (`Academic Non-Commercial Terms`), verified byte-for-byte |
| Genuine Natural Multi-Face Photos (`natural_real_control`) | `12 / 12` images | `0` | Wikimedia Commons `1280px` CDN (`CC0` / `Public domain` metadata verified) |
| Zero-Face Control Images (`zero_face_control`) | `5 / 5` images | `0` | Wikimedia Commons `1280px` CDN (`CC0` / `Public domain` metadata verified, `0` YuNet faces) |

---

## 3. Dataset Statistics (Synthetic vs. Natural Clearly Separated)

| Category | Images | Density Breakdown | Scene Types | Total Faces | Labels (`REAL` / `DEEPFAKE`) |
| :--- | ---: | :--- | :--- | ---: | :---: |
| **`synthetic_base`** | **50** | `2–5`: 20, `6–10`: 18, `10+`: 12 | `all_real`: 16, `all_fake`: 17, `mixed`: 17 | **346** | `174` / `172` |
| **`synthetic_degraded`** | **60** | `2–5`: 24, `6–10`: 18, `10+`: 18 | `all_real`: 18, `all_fake`: 18, `mixed`: 24 | **420** | `252` / `168` |
| **`natural_real_control`** | **12** | `6–10`: 1, `10+`: 11 | `natural_all_real`: 12 | **292** | `292` / `0` |
| **`zero_face_control`** | **5** | `0`: 5 | `zero_face`: 5 | **0** | `—` |
| **Grand Total** | **127** | — | — | **1,058** | **`718` / `340`** |

- **Degradation Breakdown (`60` variants):** `small_face` (`10`), `blur` (`10`), `occlusion` (`10`), `jpeg_q75` (`10`), `jpeg_q50` (`10`), `jpeg_q30` (`10`).
- **Source Panels:** `128 / 128` unseen FF++ `c23` videos yielded clean face panels; `117` distinct source videos and all `64` unique unseen actors appear across the synthetic scenes (with zero repeated `identity_group` inside any single scene).

---

## 4. Leakage & Annotation-Integrity Verification

- **Leakage Audit (`leakage_audit.json`):**
  - `n_synthetic_unique_actors`: `64`
  - `overlap_with_5pair_videos`: `[]` (`0`)
  - `overlap_with_5pair_actors`: `[]` (`0`)
  - `overlap_with_2pair_pilot_actors`: `[]` (`0`)
  - **`zero_leakage_verified`: `true`**
- **Integrity Audit (`annotation_integrity_report.json`):**
  - `total_images`: `127`, `unreadable_images`: `[]`
  - `total_faces`: `1,058`, `bbox_or_label_errors`: `[]`
  - **`all_checks_passed`: `true`**

---

## 5. Unresolved Limitations
1. **Natural Photo Bounding Boxes:** The `12` genuine natural multi-face photos (`292` faces) have `yunet_assisted_pending_manual_review` bounding boxes (whereas synthetic scenes have `exact_synthetic_compositing` GT boxes). Natural-photo results should therefore be reported separately and used primarily for **false-positive / all-real scene specificity** rather than YuNet detection recall unless manually reviewed.
2. **Natural Photo Density Distribution:** `11` of the `12` Wikimedia CC0 group photos fall in the `10+` density tier (`1` in `6–10`, `0` in `2–5`), so `2–5` face coverage comes from the synthetic suite (`20` base + `24` degraded scenes).
