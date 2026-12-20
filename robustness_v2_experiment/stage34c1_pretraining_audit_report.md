# Stage 34C.1 — Independent Pre-Training Integrity Audit Report

**Status:** **ALL CHECKS PASSED (`PASS`) — READY FOR STAGE 34D TRAINING**  
**Scope:** Strictly read-only audit of `DeepfakeDetection/robustness_v2_experiment/`. Zero models trained, zero files regenerated, zero checkpoints/datasets/historical results modified.

---

## 1. PASS / FAIL Audit Summary

| Audit Check | Verified Evidence | Status |
| :--- | :--- | :---: |
| **1. All Four `(3456, 926)` Feature Caches & Row Alignment** | `clean_27group_features.npz`, `aug_e1_blur.npz`, `aug_e2_small_scale.npz`, `aug_e3_combined.npz` are all `(3456, 926)` `float32`, `nan=0`, `inf=0`, `exact_dup_rows=0`. Exact bit-for-bit parity confirmed: `Xc[:640] == X5` (`True`), `Xc[640:896] == X2` (`True`), `Xc[896:] == Xn` (`True`). `video_id` ↔ `label_int` consistency = `True` (`100%`). | **PASS** |
| **2. Train-Only Augmentation Isolation (`E1`/`E2`/`E3`)** | [augmentation_provenance_manifest.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/augmentation_provenance_manifest.csv) contains `10,368` rows (`3 × 3,456`), `excluded_from_val_test == True` for all rows, and `provenance_mismatches == 0` against `folds_27group.json` (every augmented sample's `allowed_train_folds` equals `train_mask` and never intersects `val_mask` or `test_mask`). | **PASS** |
| **3. Five-Fold Identity Separation & Class Balance** | `verify_identity_disjoint_folds()` confirmed `all_folds_leak_free == True` across all 5 folds (`27` groups, `54` actors, `108` videos, `3,456` frames), with exact `50:50` Real/Fake balance in every Train (`15–17` groups), Val (`5–6` groups), and Test (`5–6` groups) split. | **PASS** |
| **4. Zero Overlap with Locked External Test Sets** | `overlap_with_stage33c == []` (`0` of `54` actors overlap `64` Stage 33C actors); `overlap_with_celebdf_v2 == []` (`0` overlap with `518` Celeb-DF v2 videos). | **PASS** |
| **5. Reconciliation of `3,456` Crops vs. `2,816` New PNGs** | `robustness_v2_experiment/crops/new20/` (`2,560` PNGs) + `crops/pilot2/` (`256` PNGs) = **`2,816`** new PNGs, plus **`640`** pre-existing PNGs in `independent_pair_evaluation/extracted_faces/` referenced by `clean_27group_frames.csv` = **`3,456` total crops** (`missing_or_empty == 0`). | **PASS** |
| **6. NaN/Inf, Duplicates, & Manifest Consistency** | `0` NaN/Inf, `0` duplicate feature rows across all 4 matrices, `0` missing/empty crops, `0` label/manifest mismatches. | **PASS** |

---

## 2. Blockers
- **None.** All pre-training integrity gates pass cleanly. Waiting for user approval before proceeding to Stage 34D training and evaluation.
