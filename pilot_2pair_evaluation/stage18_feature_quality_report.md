# Stage 18 — Pilot Feature Quality & Integrity Audit Report

**Scope:** Strictly read-only quality and integrity audit of the Stage 17 2-pair FaceForensics++ (`Deepfakes`, `c23`) pilot features.  
**Important Distinction:** This audit evaluates **feature extraction integrity, numerical validity, class/pair balance, contract compatibility, and leakage risks**. It does **not** evaluate model detection performance (ROC-AUC, accuracy, FPR, FNR), which requires separate inference or cross-validation evaluation.

**Verdict:** **PASS WITH LIMITATIONS**

---

## 1. Inspected Artifacts

- [ffpp_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_features.npz)
- [ffpp_frames.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_frames.csv)
- Reference 5-pair contract: [feature_matrix.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/features/feature_matrix.npz)

---

## 2. Numerical Validity, Shapes, and Constant-Dimension Checks

| Array / Column | Shape | Dtype | NaN Count | Inf Count | Status |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `X` (fused 926D) | `(256, 926)` | `float32` | 0 | 0 | PASS |
| `geom_raw` | `(256, 2)` | `float32` | 0 | 0 | PASS |
| `ffpp_frames.csv` | `(256, 11)` | mixed | 0 (except `target_id` on originals, expected) | 0 | PASS |

### Separate Modality Distributions

| Modality / Feature | Mean | Std | Min | P5 | Median | P95 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FFT (`X[:, :158]`, 158D)** | 5.309034 | 3.245898 | 0.379563 | 1.642444 | 4.420351 | 11.751661 | 20.192934 |
| **ViT (`X[:, 158:]`, 768D)** | 0.002602 | 0.685887 | -3.257535 | -1.097371 | 0.000541 | 1.120836 | 3.436812 |
| `geom_raw[:, 0]` (`bbox_area`) | 29414.21 | 14505.64 | 11224.00 | 12513.00 | 28287.50 | 46780.50 | 51648.00 |
| `geom_raw[:, 1]` (`bbox_aspect`) | 0.749511 | 0.031687 | 0.665428 | 0.700193 | 0.747947 | 0.802654 | 0.843049 |

### Constant & Near-Constant Dimensions

| Modality | Zero-Std Dims | `std < 1e-6` | `std < 1e-3` | Min Dim Std | Median Dim Std | Max Dim Std |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FFT (158D)** | 0 | 0 | 0 | `2.594764e-01` | 0.367482 | 1.051924 |
| **ViT (768D)** | 0 | 0 | 0 | `1.671029e-02` | 0.445330 | 1.219815 |

---

## 3. Duplicate & Near-Duplicate Feature Row Analysis

- **Exact duplicate rows in `X`:** `0`
- **Combined 926D `X`:** `max_pairwise_cos_overall = 0.999604`, `min_pairwise_L2 = 2.272732` (median min L2 `4.746111`).
  - *Explanation:* Raw 926D cosine similarity is dominated by the positive-valued 158D radial log-power FFT spectrum (`mean = 5.31`, norm `~78`) over the zero-centered 768D ViT embeddings (`mean = 0.0026`, norm `~19`).
- **Separate modality checks:**
  - **FFT (158D):** `max_cos_all = 0.999935`, `max_cos_cross = 0.999927`, `min_L2_all = 0.928853`, `min_L2_cross = 0.977172` (expected shared radial 1/f power-spectrum shape across faces).
  - **ViT (768D):** `max_cos_all = 0.993970` (`0` rows `> 0.999`), `max_cos_cross = 0.984746` (`0` rows `> 0.99`), `min_L2_all = 1.940579`, `min_L2_cross = 3.041082`.
- **Conclusion:** No duplicate or collapsed near-duplicate frames are present.

---

## 4. Class Balance, Manipulation Directions, Per-Video & Per-Pair Statistics

- **Class balance:** `label_int = 0` (Real / `original`): `128` frames; `label_int = 1` (Fake / `Deepfakes`): `128` frames (`50% / 50%`).
- **Compression:** `c23` (`256` frames).
- **Identity groups:** `grp_339` (`128` frames), `grp_828` (`128` frames).
- **Both manipulation directions:** Present for both pairs (`339_392`, `392_339` and `828_830`, `830_828`).

| Video ID | Label | `pair_id` | `identity_group` | Frames (`uniq_f`) | Frame Index Range | FFT Mean (Std) | ViT L2 Norm Mean | BBox Area Mean (Std) | BBox Aspect Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `339` | `0` | `339` | `grp_339` | 32 (32) | `[22..434]` | 5.5558 (3.1765) | 19.403 | 46325.9 (1644.0) | 0.720 |
| `392` | `0` | `392` | `grp_339` | 32 (32) | `[74..1421]` | 5.0346 (2.9988) | 19.679 | 41156.2 (1754.6) | 0.775 |
| `339_392` | `1` | `339_392` | `grp_339` | 32 (32) | `[22..434]` | 5.4584 (3.1241) | 19.610 | 44640.0 (1627.1) | 0.710 |
| `392_339` | `1` | `392_339` | `grp_339` | 32 (32) | `[74..1421]` | 4.9257 (3.1057) | 19.947 | 42706.2 (1990.8) | 0.769 |
| `828` | `0` | `828` | `grp_828` | 32 (32) | `[15..303]` | 5.4855 (3.3246) | 18.474 | 17335.1 (721.1) | 0.767 |
| `830` | `0` | `830` | `grp_828` | 32 (32) | `[25..485]` | 5.2878 (3.4096) | 18.024 | 12935.3 (467.0) | 0.744 |
| `828_830` | `1` | `828_830` | `grp_828` | 32 (32) | `[15..303]` | 5.4728 (3.3406) | 18.457 | 17377.7 (638.0) | 0.766 |
| `830_828` | `1` | `830_828` | `grp_828` | 32 (32) | `[25..485]` | 5.2517 (3.4050) | 18.340 | 12837.3 (506.4) | 0.745 |

### Real vs. Fake & Group Summary
- `label=0` (`n=128`): `fft_mean=5.3409`, `fft_std=3.2375`, `vit_norm=18.8949`, `area_median=28467.0`, `asp_median=0.748`.
- `label=1` (`n=128`): `fft_mean=5.2771`, `fft_std=3.2540`, `vit_norm=19.0884`, `area_median=28287.5`, `asp_median=0.747`.
- **Feature-label alignment:** Every fake video's sampled `frame_index` grid matches its corresponding real video identically (`339_392 == 339`, `392_339 == 392`, `828_830 == 828`, `830_828 == 830`).

---

## 5. Compatibility with Existing 5-Pair 926D Feature Contract

Compared against [feature_matrix.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/features/feature_matrix.npz) (`(640, 926)`, `float32`):
- **5-Pair FFT (158D):** `mean=5.227933`, `std=3.155752`, `min=0.280748`, `max=20.865782`
  - Pilot vs. 5-Pair FFT centroid cosine similarity: **`0.999496`** (strongly aligned).
- **5-Pair ViT (768D):** `mean=0.000680`, `std=0.699010`, `min=-3.947140`, `max=3.376707`
  - Pilot vs. 5-Pair ViT centroid cosine similarity: **`0.741698`** (consistent scale/centering with expected identity/background variation).

---

## 6. Identity & Pair Leakage Risks When Combining Datasets

- **5-Pair atomic IDs:** `['183', '253', '469', '481', '585', '599', '672', '720', '866', '878']` (5 identity components).
- **Pilot 2-Pair atomic IDs:** `['339', '392', '828', '830']` (2 identity components).
- **Overlap (`video_id` or atomic `source_id`/`target_id`):** **`[]` (zero overlap)**.
- **Combined connected components:** `7` mutually disjoint identity groups (`[['183', '253'], ['469', '481'], ['585', '599'], ['672', '720'], ['866', '878'], ['339', '392'], ['828', '830']]`).

---

## 7. Warnings & Documented Limitations

1. **Schema Difference vs. Legacy Cache:** `ffpp_features.npz` stores `['X', 'geom_raw']` with metadata in `ffpp_frames.csv`, whereas `independent_pair_evaluation/features/feature_matrix.npz` stores `['X', 'y', 'stems', 'pair_ids', 'source_video_ids']` without `geom_raw`. Merging scripts must normalize schemas explicitly.
2. **Grouping Column (`pair_id` vs. `identity_group`):** In `ffpp_frames.csv`, original videos have `pair_id` equal to their own ID (e.g., `'339'`) rather than `'339_392'`. **Any combined train/val/test split must group by `identity_group`** (via `build_identity_disjoint_folds()`), never by `pair_id` or frame-level random sampling, to avoid identity leakage.
3. **Raw `bbox_area` Contract:** `geom_raw[:, 0]` stores raw pixel `bbox_area` (`11,224` to `51,648`). Any `vit_scale_residual` evaluation must transform it via `np.log(np.maximum(bbox_area, 1.0))` before `FeatureTransformPipeline.transform()`.
4. **Scale Variation Across Pairs:** `grp_339` faces are ~2.5–3.5× larger in pixel area (`~41k–46k px²`) than `grp_828` faces (`~13k–17k px²`), consistent with source video resolution/framing differences.
5. **Legacy Directory Layout Mismatch:** `scan_ffpp_dataset()` expects the standard FF++ folder layout (`original_sequences/youtube/...`, `manipulated_sequences/Deepfakes/...`) and returns 0 rows on `DeepfakeDetection/dataset/`.
6. **Pilot Sample Size:** 2 pairs (8 videos, 256 frames) validate pipeline quality and contract compatibility only; they are insufficient alone for generalization claims or retraining.

---

## 8. Final Verdict

**PASS WITH LIMITATIONS** — The Stage 17 pilot features pass all numerical, finite-value, non-constancy, non-duplication, class-balance, frame-alignment, 926D contract-compatibility, and zero-overlap checks. Documented limitations concern downstream schema alignment, mandatory `identity_group`-based splitting, raw `bbox_area` log-transformation for `vit_scale_residual`, and the 2-pair sample size.
