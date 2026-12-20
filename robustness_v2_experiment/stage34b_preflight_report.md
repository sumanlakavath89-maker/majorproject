# Stage 34B — Robustness V2 Execution Preflight Report

**Status:** **PREFLIGHT COMPLETE (Strictly Read-Only on All Existing Artifacts)**  
**Safeguards:** No training, no dataset extraction, no downloads, no threshold changes, and no modifications to existing checkpoints/scalers/files.

---

## 1. Verified Cached 926D Features & Reusable Leak-Free Partitions

| Cached Artifact | Shape & Dtype | Finite | Rows | Reusable Role in V2 |
| :--- | :---: | :---: | ---: | :--- |
| [feature_matrix.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/features/feature_matrix.npz) (`5-pair`) | `(640, 926)` `float32` | `True` | 640 | **Train / Val Clean Pool** (`10` actors, `5` groups) |
| [ffpp_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_features.npz) (`2-pair pilot`) | `(256, 926)` `float32` | `True` | 256 | **Train / Val Clean Pool** (`4` actors, `2` groups) |
| [group_detected_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/group_image_evaluation/stage33d_results/group_detected_features.npz) | `(1012, 926)` `float32` | `True` | 1,012 | **Locked Group Test Set** (`64` Stage 33C actors + natural + 0-face) |
| [external_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/external_dataset_evaluation/features/external_features.npz) | `(16576, 926)` `float32` | `True` | 16,576 | **Locked External Test Set** (`518` Celeb-DF v2 videos) |

- **Partition Overlap Check:**
  - `(5-pair + 2-pair)` (`14` actors) ∩ `Stage 33C` (`64` actors) = **`[]` (`0` overlap)**
  - `(5-pair + 2-pair)` (`14` actors) ∩ `Celeb-DF v2` (`518` videos) = **`[]` (`0` overlap)**
- **Note on Augmentation:** `E1`, `E2`, and `E3` augmentations **must** be applied to the **224×224 RGB face crops (or raw crops before resize)** *before* FFT+ViT extraction, and **strictly on training-fold samples only** (never on validation or locked test sets).

---

## 2. Controlled Experiment Specifications (`E1`–`E6`)

1. **`E1` (`+MultiBlurAug`):** Apply `cv2.GaussianBlur` (`sigma ∈ {0.8, 1.5, 2.5}`) to `30%` of training-fold crops (`70%` clean / `30%` blur), keeping all other hyperparameters identical to `mild_70_30`.
2. **`E2` (`+SmallScaleAug`):** Downscale training-fold crops to `target_min_dim ∈ {24, 32, 48 px}` (`INTER_AREA`) then upsample to `224×224` (`LANCZOS`) on `30%` of training-fold crops (`70%` clean / `30%` small-scale).
3. **`E3` (`+CombinedScaleBlurAug`):** `70%` clean / `30%` degraded split evenly across `E1` blur, `E2` small-scale, and JPEG `Q ∈ {30, 50, 75}`.
4. **`E4` (`ModalityWeightSweep`, Controlled):** Uses **identical `E3` extracted features, identical identity-disjoint folds, and identical `SEED = 42`**, varying only FFT/ViT weighting (`50/50`, `25/75`, `ViT-only`).
5. **`E5` (`ValidationTempCalibration`):** Fits scalar temperature $T > 0$ via NLL minimization on **validation-fold logits only**, keeping the classification **threshold fixed at `0.50`** on $p = \sigma(z / T)$.
6. **`E6` (`LOW_QUALITY` Abstention & Coverage):** Flags faces with `min(w, h) < 32 px` or `Laplacian_var < 50.0` as `LOW_QUALITY` abstentions. Reports `coverage = n_predicted / n_total`, `abstained_count`, `selective_bal_acc`, `selective_fpr`, and `selective_fnr` separately — **never** counting abstentions as correct predictions.

---

## 3. Measured CPU Throughput, Storage & Runtime Estimates

- **Non-Training CPU Benchmark (`16` random `224×224×3` crops):**
  - `FFT + preprocessing`: `0.135 s` (`0.008 s/crop`)
  - `ViT-B/16` `[CLS]` (`batch=16`, CPU): `2.076 s` (`0.130 s/crop`)
  - **Total:** **`2.210 s` for `16` crops = `0.138 s/crop`** (`~7.2 crops/s` once crops are in memory).
- **Estimated Storage (`robustness_v2_experiment/`):**
  - `7`-group (`896` frames) augmented feature caches (`E1`, `E2`, `E3`): `~10–15 MiB` total.
  - Checkpoints, scalers, logs, and CSVs (`E1–E5`): `~25 MiB` total.
- **Estimated Runtime (CPU):**
  - Extracting `E1 + E2 + E3` crops (`3 × 896 = 2,688` crops) on `7`-group Train/Val: **`~6.2 minutes`** (plus `~2–3 min/experiment` training; total `< 25 minutes` for `E1–E6`!).
  - *(Optional expansion with 15–20 additional disjoint `filelist.json` pairs adds `~30–45 minutes` for video decoding + YuNet extraction.)*

---

## 4. Execution Checklist & Reproducibility Plan

1. Fix `SEED = 42` across `random`, `numpy`, and `torch`.
2. Verify `verify_identity_disjoint_folds()` passes (`0` overlap) before any fold training.
3. Cache `E1`, `E2`, `E3` training-augmented feature matrices deterministically under `robustness_v2_experiment/features/`.
4. Train `E1–E4` and calibrate `E5` strictly within each fold (zero test-set touch).
5. Evaluate all `B0–B2` and `E1–E6` on locked `Stage 33C` `(1012, 926)` and `Celeb-DF v2` `(16576, 926)` caches with `2,000`-replicate identity-clustered 95% CIs.
