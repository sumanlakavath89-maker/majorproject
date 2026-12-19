# Stage 20 — Seven-Group Identity-Disjoint LOPO Evaluation Runner Design

**Scope:** Architecture and execution design for a manifest-driven 7-group identity-disjoint Leave-One-Pair-Out (LOPO) evaluation runner combining the existing 5-pair FF++ cache (`640` frames) and the Stage 17 2-pair pilot cache (`256` frames).  
**Read-Only Design:** No code was modified, no datasets were combined, no models were trained, and no historical results were altered.

**Verdict:** **PASS WITH LIMITATIONS**

---

## 1. Inspected Baseline Architecture & Findings

- [fold_config.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/fold_config.py): Hardcodes 5 pairs in `APPROVED_FOLDS` (`183_253`, `469_481`, `585_599`, `672_720`, `866_878`).
- [run_lopo_evaluation.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/run_lopo_evaluation.py) & [run_improved_lopo.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/improved_lopo_evaluation/run_improved_lopo.py): Consume `independent_pair_evaluation/features/feature_matrix.npz` and `APPROVED_FOLDS` directly; cannot run 7 groups without modification.
- [ffpp_manifest.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/preprocessing/ffpp_manifest.py): Provides `build_identity_disjoint_folds()` and `verify_identity_disjoint_folds()`, which support `n_folds=7` once missing `target_id` values on original videos are normalized.
- Stage 19 confirmed `896` total frames (`448` Real, `448` Fake) across `7` mutually disjoint `128`-frame identity groups (`grp_183`, `grp_339`, `grp_469`, `grp_585`, `grp_672`, `grp_828`, `grp_866`).

---

## 2. Manifest-Driven 7-Fold Evaluation Design

### A. Unified In-Memory / Isolated Cache Loader
Create an isolated runner under a new directory (e.g., `DeepfakeDetection/pilot_2pair_evaluation/run_seven_group_lopo.py`) that reads **both caches read-only** without overwriting `independent_pair_evaluation/` or `improved_lopo_evaluation/`:
1. Load `independent_pair_evaluation/features/feature_matrix.npz` (`X5` `(640, 926)`, `y5`, `pair_ids`, `source_video_ids`, `stems`) and normalize into the unified manifest schema:
   - `identity_group = f"grp_{min(a, b)}"` from `pair_id`.
   - `source_id`, `target_id` parsed from `source_video_id`.
2. Load `pilot_2pair_evaluation/features/ffpp_features.npz` (`X2` `(256, 926)`) and `ffpp_frames.csv` (`label_int`, `video_id`, `source_id`, `target_id`, `pair_id`, `identity_group`, `frame_index`).
3. Concatenate `X = np.vstack([X5, X2]).astype(np.float32)` (`(896, 926)`) and unified metadata `manifest_df` (`896` rows).

### B. 7-Fold Identity-Disjoint Schedule (`n_folds=7`)
Call `build_identity_disjoint_folds(manifest_df, n_folds=7, seed=42)`:
- **7 folds**, each with:
  - **Train:** `5` identity groups = `640` frames (`320` Real, `320` Fake)
  - **Validation:** `1` identity group = `128` frames (`64` Real, `64` Fake)
  - **Held-Out Test:** `1` identity group = `128` frames (`64` Real, `64` Fake)
- Every identity group is evaluated **once as Test** and **once as Validation**, yielding `896` pooled out-of-fold (OOF) predictions.

---

## 3. Missing `target_id` Normalization & Strict Leakage Verification

- **Fix for Stage 19 Blocker (`target_id` on originals):**  
  In `ffpp_manifest.py` (`verify_identity_disjoint_folds()`, line 213), `_ids()` includes `sub["target_id"].astype(str)`. When `ffpp_frames.csv` is read from disk, original videos have `target_id = NaN` (or `""`), causing `"nan"` / `""` to appear in all splits and fail with `AssertionError`.
  - **Design rule:** Normalize `target_id` on original videos (`df["target_id"] = df["target_id"].fillna(df["source_id"]).replace("", np.nan).fillna(df["source_id"]).astype(str)`) before calling `verify_identity_disjoint_folds()`, and/or patch `_ids()` in `ffpp_manifest.py` to ignore empty/`nan` tokens.
- **Pre-training assertions per fold:**
  1. `verify_identity_disjoint_folds(folds, manifest_df)` passes with `all_leak_free == True`.
  2. Zero overlap across `(train, val, test)` in atomic actor IDs (`source_id`, `target_id`), `video_id`, `identity_group`, and `frame_index` keys (`video_id + frame_index`).

---

## 4. Train / Validation / Test Preprocessing Isolation

Replicate the exact leak-free fold preprocessing from [run_improved_lopo.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/improved_lopo_evaluation/run_improved_lopo.py#L97-L448):
1. **Per-sample modality normalization (stateless across samples):** Apply `normalize_sample_modalities(X)`:
   - `FFT (158D)`: per-sample zero-mean, unit-std (`std + 1e-6`).
   - `ViT (768D)`: per-sample unit L2 norm (`norm + 1e-6`).
2. **Fold-isolated `StandardScaler` fitting (Train-only):**
   - Fit `sc_raw_fft`, `sc_raw_vit`, `sc_norm_fft`, and `sc_norm_vit` **strictly on `X[train_mask]`**.
   - Transform `val_mask` and `test_mask` using only the train-fitted scalers.
   - Apply modality variance balancing: `Xf_n / sqrt(158.0)` and `Xv_n / sqrt(768.0)` before concatenating into the `926`-d fusion input.
3. **Hyperparameter & threshold selection (Validation-only):**
   - Select `LogisticRegression` `C` from `C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]` by minimum validation LogLoss.
   - Select early-stopping checkpoint for `BalancedLayerNormFusionMLP` strictly on validation loss/AUC, and calibrate `tau_y` via `select_youden_threshold(y_val, p_val)`. Never touch `test_mask` during fitting or calibration.

---

## 5. Reuse of Existing FFT + ViT Fusion Architecture

Reuse existing components directly (zero architectural changes):
- **Linear baselines:** `reg_fft`, `reg_vit`, `reg_balanced_fusion` (`sklearn.linear_model.LogisticRegression`).
- **Neural fusion model:** `BalancedLayerNormFusionMLP(in_features=926, hidden_dims=(128, 32), dropout=0.5)` from `improved_lopo_evaluation/run_improved_lopo.py` (`LayerNorm -> GELU -> Dropout -> Linear`), trained with fixed `SEED = 42`.
- **Isolated outputs:** Save 7-fold checkpoints, scalers, and metrics exclusively under `DeepfakeDetection/pilot_2pair_evaluation/lopo_7group_results/` (never overwriting `improved_lopo_evaluation/` or `outputs/`).

---

## 6. Metrics & Comparison Protocol Against 5-Pair Results

- **Per-fold & Macro-group (`G = 7`) metrics:** Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, FNR, LogLoss, Brier Score, and ECE using `independent_pair_evaluation/metrics_and_stats.py` at fixed `threshold = 0.50` and validation-calibrated `tau_y`.
- **Pooled OOF (`N = 896`) & Video-level (`V = 28` videos) metrics:** Compute pooled frame-level OOF metrics alongside video-level mean-aggregated probabilities (`28` videos: `14` real, `14` fake).
- **Comparison Protocol (Non-Mixing Rule):**
  - Report **Original 5-Pair LOPO (`N = 640`, `G = 5`)** and **Expanded 7-Group LOPO (`N = 896`, `G = 7`)** side-by-side in separate columns/tables.
  - Also report the **5-pair subset inside the 7-group OOF** (`640` frames) vs. the **2 new pilot pairs** (`256` frames) to measure whether adding 2 pairs improves generalization on the original 5 pairs.
  - Never pool 5-pair and 7-pair OOF predictions into a single blended metric.

---

## 7. Proposed Implementation Files & Required Tests

### Implementation Files (Future Stage — Not Created Yet)
1. `DeepfakeDetection/pilot_2pair_evaluation/run_seven_group_lopo.py` — Manifest adapter, 7-fold leak-free LOPO runner, isolated scaler/model training, OOF/per-group/video-level reporting.
2. *(Optional narrow fix)* `DeepfakeDetection/preprocessing/ffpp_manifest.py` — Ignore empty/`nan` `target_id` values in `verify_identity_disjoint_folds()`.
3. `DeepfakeDetection/tests/test_seven_group_lopo.py` — Unit & regression tests.

### Required Pre-Run Tests
1. **Schema & `target_id` normalization test:** Confirm unified `manifest_df` has `896` rows, `448:448` class balance, `7` `identity_group`s, and zero `"nan"`/`""` `target_id` leakage errors.
2. **7-Fold disjointness test:** Assert `verify_identity_disjoint_folds()` passes with zero overlap across all 7 folds.
3. **Preprocessing isolation test:** Assert `StandardScaler` mean/var in fold `k` equals `X[train_mask]` statistics only (not `val_mask` or `test_mask`).
4. **Architecture & parity smoke test:** Confirm `BalancedLayerNormFusionMLP` forward pass accepts `(B, 926)` and produces finite probabilities in `[0, 1]`.
5. **Non-mutation guard test:** Verify hashes/timestamps of `independent_pair_evaluation/` and `improved_lopo_evaluation/` remain unchanged.

---

## 8. Implementation Risks, Scientific Limitations & Final Verdict

- **Implementation Risks:**
  1. Unnormalized `target_id` (`NaN`/`""`) on original videos triggers false leakage assertions in `verify_identity_disjoint_folds()`.
  2. Grouping by `pair_id` instead of `identity_group` leaks original videos across folds (`339` vs `339_392`).
  3. Accidentally writing checkpoints into `improved_lopo_evaluation/` would overwrite historical 5-pair artifacts; output paths must be strictly isolated.
- **Scientific Limitations:**
  1. `G = 7` identity groups (`df = 6`) remains underpowered for asymptotic cluster-level statistical significance (`G >= 30–50` recommended).
  2. All 7 pairs represent only `Deepfakes` + `c23` (no `Face2Face`, `FaceSwap`, `NeuralTextures`, or `c40` coverage).
  3. Frame-level pooled `N = 896` metrics treat 32 correlated frames per video as observations; video-level (`V = 28`) and group-level (`G = 7`) summaries must be reported alongside pooled OOF.
- **Verdict:** **PASS WITH LIMITATIONS** — The 7-group identity-disjoint LOPO runner design is cleanly specified, leak-free, and directly reuses the existing `BalancedLayerNormFusionMLP` and `normalize_sample_modalities()` pipeline, subject to the `target_id` normalization fix, strict output isolation, and documented `G = 7` / single-method statistical limitations.
