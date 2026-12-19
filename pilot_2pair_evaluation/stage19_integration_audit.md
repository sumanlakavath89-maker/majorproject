# Stage 19 — Read-Only Integration Audit: Existing 5-Pair FF++ & New 2-Pair Pilot

**Scope:** Strictly read-only audit of combining the existing 5-pair FF++ (`c23`, `Deepfakes`) feature cache with the Stage 17 2-pair pilot feature cache.  
**No files were combined or rewritten, no models were trained, and no code or historical results were modified.**

**Verdict:** **PASS WITH LIMITATIONS**

---

## 1. Inspected Artifacts & Code

- **Existing 5-pair cache:**
  - [feature_matrix.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/features/feature_matrix.npz) — `X` `(640, 926)` `float32`, `y` `(640,)` `int64`, `stems`, `pair_ids`, `source_video_ids`
  - [frame_manifest.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/frame_manifest.csv) — `(640, 13)` with `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`, `frame_index`, `pair_id`, `source_video_id`, `true_label`
- **New 2-pair pilot cache:**
  - [ffpp_features.npz](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_features.npz) — `X` `(256, 926)` `float32`, `geom_raw` `(256, 2)` `float32`
  - [ffpp_frames.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_frames.csv) — `(256, 11)` with `compression`, `manipulation_type`, `label_int`, `video_id`, `source_id`, `target_id`, `pair_id`, `identity_group`, `frame_index`, `bbox_area`, `bbox_aspect`
- **Evaluation & folding code:**
  - [run_lopo_evaluation.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/run_lopo_evaluation.py)
  - [run_improved_lopo.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/improved_lopo_evaluation/run_improved_lopo.py)
  - [ffpp_manifest.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/preprocessing/ffpp_manifest.py)

---

## 2. Unified 926D Feature Representation & Schema Compatibility

- **Combined Dimensions:** `640 + 256 = 896` frames × `926` features (`158` FFT + `768` ViT `[CLS]`, both `float32`), `28` videos (`14` original, `14` manipulated `Deepfakes` `c23`), `448` Real (`0`) / `448` Fake (`1`).
- **7 Disjoint Identity Components:** Every group has exactly `128` frames (`64` real, `64` fake, `4` videos × `32` frames):
  - `grp_183`: `['183', '183_253', '253', '253_183']` (legacy)
  - `grp_469`: `['469', '469_481', '481', '481_469']` (legacy)
  - `grp_585`: `['585', '585_599', '599', '599_585']` (legacy)
  - `grp_672`: `['672', '672_720', '720', '720_672']` (legacy)
  - `grp_866`: `['866', '866_878', '878', '878_866']` (legacy)
  - `grp_339`: `['339', '339_392', '392', '392_339']` (pilot)
  - `grp_828`: `['828', '828_830', '830', '830_828']` (pilot)
- **Leakage Verification:** Zero overlap in `video_id` or atomic actor IDs (`183, 253, 469, 481, 585, 599, 672, 720, 866, 878` vs. `339, 392, 828, 830`).

---

## 3. Proposed 7-Group Identity-Disjoint Fold Design

Simulating `preprocessing.ffpp_manifest.build_identity_disjoint_folds(comb, n_folds=7, seed=42)` and `verify_identity_disjoint_folds()` (with `target_id` normalized on originals) confirms **7-fold identity-disjoint LOPO is feasible and perfectly balanced**:

| Fold | Train Groups (5 Groups, 640 Frames, 320:320) | Val Group (128 Frames, 64:64) | Test Group (128 Frames, 64:64) | Leak-Free |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `grp_183, grp_339, grp_672, grp_828, grp_866` | `grp_469` | `grp_585` | Yes |
| 2 | `grp_183, grp_339, grp_585, grp_672, grp_828` | `grp_866` | `grp_469` | Yes |
| 3 | `grp_183, grp_339, grp_469, grp_585, grp_828` | `grp_672` | `grp_866` | Yes |
| 4 | `grp_183, grp_469, grp_585, grp_828, grp_866` | `grp_339` | `grp_672` | Yes |
| 5 | `grp_183, grp_469, grp_585, grp_672, grp_866` | `grp_828` | `grp_339` | Yes |
| 6 | `grp_339, grp_469, grp_585, grp_672, grp_866` | `grp_183` | `grp_828` | Yes |
| 7 | `grp_339, grp_469, grp_672, grp_828, grp_866` | `grp_585` | `grp_183` | Yes |

*(Note: Using `n_folds=5` on 7 groups creates uneven train/val/test sizes of 384–640 / 128–256 / 128–256 frames, making `n_folds=7` the preferred design.)*

---

## 4. Required Adapters & Identified Blockers

1. **Blocker — `verify_identity_disjoint_folds()` Empty/`NaN` `target_id` Bug:**  
   In [ffpp_manifest.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/preprocessing/ffpp_manifest.py#L212-L227), `_ids()` runs `set(sub["target_id"].astype(str))`. Original videos have `target_id = ""` (or `NaN` when reloaded from `ffpp_frames.csv`), which appears in all splits and triggers `AssertionError: Leakage detected in fold 1: ids=['']` (or `['nan']`).  
   *Required fix/adapter:* Fill empty/`NaN` `target_id` with `source_id` (or exclude empty/`NaN` entries in `_ids()`) before calling `verify_identity_disjoint_folds()`.
2. **Blocker — Hardcoded 5-Pair LOPO Runners:**  
   `run_lopo_evaluation.py` and `run_improved_lopo.py` import `APPROVED_FOLDS` from `independent_pair_evaluation/fold_config.py` (5 hardcoded pairs) and load `feature_matrix.npz` directly. Combining 7 groups requires a dedicated manifest-driven runner using `build_identity_disjoint_folds(..., n_folds=7)`.
3. **Adapter — `pair_id` vs. `identity_group` Normalization:**  
   Legacy `feature_matrix.npz` tags originals with the pair ID (`183_253`), whereas `ffpp_frames.csv` tags originals with their single video ID (`339`). A combined loader must split exclusively on `identity_group` (`grp_<min_id>`).
4. **Adapter — `geom_raw` Reconstruction (if `vit_scale_residual` is included):**  
   `feature_matrix.npz` omits `geom_raw`, but `independent_pair_evaluation/frame_manifest.csv` provides `bbox_w` and `bbox_h`, allowing `bbox_area = bbox_w * bbox_h` and `bbox_aspect = bbox_w / bbox_h` to be reconstructed (applying `np.log(np.maximum(bbox_area, 1.0))` before `FeatureTransformPipeline.transform()`).

---

## 5. Limitations & Final Verdict

- **Limitations:**
  - `G = 7` identity groups (`df = 6`) remains statistically underpowered for asymptotic cluster-level inference (`G >= 30–50` recommended).
  - Both datasets cover only `Deepfakes` + `c23` (no `Face2Face`, `FaceSwap`, `NeuralTextures`, or `c40` yet).
  - Historical 5-pair LOPO results and 7-pair LOPO results must be kept strictly separate.
- **Verdict:** **PASS WITH LIMITATIONS** — The 5-pair and 2-pair caches share an identical 926D feature contract, form 7 mutually disjoint 128-frame identity groups (`896` frames, `448:448` balance), and support a leak-free 7-fold LOPO design once the `target_id` adapter and a 7-group runner are used.
