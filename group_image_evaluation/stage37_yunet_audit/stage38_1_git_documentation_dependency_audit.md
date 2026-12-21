# Stage 38.1 — Git Repository and Documentation Recovery Audit

**Repository:** `sumanlakavath89-maker/majorproject` (`DeepfakeDetection/`)  
**Status:** READ-ONLY AUDIT COMPLETE — Awaiting Explicit Approval (Zero Files Modified, Restored, Committed, or Pushed)

---

## 1. Exact Git Status Inventory (`DeepfakeDetection/`)

- **Modified tracked source files (`3`, Stage 37.2–37.7):**
  - `M inference/group_photo_inference.py`
  - `M inference/web_demo.py`
  - `M main.py`
- **Deleted tracked Markdown files (`14`, unstaged working-tree deletions `D`; all intact in `HEAD`):**
  - `FULL_PROJECT_REPORT.md` (last commit `ba1098a`, `2026-10-17`)
  - `README.md` (last commit `ba1098a`, `2026-10-17`)
  - `clean_degradation_balanced_evaluation/clean_degradation_balanced_report.md` (`caf18e9`, `2026-12-06`)
  - `cross_condition_feature_normalization/cross_condition_normalization_report.md` (`caf18e9`, `2026-12-06`)
  - `degradation_feature_shift_analysis/degradation_feature_shift_report.md` (`caf18e9`, `2026-12-06`)
  - `fft_dom_vit25_validation/fft_dom_vit25_validation_report.md` (`caf18e9`, `2026-12-06`)
  - `video_level_robustness_evaluation/video_level_robustness_report.md` (`caf18e9`, `2026-12-06`)
  - `pilot_2pair_evaluation/stage18_feature_quality_report.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage19_integration_audit.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage20_lopo_design.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage23_error_forensics.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage24_scale_identity_diagnostics.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage25_expanded_dataset_readiness.md` (`1ef1199`, `2026-12-19`)
  - `pilot_2pair_evaluation/stage26_url_verification.md` (`1ef1199`, `2026-12-19`)
- **Untracked Stage 37 tests & reports (`2` entries, `0.18 MB`):**
  - `tests/test_stage37_mixed_scale_yunet.py` (`0.01 MB`)
  - `group_image_evaluation/stage37_yunet_audit/` (`0.17 MB`)
- **Untracked data, feature caches, fold artifacts, videos & temp caches (`37` entries, `~1.22 GB` total):**
  - See Section 3 below.

---

## 2. Deleted-File Recovery Recommendations

All `14` deleted `.md` files remain intact in `HEAD` (`git checkout HEAD -- <file>` restores them without altering any other file):

| File(s) | Last Commit | Recommendation | Rationale |
|---|---|---|---|
| `README.md` | `ba1098a` | **Restore & Update** | Essential entry-point docs; update after restore to document `--model-mode {legacy,mild_70_30}`, Stage 37 abstention, and `imageio-ffmpeg`. |
| `FULL_PROJECT_REPORT.md` | `ba1098a` | **Restore (Historical) or Retire** | Reflects Oct 2026 Phases 2–5; superseded for Stages 27–38 by Stage 34F/38 reports. Restoring preserves historical continuity. |
| `clean_degradation_balanced_evaluation/...`, `cross_condition_...`, `degradation_feature_shift_...`, `fft_dom_vit25_...`, `video_level_robustness_...` (`5` reports) | `caf18e9` | **Restore from `HEAD`** | No newer duplicates exist in the working tree; required for complete historical audit trail. |
| `pilot_2pair_evaluation/stage{18,19,20,23,24,25,26}_*.md` (`7` reports) | `1ef1199` | **Restore from `HEAD`** | Documents the 2-pair pilot and Stage 26 EU2 URL manifest cited by Stages 33C and 34B.1. |

---

## 3. Untracked-File Classification (`~1.22 GB` Across `39` Entries)

| Category | Untracked Entries & Measured Sizes | Recommended Destination |
|---|---|---|
| **Source / Tests / Audit Reports (`0.18 MB`)** | `tests/test_stage37_mixed_scale_yunet.py` (`0.01 MB`), `group_image_evaluation/stage37_yunet_audit/` (`0.17 MB`) | **Commit to Git** |
| **Test Fixture Samples (`1.90 MB`)** | `dataset/group_samples/` (`1.90 MB`) | **Commit to Git (or keep tracked)** — required by `test_inference.py` and `test_mild_70_30_integration.py` |
| **Temp / Pytest Cache (`0.01 MB`)** | `.pytest_cache/` (`0.01 MB`) | **`.gitignore`** |
| **Generated Demo Outputs (`2.55 MB`)** | `outputs/group_detection/` (`2.55 MB`) | **`.gitignore`** |
| **Feature Caches (`.npz`, `~141 MB`)** | `clean_degradation_balanced_evaluation/features/` (`4.23 MB`), `degradation_aware_evaluation/features/` (`23.27 MB`), `external_dataset_evaluation/features/` (`56.68 MB`), `group_image_evaluation/stage33d_results/group_detected_features.npz` (`3.34 MB`), `h264_robustness_evaluation/features/*.npz` (`10.56 MB`), `identity_quality_bias_experiment/features_*.npz` (`4.24 MB`), `independent_pair_evaluation/features/` (`2.12 MB`), `robustness_v2_experiment/features/*.npz` (`54.11 MB` total), `video_level_robustness_evaluation/features/` (`9.00 MB`) | **`.gitignore` + External Storage** (regenerable from extraction scripts; too large for standard Git) |
| **Fold Pickles / Checkpoints (`~84.5 MB`)** | `clean_degradation_balanced_evaluation/folds/` (`14.89 MB`), `cross_condition_feature_normalization/folds/` (`15.27 MB`), `degradation_aware_evaluation/folds/` (`2.49 MB`), `improved_lopo_evaluation/folds/` (`2.64 MB`), `independent_pair_evaluation/folds/` (`19.80 MB`), `vit_debiasing_fusion_experiment/folds/` (`15.00 MB`), `robustness_v2_experiment/results/checkpoints/` (`14.44 MB`) | **`.gitignore` + External Storage / Git LFS** (`.gitignore` already ignores `*.pt`, but not `*/folds/` `.pkl` files) |
| **Downloaded Videos, Frames & Crops (`~1,026 MB`)** | `group_image_evaluation/staging_ffpp_c23/` (`208.83 MB`), `group_image_evaluation/scenes/` (`42.29 MB`), `group_image_evaluation/natural_real_controls/` (`3.75 MB`), `group_image_evaluation/zero_face_controls/` (`1.17 MB`), `h264_robustness_evaluation/videos/` (`16.08 MB`), `independent_pair_evaluation/extracted_faces/` (`40.68 MB`), `robustness_v2_experiment/crops/` (`172.14 MB`), `robustness_v2_experiment/staging_ffpp_c23/` (`145.81 MB`), `video_level_robustness_evaluation/extracted_frames/` (`153.95 MB`), `video_level_robustness_evaluation/video_copies/` (`243.01 MB`) | **`.gitignore` + External Storage** (FF++ license forbids redistribution; never commit to public GitHub) |
| **Generated Figures (`1.76 MB`)** | `external_dataset_evaluation/figures/` (`1.76 MB`) | **`.gitignore`** (regenerable) |

### Existing `.gitignore` Gaps
`DeepfakeDetection/.gitignore` (`81` lines) ignores `dataset/raw/*`, `dataset/processed/*`, `outputs/fourier/`, `outputs/vit/`, `outputs/demo_uploads/`, and `*.pt` (with exceptions for `best_checkpoint.pt` and `ablation_study/results/checkpoints/*.pt`), **but does not cover** `*.npz`, `*.mp4`, `*.avi`, `.pytest_cache/`, `*/folds/`, `*/features/`, `*/crops/`, `*/extracted_frames/`, `*/extracted_faces/`, `*/staging_ffpp_c23/`, `*/video_copies/`, or `outputs/group_detection/`.

---

## 4. Dependency Lock & Clean-Environment Reproducibility

| Package | `requirements.txt` (Current) | Tested Environment (`Python 3.14.6`) | Compatibility Risk |
|---|---|---|---|
| `opencv-python` | `>=4.8.0` | `5.0.0.93` | OpenCV 5.x DNN backend emits `setPreferableTarget` warnings; YuNet works. |
| `numpy` | `>=1.24.0` | `2.5.3` | NumPy 2.x ABI differences with older binaries. |
| `pillow` | `>=10.0.0` | `12.3.0` | Compatible. |
| `pandas` | `>=2.0.0` | `3.0.6` | Pandas 3.x Copy-on-Write / API changes. |
| `scikit-learn` | `>=1.3.0` | `1.9.1` | **Pickle risk:** `StandardScaler` `.pkl` files may fail/warn across major sklearn versions. |
| `matplotlib` | `>=3.7.0` | `3.11.2` | Compatible. |
| `tqdm` | `>=4.66.0` | `4.70.1` | Compatible. |
| `scipy` | `>=1.10.0` | `1.18.1` | Compatible. |
| `torch` | `>=2.0.0` | `2.14.1` (CPU) | Compatible. |
| `torchvision` | `>=0.15.0` | `0.29.1` (CPU) | Compatible. |
| `imageio-ffmpeg` | **Missing** | `0.8.2` | **Required** for H.264 `libx264` evaluation; missing from `requirements.txt`. |

**Recommendation:**
1. Add `imageio-ffmpeg>=0.8.2` to `requirements.txt`.
2. Add a pinned `requirements-lock.txt` containing the exact 11 `==` pins above (`Python 3.14.6` tested baseline) so a clean `venv` reproduces the exact `StandardScaler` and `torch`/`cv2` behavior without `InconsistentVersionWarning`.

---

## 5. Proposed Remediation Order (Awaiting Explicit Approval)

1. **Restore deleted tracked `.md` files from `HEAD`** (`git checkout HEAD -- README.md FULL_PROJECT_REPORT.md ...`) so no historical documentation is lost.
2. **Update `README.md`** to document `--model-mode`, Stage 37 abstention statuses, and `requirements-lock.txt`.
3. **Update `.gitignore`** to ignore `.pytest_cache/`, `*.npz`, `*.mp4`, `*/folds/`, `*/features/`, `*/crops/`, `*/extracted_frames/`, `*/extracted_faces/`, `*/staging_ffpp_c23/`, `*/video_copies/`, `outputs/group_detection/`, and `external_dataset_evaluation/figures/`.
4. **Update `requirements.txt` & create `requirements-lock.txt`** with exact `==` pins including `imageio-ffmpeg==0.8.2`.
5. **Re-run all `50/50` tests** after restoration/docs updates, then **stage & commit only** source (`inference/`, `main.py`), tests (`tests/`), docs/configs (`README.md`, `.gitignore`, `requirements*.txt`), and Stage 37/38 reports.

---

## 6. Files That Must NOT Be Modified or Deleted

- `outputs/fusion/checkpoints/best_checkpoint.pt` and `ablation_study/results/checkpoints/*.pt` / `scalers*.pkl`
- `models/face_detection_yunet.onnx`
- All Stage 34 frozen evidence (`robustness_v2_experiment/stage34*`, `results/*`, `stage34e_analysis/*`)
- All Stage 33C manifests and evaluation reports (`group_image_evaluation/group_gt_manifest.json`, `stage33d_results/*`, `stage33d1_audit/*`)
- All `FF++` / `Celeb-DF` source videos and caches (keep locally, never commit to GitHub)
