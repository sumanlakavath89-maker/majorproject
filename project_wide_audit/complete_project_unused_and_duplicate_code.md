# Complete Project Unused, Duplicated & Outdated Code

| Item | Path | Classification | Details & Evidence |
|---|---|---|---|
| Duplicate Group Detector | `inference/group_inference.py` | **Duplicated / Superseded** | Older `GroupPhotoDeepfakeDetector` (`0.55` threshold, `faces`/`total_faces` schema). Replaced in app by `inference/group_photo_inference.py` (`web_demo.py#L54`, `main.py`), but still imported by `tests/test_inference.py#L43` and `test_group_detection.py#L21`. |
| Hardcoded Artifact Scripts | `generate_project_pdfs.py` (`#L41`), `ablation_study/run_ablation.py` (`#L530`) | **Outdated / Machine-Specific** | Hardcode `C:\Users\suman\.gemini\antigravity\brain\86286372-...`. |
| Root Manual Scripts | `check_test_scores.py`, `create_group_test_samples.py`, `test_group_detection.py`, `test_yunet_small.py` | **Ad-Hoc / Outdated** | Standalone dev scripts outside `tests/`; `test_group_detection.py` tests the superseded `group_inference.py`. |
| Early Experiment Suites | `ablation_study/`, `robustness_experiment/` | **Superseded Research** | Early Phase 4 experiments predating strict 5-fold LOPO pair-disjointness (`independent_pair_evaluation/`). |
| Leftover Temp Media | `dataset/source/original_sequences/youtube/raw/videos/tmpfm9fiu2q`, `outputs/demo_uploads/` (`81` files, `74.53 MB`) | **Unused / Leaked Artifacts** | Leftover download temp file + uncleaned web uploads caused by `BUG-001`. |
| Unused Endpoint | `POST /api/predict-group` (`inference/web_demo.py#L2386`) | **Unused by UI** | Frontend JS routes all uploads through `/api/predict`; `/api/predict-group` is only exercised by tests. |
| Untapped Adapters | `DFDCAdapter`, `DeeperForensicsAdapter` (`external_dataset_evaluation/dataset_adapters.py`) | **Ready / Unexecuted** | Implemented and unit-tested, awaiting local DFDC / DeeperForensics-1.0 datasets. |
