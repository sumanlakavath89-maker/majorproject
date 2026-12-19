# Complete Project Data Audit

## 1. Datasets Present & Verified
1. **FaceForensics++ (`c23` subset, single manipulation method `Deepfakes`):**
   - `dataset/source/original_sequences/youtube/c23/videos/`: `10` real `.mp4` videos (`183`, `253`, `469`, `481`, `585`, `599`, `672`, `720`, `866`, `878`).
   - `dataset/source/manipulated_sequences/Deepfakes/c23/videos/`: `10` fake `.mp4` videos (`5` bidirectional pairs: `183_253`, `469_481`, `585_599`, `672_720`, `866_878`).
   - `dataset/manifest.json` / `manifest.csv`: `160` crops (`96` train / `32` val / `32` test) used by `legacy` Phase 4.
   - `independent_pair_evaluation/extracted_faces/`: `640` crops (`32` frames × `20` videos) used across 5-fold LOPO experiments.
   - `video_level_robustness_evaluation/video_copies/`: `60` degraded copies (`compressed_mp4v`, `lowres_240p_mp4v`, `combined_severe_video`) + `2,560` extracted frames.
2. **Celeb-DF v2 (External Only, Official Test Split):**
   - Local path: `C:\Users\suman\Downloads\Celeb-DF-v2` (`6,529` total `.mp4` videos; official `List_of_testing_videos.txt` = `518` videos: `178` real [`108` `Celeb-real`, `70` `YouTube-real`], `340` fake [`Celeb-synthesis`]).
   - Adapter `CelebDFAdapter` (`external_dataset_evaluation/dataset_adapters.py#L97-L99`) correctly normalizes Celeb-DF's inverted `1=real / 0=fake` flag to `0=real / 1=deepfake`.
   - `518 / 518` readable, `16,576 / 16,576` frames extracted (`100.0%` coverage).
3. **Other Adapters (Ready, No Local Data Supplied):** `DFDCAdapter`, `DeeperForensicsAdapter` (`dataset_adapters.py#L135-L206`).
4. **Testing-Only Fixtures (Never Trained On):** `dataset/processed/**/demo_*.png` (`10` files), `dataset/group_samples/` (`5` files).
5. **Unused Artifact:** `dataset/source/original_sequences/youtube/raw/videos/tmpfm9fiu2q` (`1` leftover temp file).

---

## 2. Data Leakage & Integrity Audit
- **FF++ Phase 4 (`fusion/dataset.py#L105-L145`):** `verify_split_leakage()` confirms `0` pair/video overlap across `train` (`183_253, 469_481, 585_599`), `val` (`672_720`), `test` (`866_878`).
- **FF++ 5-Fold LOPO (`clean_degradation_balanced_evaluation/leakage_audit.json`, `video_level_robustness_evaluation/integrity_and_leakage_audit.json`):** `0` pair, source-video, or atomic-subject overlap across all `5` folds; SHA-256 hashes recorded for all `20` videos.
- **External Celeb-DF v2 (`external_integrity_audit.json`):** `0` SHA-256 overlap with FF++ `c23`, `0` duplicate paths, `0` duplicate hashes.
- **Deployment Ensemble Caveat:** The `mild_70_30` 5-fold ensemble in `inference/predictor.py` averages all 5 fold models, so it **must never** be used to evaluate the 5 FF++ pairs (only single-fold OOF models are leak-free on FF++).
