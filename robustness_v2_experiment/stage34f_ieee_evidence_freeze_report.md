# Stage 34F — Final Research Evidence Freeze & IEEE Paper Readiness Audit

**Status:** **READY WITH DOCUMENTED LIMITATIONS (`PASS`)**  
**Scope:** Strictly read-only evidence freeze across Stages 33C, 33D, 33D.1, 34C, 34C.1, 34D, 34D.1, and 34E. Zero models trained, zero thresholds tuned, zero files altered, and paper not drafted.

---

## 1. Complete Artifact Inventory (`Missing = []`)

- **Stage 33C (`DeepfakeDetection/group_image_evaluation/`):** `group_gt_manifest.json` (`127` images, `1,058` faces), `source_license_manifest.csv`, `download_audit.json`, `leakage_audit.json`, `annotation_integrity_report.json`, `stage33c_dataset_preparation_report.md`.
- **Stage 33D (`stage33d_results/`):** `run_stage33d_evaluation.py`, `group_detected_features.npz` (`(1012, 926)`), `group_detected_faces.csv`, `stage33d_detection_metrics.csv`, `stage33d_face_metrics.csv`, `stage33d_scene_metrics.csv`, `stage33d_scene_predictions.csv`, `stage33d_natural_face_fpr.csv`, `stage33d_model_comparison.png`, `stage33d_evaluation_report.md`.
- **Stage 33D.1 (`stage33d1_audit/`):** `run_stage33d1_audit.py`, `stage33d1_score_distributions.csv`, `stage33d1_fp_concentration.csv`, `stage33d1_hypothetical_aggregations.csv`, `stage33d1_paired_cluster_comparisons.csv`, `stage33d1_score_distributions.png`, `stage33d1_forensic_audit_report.md`.
- **Stage 34B/C/C.1 (`DeepfakeDetection/robustness_v2_experiment/`):** `stage34b_preflight_report.md`, `prepare_stage34c.py`, `download_audit.csv`, `extraction_audit.csv`, `five_fold_27group_manifest.csv`, `folds_27group.json`, `augmentation_provenance_manifest.csv`, `leakage_and_integrity_report.json`, `stage34c1_pretraining_audit_report.md`, `features/{clean_27group_features,aug_e1_blur,aug_e2_small_scale,aug_e3_combined}.npz` (`(3456, 926)` each).
- **Stage 34D/D.1 (`results/`):** `run_stage34d_experiments.py`, `checkpoints/*/{fold_1..5.pt, scalers_fold_1..5.pkl}` (`30` `.pt` + `30` `.pkl`), `stage34d_27group_oof_metrics.csv`, `stage34d_stage33c_metrics.csv`, `stage34d_celebdf_metrics.csv`, `stage34d_e6_abstention.csv`, `stage34d_temperatures.json`, `stage34d_ablation_comparison.png`, `stage34d_results_report.md`, `stage34d1_forensic_audit_report.md`.
- **Stage 34E (`stage34e_analysis/`):** `generate_stage34e_analysis.py`, `stage34e_reconstructed_27group_oof_predictions.csv` (`3,456` rows), `stage34e_foldwise_oof_metrics.csv`, `stage34e_pooled_oof_metrics.csv`, `stage34e_oof_progression.png`, `stage34e_final_results_analysis.md`.

---

## 2. Numerical Parity, Counts, Clustering & Protocol Verification

| Verification | Verified Result | Status |
| :--- | :--- | :---: |
| **Stage 34E ↔ Stage 34D CSV Parity** | `max_abs_diff = 0.00e+00` across `balanced_accuracy`, `roc_auc`, `fpr`, `fnr`, `brier` | **PASS** |
| **Sample & Cluster Counts** | `27`-group OOF: `N = 3,456`, `G = 27` `identity_group`s (`50:50` balance); Stage 33C: `346` base (`G=32`), `420` degraded (`G=28`), `108` `nat_clean` (`6` photos), `5` zero-face; Celeb-DF v2: `518` videos (`178` real, `340` fake) | **PASS** |
| **Fixed Threshold & Clustering Unit** | `FIXED_THRESHOLD = 0.50` across all evaluations; `2,000`-replicate bootstrap clustered by `identity_group` | **PASS** |
| **Previously Inspected Labelling** | `stage34e_final_results_analysis.md` explicitly labels Stage 33C and Celeb-DF v2 as **Previously Inspected Evaluation Sets** and **Not Used for Model Selection** | **PASS** |

---

## 3. Reproducibility Specification (Software, Seeds, Model & Extraction)

- **Environment:** `Python 3.14.6` (`Windows-11-10.0.26300-SP0`), `torch 2.14.1+cpu`, `torchvision 0.29.1+cpu`, `cv2 5.0.0`, `numpy 2.5.3`, `pandas 3.0.6`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `Pillow 12.3.0`.
- **Seeds & Training Config:** `SEED = 42`; `BalancedLayerNormFusionMLP(in_features=926 or 768, hidden_dims=(128, 32), dropout=0.5)`; `AdamW(lr=1e-3, weight_decay=1e-2)`, `BCEWithLogitsLoss`, `batch_size=64`, `max_epochs=40`, `early_stopping_patience=8` on validation NLL.
- **Feature Contract:** YuNet (`face_detection_yunet.onnx`), `25%` margin crop, `224×224` `LANCZOS` RGB, `158`-d FFT radial log-power (`float64/255.0` gray) + `768`-d frozen ViT-B/16 `[CLS]` embedding (`926`-d total), per-sample FFT z-score + ViT L2 norm (`normalize_sample_modalities`), train-only `StandardScaler`.

---

## 4. IEEE Paper Evidence Matrix

| Proposed Paper Claim / Table / Figure | Exact Source Artifact(s) |
| :--- | :--- |
| **Table I — Stage 33C Group Benchmark (`B0–B2` + `legacy`, `improved`, `vit_scale_residual`)** | `group_image_evaluation/stage33d_results/stage33d_face_metrics.csv`, `stage33d_scene_metrics.csv`, `stage33d_natural_face_fpr.csv` |
| **Table II — Stage 33D.1 Paired Clustered Comparisons & Hypothetical Scene Aggregation** | `group_image_evaluation/stage33d1_audit/stage33d1_paired_cluster_comparisons.csv`, `stage33d1_hypothetical_aggregations.csv` |
| **Table III — 27-Group 5-Fold OOF Ablation (`E0–E5`, Pooled + Fold-Wise + CIs + Brier/ECE)** | `robustness_v2_experiment/stage34e_analysis/stage34e_pooled_oof_metrics.csv`, `stage34e_foldwise_oof_metrics.csv` |
| **Table IV — Previously Inspected Evaluation Sets (`Stage 33C` + `Celeb-DF v2` + `E6` Abstention)** | `robustness_v2_experiment/results/stage34d_stage33c_metrics.csv`, `stage34d_celebdf_metrics.csv`, `stage34d_e6_abstention.csv` |
| **Figure 1 — Group Score Distributions & FP Scale Confounding** | `group_image_evaluation/stage33d1_audit/stage33d1_score_distributions.png` |
| **Figure 2 — 27-Group OOF Progression & Calibration (`Brier`, `ECE`)** | `robustness_v2_experiment/stage34e_analysis/stage34e_oof_progression.png` |

---

## 5. Documented Limitations for Manuscript Disclosure

1. **Single-Method Training (`Deepfakes` `c23` Only):** All `27` training/validation groups come from FF++ `Deepfakes` `c23`; cross-dataset Celeb-DF v2 balanced accuracy remains modest (`0.527–0.583`).
2. **Synthetic Group Scenes:** Stage 33C `50` base and `60` degraded group scenes are composited grids of unseen FF++ face panels rather than natural multi-person photographs.
3. **Small Natural-Photo Sample Size:** Only `6` clean CC0 natural multi-face photos (`108` faces) + `6` crowded exploratory photos (`182` GT faces, `yunet_assisted_pending_manual_review` boxes) are available.
4. **Class Balance:** Train/Val/OOF splits are exact `50:50`, whereas Stage 33C overall (`1,058` faces) is `718` `REAL` / `340` `DEEPFAKE` due to all-real natural controls.
5. **Evaluation Set History:** Stage 33C and Celeb-DF v2 were inspected in earlier stages and must be framed strictly as **previously inspected evaluation sets**, with model selection justified solely on 27-group OOF CV (`E4_25_75` / `E5_E3_combined_temp_cal`).
