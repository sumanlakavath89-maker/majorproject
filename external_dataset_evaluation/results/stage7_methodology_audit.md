# Stage 7 — Research Methodology & Leakage Audit

**Audit Verdict:** **READY WITH LIMITATIONS** — Internal FF++ C23 LOPO and external Celeb-DF v2 pipelines are leak-free and reproducible, with clearly documented structural differences (`legacy` vs. 5-fold LOPO models) and small-sample FF++ limitations.

---

## 1. Dataset Independence & Partition Integrity (`stage7_leakage_audit.csv`)
- **Phase 4 Split (`legacy`):** Enforces pair/source-video disjointness via `verify_split_leakage()` (`fusion/dataset.py#L105-L145`) on `dataset/manifest.json` (`96` train / `32` val / `32` test frames across `3` / `1` / `1` FF++ pairs).
- **5-Fold LOPO Schedule (`APPROVED_FOLDS`):** Defined in `independent_pair_evaluation/fold_config.py#L25-L56`, mathematically audited by `audit_fold_schedule_completeness()` (`fold_config.py#L69-L95`) and `verify_dataframe_fold_leakage()` (`fold_config.py#L104`). Every fold uses `3` train pairs (`384` frames), `1` val pair (`128` frames), and `1` held-out test pair (`128` frames), with `0` pair, source-video, or atomic-subject overlap (`clean_degradation_balanced_evaluation/leakage_audit.json`).
- **Video-Level Evaluation:** `video_level_robustness_evaluation/integrity_and_leakage_audit.json` confirms `fold_leakage_verified: true` with SHA-256 hashes for all `20` FF++ `c23` source videos.
- **External Celeb-DF v2 Isolation:** `verify_external_integrity()` (`external_dataset_evaluation/dataset_adapters.py#L216-L241`) confirms `0` SHA-256 overlap with FF++ `c23`, `0` duplicate paths, and `0` duplicate hashes across all `518` official test videos (`external_integrity_audit.json`).

---

## 2. Feature Extraction, Frozen Checkpoints & External Non-Influence
- **Feature Extraction Parity:** Both `video_level_robustness_evaluation/run_video_level_robustness.py#L268-L292` and `external_dataset_evaluation/extract_external_features.py#L180-L214` use identical `224×224` `LANCZOS` RGB crops, `float64 / 255.0` grayscale, `compute_2d_fft`, `compute_radial_power_spectrum(..., num_bins=158)`, `rps.log_power`, and `ViTFeatureExtractor.preprocess_image` + `extract_from_tensor` (`768`-d `[CLS]`).
- **Preprocessing Contract Fix (Stage 5):** `FeatureTransformPipeline.fit()` (`vit_debiasing_fusion_experiment/run_vit_debiasing_fusion.py#L138-L178`) fits `ols_coef` on `log_bbox_area` (`run_vit_debiasing_fusion.py#L311-L317`). `prepare_vit_scale_residual_geometry()` (`external_dataset_evaluation/run_external_evaluation.py#L134-L150`) restores exact contract parity without modifying any checkpoint.
- **Zero Celeb-DF Influence on Development:** All 6 models were trained and frozen prior to Stage 1–2 Celeb-DF acquisition; checkpoint SHA-256 prefixes for `vit_scale_residual` remained unchanged before and after Stage 5.

---

## 3. Training-Procedure Comparability Across the Six Models
- **Comparable 5-Fold LOPO Group (`5` models):** `improved_ln_fusion` (`improved_lopo_evaluation/run_improved_lopo.py#L217-L229`), `mild_70_30`, `full_60_40` (`clean_degradation_balanced_evaluation/run_balanced_lopo.py#L177-L193`), `fft_dom_vit25`, and `vit_scale_residual` (`vit_debiasing_fusion_experiment/run_vit_debiasing_fusion.py#L215-L228`) share identical `APPROVED_FOLDS`, `BalancedLayerNormFusionMLP(926 -> 128 -> 32 -> 1)`, `AdamW(lr=5e-4, weight_decay=5e-2)`, `ReduceLROnPlateau`, `BCEWithLogitsLoss`, and `SEED = 42`.
- **Non-Comparable Architecture / Split (`legacy`):** `outputs/fusion/checkpoints/best_checkpoint.pt` uses `MultimodalFusionClassifier` (`BatchNorm + ReLU`, `926 -> 256 -> 64 -> 1`) trained on a single fixed split (`96` frames). **Risk:** `legacy` cannot be directly compared to the 5-fold LOPO models as an architectural ablation; it serves strictly as the Phase 4 application baseline.

---

## 4. Reproducibility
- Deterministic `SEED = 42` in all 5 LOPO training scripts, cached `.npz`/`.csv` feature artifacts, SHA-256 manifests, and automated regression tests (`tests/test_external_evaluation.py`: 9/9 passing) make the 6-model evaluation fully reproducible.
