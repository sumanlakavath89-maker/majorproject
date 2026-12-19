# Complete Project Historical Experiment Audit

## 1. Chronological Experiment Progression
1. **Phase 4 Baseline (`fusion/`):** Single fixed split (`96` train / `32` val / `32` test). Early `ablation_study/` and `robustness_experiment/` were superseded by strict pair-disjoint 5-fold LOPO.
2. **Independent 5-Fold LOPO (`independent_pair_evaluation/`):** `N = 640` frames (`32` frames × `20` videos, `5` pairs). `fft_only` `55.3%`, `vit_only` `55.9%`, `fusion` `63.0%` (`0.674` ROC-AUC).
3. **Improved LN-MLP (`improved_lopo_evaluation/`):** Per-sample modality normalization + LayerNorm MLP improved clean Acc to `65.8%` (`0.695` ROC-AUC), **but** dropped to `55.2%` across 8 deterministic degradations.
4. **Balanced & Debiasing LOPO (`clean_degradation_balanced_evaluation/`, `vit_debiasing_fusion_experiment/`, `fft_dom_vit25_validation/`):** `mild_70_30` reached `64.4%` clean / `63.2%` degraded mean Acc; `fft_dom_vit25` reached `68.0%` clean (`0.754` AUC) / `61.5%` degraded (`0.708` AUC).
5. **Video Robustness & Calibration Audits (`video_level_robustness_evaluation/`, `threshold_stability_evaluation/`, `video_failure_calibration_audit/`, `degradation_feature_shift_analysis/`, `cross_condition_feature_normalization/`):** Showed `4` validation videos/fold is too small for Youden thresholding (`SD 0.193–0.323`), and severe video degradation (`combined_severe_video`) shifts authentic videos toward `FAKE` (`80%–100%` FPR).
6. **External Celeb-DF v2 Evaluation (`external_dataset_evaluation/`, Stages 1–9):** `N = 518` videos (`16,576` frames). Confirmed `full_60_40` (`60.45%` BalAcc, `0.0650` ECE) and `mild_70_30` (`59.91%` BalAcc, `52.25%` FPR) outperform clean-only models (`89.89%–92.70%` FPR) at fixed `tau = 0.50`.

---

## 2. Historical Inconsistencies & Results Excluded From Paper Claims
- **Invalid Raw-Area `vit_scale_residual` Run (`external_summary_metrics.csv`):** Reported `34.36%` Acc / `100.0%` FNR due to passing raw `bbox_area` instead of `log_bbox_area`. **Must NOT be cited as model behavior**; use `vit_scale_residual_corrected_metrics.csv` (`65.25%` Acc, `52.12%` BalAcc, `89.89%` FPR, `0.6563` AUC).
- **Superseded Early Reports:** `ablation_study/` and `robustness_experiment/` predate 5-fold LOPO pair-isolation refinements and should not be mixed with `N = 640` LOPO tables.
- **Unpreserved `legacy` Video Benchmark:** `legacy` was not included in `video_condition_metrics.csv` (`N = 20`), so FF++ video-level comparisons cover only the 5 LN-MLP models.
- **Unsupported Claims:** Any claim of "real-world generalization" or "statistically significant superiority on FF++" is unsupported given `52%–63%` Celeb-DF FPR and `G = 5` FF++ pairs.
