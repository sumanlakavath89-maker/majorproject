# Stage 5 — `vit_scale_residual` External Preprocessing Correction Report

> **Scientific Record & Zero-Retraining Confirmation:** No models were retrained, no checkpoints or thresholds (`tau = 0.50`) were modified, and the original raw-area results in `external_summary_metrics.csv` remain preserved unchanged.

---

## 1. Confirmed Training-to-Inference Contract
- **Training Contract (`vit_debiasing_fusion_experiment/run_vit_debiasing_fusion.py#L311-L317`):**
  `geom_all[:, 0]` is `np.log(np.maximum(bbox_w * bbox_h, 1.0))` (`log_bbox_area`), and `geom_all[:, 1]` is `bbox_w / np.maximum(bbox_h, 1.0)`.
- **Original External Extraction:** `external_dataset_evaluation/extract_external_features.py` stored raw `bbox_area` (`24,175 ± 12,299 px²`) in `geom_raw[:, 0]`, causing `FeatureTransformPipeline.transform()` to multiply `ols_coef[1]` by `~24,175` instead of `~10.1` (`std = 40,600.07`, `max|x| = 599,678.75`).
- **Narrow Correction (`external_dataset_evaluation/run_external_evaluation.py`):**
  Added `prepare_vit_scale_residual_geometry()` (applied only to `vit_scale_residual`, with a `> 25.0` / `is_log_area` guard so already-logged inputs are never double-logged).
  - Corrected transformed `X_in` (`fold_1`): `shape = (16576, 926)`, `all_finite = True`, `mean = 0.0028`, `std = 2.2992`, `max_abs = 24.762`.
  - All other 5 models (`legacy`, `mild_70_30`, `fft_dom_vit25`, `improved_ln_fusion`, `full_60_40`) are completely unaffected.

---

## 2. Before vs. After Comparison (`N = 518` Celeb-DF v2 Official Test Videos, `mean`, `tau = 0.50`)

| Metric | Original (`raw bbox_area`) | Corrected (`log_bbox_area`) | 95% Bootstrap CI (`B = 2,000`) | Delta |
|---|---:|---:|---|---:|
| Confusion (`TN / FP / FN / TP`) | `178 / 0 / 340 / 0` | `18 / 160 / 20 / 320` | — | Fixed collapse |
| Accuracy | `34.36%` | `65.25%` | `[0.6293, 0.6757]` | `+30.89 pp` |
| Balanced Accuracy | `50.00%` | `52.12%` | `[0.4965, 0.5484]` | `+2.12 pp` |
| Precision | `0.00%` | `66.67%` | — | `+66.67 pp` |
| Recall | `0.00%` | `94.12%` | — | `+94.12 pp` |
| F1-Score | `0.0000` | `0.7805` | — | `+0.7805` |
| ROC-AUC | `0.6672` | `0.6563` | `[0.6094, 0.7047]` | `-0.0109` |
| PR-AUC | `0.7674` | `0.7817` | `[0.7454, 0.8188]` | `+0.0143` |
| FPR | `0.00%` | `89.89%` | `[0.8483, 0.9382]` | `+89.89 pp` |
| FNR | `100.00%` | `5.88%` | `[0.0353, 0.0853]` | `-94.12 pp` |
| Brier Score | `0.5489` | `0.2490` | `[0.2352, 0.2625]` | `-0.2999` |
| ECE (10-bin) | `0.5686` | `0.1947` | `[0.1760, 0.2182]` | `-0.3739` |

---

## 3. Preserved Checkpoints & Generated Outputs
- **Checkpoint SHA-256 Prefixes (`vit_scale_residual/fold_{1..5}/model.pt`):** `c0f2e147871c5fc0`, `ba36a72310491809`, `e77e44bf97f23662`, `7ac1e2b33549c773`, `356aae7de01c159e` (unchanged).
- **Corrected Outputs:**
  - `external_dataset_evaluation/results/vit_scale_residual_corrected_video_predictions.csv`
  - `external_dataset_evaluation/results/vit_scale_residual_corrected_metrics.csv`
  - `external_dataset_evaluation/results/vit_scale_residual_corrected_bootstrap_ci95.csv`
  - `external_dataset_evaluation/figures/vit_scale_residual_corrected_cm_and_probs.png`
