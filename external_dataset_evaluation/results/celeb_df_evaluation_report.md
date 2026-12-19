# Celeb-DF v2 — Independent External Evaluation Report

> **Strict Isolation Notice:** All results in this report are from **frozen, zero-retraining inference** (`tau = 0.50` fixed) on the **Celeb-DF v2 official test split** (`518` videos: `178` real, `340` fake). These metrics are completely separate from the internal 5-fold FaceForensics++ `c23` LOPO results and must not be mixed with them.

---

## 1. Dataset & Integrity Verification
- **Dataset Root:** `C:\Users\suman\Downloads\Celeb-DF-v2`
- **Official Test List:** `List_of_testing_videos.txt` (`518` entries; Celeb-DF inverted flags `1=real -> 0`, `0=fake -> 1` verified)
- **Class Breakdown:** `178` Real (`0`) / `340` Fake (`1`)
- **Video Readability:** `518 / 518` readable (`0` unreadable, `0` missing)
- **SHA-256 Leakage Audit (`external_integrity_audit.json`):**
  - `is_leak_free`: `true`
  - `ffpp_sha256_overlap_count`: `0` (zero overlap against the 20 FF++ `c23` source videos)
  - `duplicate_paths_count`: `0`
  - `duplicate_hashes_count`: `0`

---

## 2. Feature Extraction Summary
- **Detector & Preprocessing:** YuNet (`MIN_FACE_CONFIDENCE = 0.80`, `MARGIN_RATIO = 0.25`, `224×224` `LANCZOS`) + `158`-d FFT Radial Power Spectrum + `768`-d ViT-B/16 `[CLS]`.
- **Videos Processed:** `518 / 518` (`100.0%` video coverage, `0` failed videos)
- **Extracted Frames:** `16,576 / 16,576` (`32` frames/video, `0` failed frames, `1.0000` mean detection rate)
- **Feature Tensor (`external_features.npz`):** `shape = (16576, 926)`, `dtype = float32`, `all_finite = True` (`0` NaN, `0` Inf)

---

## 3. Frozen Model Comparison (`N = 518` Videos, `mean` Aggregation, `tau = 0.50`)

| Model | Acc | BalAcc | Prec | Rec | F1 | ROC-AUC | PR-AUC | FPR | FNR | Brier | ECE | Confusion (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `legacy` | `66.80%` | `52.62%` | `66.87%` | `97.94%` | `0.7947` | **`0.7066`** | **`0.8053`** | `92.70%` | `2.06%` | `0.2529` | `0.2282` | `13 / 165 / 7 / 333` |
| `mild_70_30` | `63.71%` | `59.91%` | **`72.49%`** | `72.06%` | `0.7227` | `0.6370` | `0.7525` | `52.25%` | `27.94%` | `0.2319` | `0.1214` | `85 / 93 / 95 / 245` |
| `fft_dom_vit25` | `62.55%` | `58.09%` | `71.10%` | `72.35%` | `0.7172` | `0.6077` | `0.7274` | `56.18%` | `27.65%` | `0.2359` | `0.1317` | `78 / 100 / 94 / 246` |
| `improved_ln_fusion` | `66.22%` | `52.45%` | `66.80%` | `96.47%` | `0.7894` | `0.6381` | `0.7576` | `91.57%` | `3.53%` | `0.2360` | `0.1441` | `15 / 163 / 12 / 328` |
| `full_60_40` | **`67.76%`** | **`60.45%`** | `71.79%` | `83.82%` | `0.7734` | `0.6415` | `0.7468` | `62.92%` | `16.18%` | **`0.2165`** | **`0.0650`** | `66 / 112 / 55 / 285` |
| `vit_scale_residual` | `34.36%` | `50.00%` | `0.00%` | `0.00%` | `0.0000` | `0.6672` | `0.7674` | **`0.00%`** | `100.00%` | `0.5489` | `0.5686` | `178 / 0 / 340 / 0` |

*(Full `mean`, `median`, and `trimmed_mean` results are stored in `external_summary_metrics.csv` and `celeb_df_per_model_metrics.json`.)*

---

## 4. Key Diagnostic Takeaways & Limitations
1. **Cross-Dataset Generalization Gap:** All 6 models trained on 5 FF++ `c23` `Deepfakes` pairs exhibit substantial domain shift on Celeb-DF v2 (`ROC-AUC = 0.608–0.707`, `BalAcc = 50.0%–60.5%` at `tau = 0.50`).
2. **Threshold & Calibration Shift at `tau = 0.50`:**
   - `legacy` (`0.7066` ROC-AUC) and `improved_ln_fusion` (`0.6381` ROC-AUC) retain ranking signal but predict `FAKE` on `>91%` of authentic Celeb-DF videos (`FPR = 92.70%` and `91.57%`).
   - `vit_scale_residual` (`0.6672` ROC-AUC) suffers negative probability collapse (`0` positive predictions, `FNR = 100%`) due to bounding-box scale/aspect extrapolation outside FF++ `c23`.
   - `full_60_40` (`60.45%` BalAcc, `0.0650` ECE) and `mild_70_30` (`59.91%` BalAcc; `60.32%` with `median`) achieve the best fixed-threshold balance, though still with `52%–63%` FPR.
3. **Generated Artifacts:**
   - Summary CSV: `external_dataset_evaluation/results/external_summary_metrics.csv`
   - Per-video CSV: `external_dataset_evaluation/results/external_video_predictions.csv`
   - Per-model JSON: `external_dataset_evaluation/results/celeb_df_per_model_metrics.json`
   - Detection Audit: `external_dataset_evaluation/results/detection_audit.csv`
   - Figures:
     - `external_dataset_evaluation/figures/external_model_comparison_mean.png`
     - `external_dataset_evaluation/figures/celeb_df_roc_pr_curves_mean.png`
     - `external_dataset_evaluation/figures/celeb_df_confusion_matrices_mean.png`
