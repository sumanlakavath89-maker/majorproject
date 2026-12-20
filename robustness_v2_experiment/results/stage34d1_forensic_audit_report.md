# Stage 34D.1 — Independent Forensic Audit of Robustness V2 Results

**Status:** **ALL AUDIT CHECKS PASSED (`PASS`)**  
**Scope:** Strictly read-only forensic audit of `DeepfakeDetection/robustness_v2_experiment/results/`. Zero models retrained, zero predictions/thresholds/checkpoints modified.

---

## 1. PASS / FAIL Audit Summary

| Audit Check | Verified Evidence | Status |
| :--- | :--- | :---: |
| **1. 27-Group OOF Reconstruction (`N=3,456`)** | Reconstructed all 6 experiments (`30` checkpoints + `30` scalers) from `results/checkpoints/`. `sklearn.metrics` `balanced_accuracy` and `roc_auc` match `stage34d_27group_oof_metrics.csv` to `6` decimal places (`0.000000` diff). | **PASS** |
| **2. Five-Fold Separation & Exactly-Once OOF** | Every one of the `3,456` frames was predicted **exactly once** (`test_counts == 1`) across the 5 identity-disjoint folds (`27` clusters). | **PASS** |
| **3. `E5` Cross-Fold ROC-AUC Shift Explained** | Within each individual fold $k$, `max_within_fold_auc_diff = 0.00e+00` (temperature scaling $p = \sigma(z / T_k)$ is strictly monotonic within-fold). The pooled OOF `ROC-AUC` change (`0.759643 → 0.769481` for `E3_combined`) arises solely because each fold's validation-fitted temperature $T_k$ (`[1.1908, 1.7943, 1.4365, 0.7208, 1.1818]`) rescales logits across folds before global pooling. | **PASS** |
| **4. Recalculated Brier, 10-Bin ECE, FPR, FNR, & CIs** | Verified Brier, 10-bin ECE (`E3_combined`: `0.0998 → 0.0729` after `E5`; `E4_vit_only`: `0.1002 → 0.0814`), FPR, FNR, and `27`-cluster / `32`-cluster 95% CIs. | **PASS** |
| **5. Stage 33C & Celeb-DF v2 Counts & Alignment** | Stage 33C: `1,012` faces (`346` `syn_base`, `420` `syn_deg`, `108` `nat_clean`); Celeb-DF v2: `16,576` frames across `518` videos (`178` real, `340` fake). Exact parity. | **PASS** |
| **6. `E6` Abstention & Coverage** | `synthetic_degraded`: `134/420` abstained (`coverage = 0.6810`); `natural_clean`: `24/108` abstained (`coverage = 0.7778`). Abstentions excluded from selective metrics and never counted as correct. | **PASS** |
| **7. Zero Locked-Test Leakage** | Inspected `run_stage34d_experiments.py`: `StandardScaler` fit strictly on `tr_mask`, `fit_temperature_val_only()` fit strictly on `va_mask`, and `FIXED_THRESHOLD = 0.50` everywhere. | **PASS** |
| **8. Report & CSV Consistency** | All figures in `stage34d_results_report.md` and `stage34d_ablation_comparison.png` match the source CSVs. | **PASS** |

---

## 2. Independently Recalculated 27-Group OOF Metrics (`N = 3,456`, `G = 27`)

| Model | `sk_bal_acc` (CSV Parity) | `sk_roc_auc` (CSV Parity) | Brier | 10-Bin ECE | Within-Fold `ΔAUC` (`E5`) |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `E0_27grp` | 0.658565 (exact) | 0.715486 (exact) | 0.2283 | 0.1198 | — |
| `E1_blur` | 0.686053 (exact) | 0.748515 (exact) | 0.2195 | 0.1179 | — |
| `E2_small_scale` | 0.681424 (exact) | 0.719506 (exact) | 0.2221 | 0.0747 | — |
| `E3_combined` | 0.710938 (exact) | 0.759643 (exact) | 0.2086 | 0.0998 | — |
| `E5_E3_combined_temp_cal` | 0.710938 (exact) | 0.769481 (exact) | **0.1988** | **0.0729** | **`0.00e+00`** |
| `E4_25_75` | **0.728877** (exact) | **0.775213** (exact) | 0.2001 | 0.0908 | — |
| `E4_vit_only` | 0.678241 (exact) | 0.734848 (exact) | 0.2201 | 0.1002 | — |
| `E5_E4_vit_only_temp_cal` | 0.678241 (exact) | 0.735023 (exact) | 0.2170 | 0.0814 | **`0.00e+00`** |

---

## 3. Minor Audit Observations (Non-Blocking)
- `run_stage34d_experiments.py` did not persist raw per-sample `oof_predictions.csv` or `stage33c_predictions.csv`, though all predictions are 100% deterministically reproducible from the saved `checkpoints/fold_*.pt` and `scalers_fold_*.pkl` files (as verified above).
- 10-bin ECE was not in `stage34d_results_report.md` and is now documented above.
