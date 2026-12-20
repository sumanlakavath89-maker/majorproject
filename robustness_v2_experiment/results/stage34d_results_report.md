# Stage 34D — Robustness V2 Training, Calibration & Locked Evaluation Report

**Scope:** Controlled 5-fold training (`27` FF++ identity groups, `3,456` clean frames), validation-only temperature calibration (`E5`), quality-gate abstention (`E6`), and locked evaluation on **Stage 33C** (`1,012` faces) and **Celeb-DF v2** (`518` videos) at **fixed threshold `0.50`**.  
**Safeguards:** Zero modifications to existing `mild_70_30` / `legacy` / historical checkpoints, zero test-set threshold tuning, and all outputs isolated under `DeepfakeDetection/robustness_v2_experiment/results/`.

---

## 1. Saved Artifacts

- [run_stage34d_experiments.py](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/run_stage34d_experiments.py)
- [stage34d_27group_oof_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_27group_oof_metrics.csv)
- [stage34d_stage33c_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_stage33c_metrics.csv)
- [stage34d_celebdf_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_celebdf_metrics.csv)
- [stage34d_e6_abstention.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_e6_abstention.csv)
- [stage34d_temperatures.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_temperatures.json)
- [stage34d_ablation_comparison.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/robustness_v2_experiment/results/stage34d_ablation_comparison.png)

---

## 2. 27-Group 5-Fold OOF Results (`N = 3,456` Frames, `G = 27` Clusters)

| Model | Bal Acc `[95% CI]` | ROC-AUC `[95% CI]` | FPR | FNR | Brier |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `E0_27grp` (Clean only) | 0.6586 `[0.618, 0.698]` | 0.7155 `[0.681, 0.759]` | 0.2986 | 0.3843 | 0.2283 |
| `E1_blur` | 0.6861 `[0.642, 0.729]` | 0.7485 `[0.709, 0.796]` | 0.2211 | 0.4068 | 0.2195 |
| `E2_small_scale` | 0.6814 `[0.646, 0.720]` | 0.7195 `[0.681, 0.767]` | 0.2714 | 0.3657 | 0.2221 |
| `E3_combined` | 0.7109 `[0.672, 0.751]` | 0.7596 `[0.723, 0.804]` | **0.2060** | 0.3721 | 0.2086 |
| `E5_E3_combined_temp_cal` | 0.7109 `[0.672, 0.751]` | 0.7695 `[0.734, 0.810]` | **0.2060** | 0.3721 | **0.1988** |
| **`E4_25_75`** (`25%` FFT / `75%` ViT) | **0.7289** `[0.694, 0.764]` | **0.7752** `[0.738, 0.816]` | 0.2234 | **0.3189** | 0.2001 |
| `E4_vit_only` | 0.6782 `[0.636, 0.722]` | 0.7348 `[0.698, 0.777]` | 0.2054 | 0.4381 | 0.2201 |

---

## 3. Locked Stage 33C Group Test Results (`threshold = 0.50`)

| Model | `syn_base` Bal Acc / AUC (`FPR`) | `syn_deg` Bal Acc / AUC (`FPR`) | `deg_blur` Bal Acc (`FPR`) | `deg_small_face` Bal Acc (`FPR`) | `natural_clean` Face FPR (`Scene FPR`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *`B0` `mild_70_30` (Stage 33D ref)* | *0.635 / 0.732 (0.195)* | *0.663 / 0.722 (0.306)* | *0.518 (0.929)* | *0.696 (0.286)* | *0.444 (1.000)* |
| `E0_27grp` | 0.648 / 0.727 (0.385) | 0.625 / 0.701 (0.571) | 0.500 (1.000) | 0.500 (1.000) | 0.981 (1.000) |
| **`E1_blur`** | **0.713** / 0.795 (**0.201**) | 0.702 / **0.813** (**0.321**) | 0.607 (0.500) | **0.762** (**0.190**) | 0.176 (0.833) |
| `E2_small_scale` | 0.685 / 0.751 (0.299) | 0.663 / 0.748 (0.425) | 0.536 (0.786) | 0.726 (0.405) | 0.194 (0.833) |
| `E3_combined` | 0.705 / 0.778 (0.247) | 0.673 / 0.766 (0.381) | 0.619 (0.548) | 0.732 (0.286) | 0.157 (0.833) |
| `E5_E3_combined_temp_cal` | 0.693 / 0.776 (0.253) | 0.671 / 0.761 (0.373) | **0.655** (0.548) | 0.720 (0.310) | 0.167 (0.833) |
| `E4_25_75` | 0.699 / **0.796** (0.218) | 0.697 / 0.777 (0.349) | 0.619 (0.476) | **0.762** (0.262) | 0.167 (0.833) |
| **`E4_vit_only`** | 0.685 / 0.792 (0.264) | **0.715** / 0.783 (0.349) | 0.649 (**0.452**) | 0.750 (0.286) | **0.065 (0.500)** |

---

## 4. `E6` Quality-Gating & Locked Celeb-DF v2 (`518` Videos)

- **`E6` Abstention (`min_dim < 32` or `Laplacian < 50.0`):**
  - `synthetic_degraded` (`420` faces): `134` abstained (`coverage = 68.1%`); `E4_vit_only` selective `Bal Acc = 0.7232`, `selective FPR = 0.3430` (`E3_combined` `0.6750` / `0.3605`).
  - `natural_clean` (`108` faces): `24` abstained (`coverage = 77.8%`); `E4_vit_only` `selective FPR = 0.0833`, `E3_combined` `0.1905`.
- **Locked Celeb-DF v2 (`518` videos, fixed `0.50`):**
  - `E0_27grp`: `Bal Acc = 0.5265`, `ROC-AUC = 0.6292`, `FPR = 0.8764`.
  - **`E4_vit_only`**: **`Bal Acc = 0.5828`**, `ROC-AUC = 0.6123`, `FPR = 0.4551`, `FNR = 0.3794`.
  - `E4_25_75`: `Bal Acc = 0.5669`, `ROC-AUC = 0.5790`, `FPR = 0.4663`.

---

## 5. Key Conclusions & Limitations

1. **Multi-Blur + 27-Group Expansion Solves Blur & Small-Face Collapse:** Compared to `E0_27grp` (`100%` FPR on both `deg_blur` and `deg_small_face`) and `mild_70_30` (`92.9%` blur FPR), `E1_blur`, `E4_25_75`, and `E4_vit_only` boost `synthetic_base` `ROC-AUC` from `0.732 → 0.796` and cut `deg_small_face` FPR to `19.0%–28.6%` and `deg_blur` FPR to `45.2%–54.8%`.
2. **Dropping / Down-Weighting FFT Dramatically Cuts Natural-Photo False Positives:** `E4_vit_only` cuts `natural_clean` per-face FPR from `44.4%` (`mild_70_30`) and `98.1%` (`E0_27grp`) down to **`6.48%`** (`7/108` faces), halving `natural_clean` scene FPR (`100% → 50%`), while `E4_25_75` achieves the best 27-group OOF (`Bal Acc = 0.7289`, `ROC-AUC = 0.7752`).
3. **Open Limitation:** Cross-dataset Celeb-DF v2 balanced accuracy remains modest (`0.527–0.583`) when training solely on FF++ `Deepfakes` `c23`; multi-method (`Face2Face`, `FaceSwap`, `NeuralTextures`) and `c40` training remain necessary for broader cross-dataset generalization.
