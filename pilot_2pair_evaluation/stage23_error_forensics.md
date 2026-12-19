# Stage 23 — Seven-Group LOPO Error & Scale Forensics Report

**Scope:** Strictly read-only forensic investigation of the Stage 22 7-group LOPO OOF predictions (`N = 896` frames, `V = 28` videos, `G = 7` identity groups).  
**No models were trained, tuned, or modified, and no existing checkpoints or results were altered.**

**Verdict:** **PASS WITH LIMITATIONS** *(Forensic root causes are cleanly identified with strong statistical evidence; model generalization itself remains limited by face-scale confounding in FFT/fusion and identity-level calibration shifts.)*

---

## 1. Inspected Artifacts & Generated Plots

- [seven_group_oof_predictions.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/lopo_7group_results/seven_group_oof_predictions.csv)
- [frame_manifest.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/independent_pair_evaluation/frame_manifest.csv) & [ffpp_frames.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/features/ffpp_frames.csv)
- **Plots:**
  - [stage23_prob_distributions.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/stage23_prob_distributions.png)
  - [stage23_scale_and_video_forensics.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/stage23_scale_and_video_forensics.png)

---

## 2. Real vs. Fake Probability Distributions (`N = 896`)

| Model | Class | Mean | Std | P10 | Median | P90 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `reg_fft` | Real (`0`) | 0.5129 | 0.1694 | 0.3170 | 0.5159 | 0.7704 |
| `reg_fft` | Fake (`1`) | 0.5492 | 0.1409 | 0.3857 | 0.5370 | 0.7564 |
| `reg_vit` | Real (`0`) | 0.3822 | 0.2468 | 0.1009 | 0.3159 | 0.7465 |
| `reg_vit` | Fake (`1`) | 0.5777 | 0.2115 | 0.2932 | 0.5770 | 0.8518 |
| `reg_balanced_fusion` | Real (`0`) | 0.4630 | 0.1956 | 0.1785 | 0.4968 | 0.7148 |
| `reg_balanced_fusion` | Fake (`1`) | 0.5604 | 0.1807 | 0.4267 | 0.5790 | 0.7493 |
| `improved_ln_fusion` | Real (`0`) | 0.4578 | 0.3089 | 0.0398 | 0.4117 | 0.9459 |
| `improved_ln_fusion` | Fake (`1`) | 0.6381 | 0.2746 | 0.1479 | 0.7242 | 0.9502 |

`improved_ln_fusion` exhibits strong probability saturation (`P10 = 0.0398`, `P90 = 0.9459` on Real; `P90 = 0.9502` on Fake), producing high-confidence errors when a group's calibration shifts.

---

## 3. Forensic Deep-Dive: `grp_828` (False Positives) & `grp_469` (Failure)

### A. `grp_828` (Fold 6, `area_mean = 15,121.3 px²`) — Scale-Induced False-Positive Collapse

| Video ID | Label | Mean `bbox_area` | `reg_fft` Mean Prob (Acc@0.5) | `reg_vit` Mean Prob (Acc@0.5) | `reg_balanced_fusion` Mean Prob (Acc@0.5) | `improved_ln_fusion` Mean Prob (Acc@0.5) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `828` | `0` (Real) | 17,335.1 | 0.606 (0.03) | 0.708 (0.03) | 0.744 (0.00) | **0.949 (0.00)** |
| `830` | `0` (Real) | 12,935.3 | 0.687 (0.00) | 0.448 (0.66) | 0.645 (0.12) | **0.945 (0.00)** |
| `828_830` | `1` (Fake) | 17,377.7 | 0.586 (0.84) | 0.767 (1.00) | 0.741 (1.00) | 0.949 (1.00) |
| `830_828` | `1` (Fake) | 12,837.3 | 0.680 (1.00) | 0.658 (0.88) | 0.739 (1.00) | 0.949 (1.00) |

- **Observation:** `grp_828` has the smallest face bounding boxes in the entire 7-group dataset (`12,837–17,378 px²` vs. `32,360–103,515 px²` in all other groups). `improved_ln_fusion` predicts `~0.945–0.949` on **every video** (100% FPR). `reg_vit` still preserves within-pair ranking (`ROC-AUC = 0.7407`) and achieves `0.66` accuracy on `830`.

### B. `grp_469` (Fold 2, `area_mean = 35,028.9 px²`) — Identity-Dominated Prediction

| Video ID | Label | Mean `bbox_area` | `reg_fft` Mean Prob (Acc@0.5) | `reg_vit` Mean Prob (Acc@0.5) | `reg_balanced_fusion` Mean Prob (Acc@0.5) | `improved_ln_fusion` Mean Prob (Acc@0.5) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `469` | `0` (Real) | 37,641.9 | 0.836 (0.00) | 0.140 (1.00) | 0.690 (0.03) | **0.835 (0.00)** |
| `481` | `0` (Real) | 32,736.1 | 0.179 (1.00) | 0.219 (1.00) | 0.008 (1.00) | **0.115 (1.00)** |
| `469_481` | `1` (Fake) | 37,378.1 | 0.772 (1.00) | 0.242 (0.00) | 0.658 (0.94) | **0.809 (0.97)** |
| `481_469` | `1` (Fake) | 32,359.6 | 0.265 (0.00) | 0.316 (0.00) | 0.047 (0.00) | **0.116 (0.00)** |

- **Observation:** `reg_fft`, `reg_balanced_fusion`, and `improved_ln_fusion` classify **actor/scene identity (`469` vs. `481`)** rather than manipulation status (`Real` vs. `Fake`): both `469` and `469_481` receive `p ≈ 0.81–0.84`, while both `481` and `481_469` receive `p ≈ 0.115–0.116`. Meanwhile, `reg_vit` ranks both directions correctly (`0.242 > 0.140` and `0.316 > 0.219`, `ROC-AUC = 0.8491`), but all 4 videos fall below `0.50` (`FNR = 1.00`).

---

## 4. Video-Level Concentration & Feature-Scale Correlations

- **Video-Level Concentration:** Errors are concentrated at the **whole-video level** rather than isolated frames (`err = 1.00` on `469`, `481_469`, `828`, `830` for `improved_ln_fusion`; `err = 1.00` on `469_481`, `481_469`, `878`, `339` for `reg_vit`).
- **Spearman Correlations (Real Frames Only, `N = 448`):**

| Feature | `reg_vit` (Real Prob) | `reg_balanced_fusion` (Real Prob) | `improved_ln_fusion` (Real Prob) |
| :--- | ---: | ---: | ---: |
| `log_bbox_area` | `-0.1619` (`p=5.83e-4`) | **`-0.4762`** (`p=9.87e-27`) | **`-0.5788`** (`p=2.02e-41`) |
| `fft_hf_ratio` | `-0.3437` (`p=7.29e-14`) | **`-0.5321`** (`p=4.08e-34`) | **`-0.5698`** (`p=6.42e-40`) |
| `fft_std` | `+0.1770` (`p=1.66e-4`) | **`+0.5730`** (`p=1.86e-40`) | **`+0.5659`** (`p=2.73e-39`) |
| `bbox_aspect` | `-0.0883` (`p=6.19e-2`) | `+0.0313` (`p=5.08e-1`) | `+0.0356` (`p=4.52e-1`) |

---

## 5. Subset Comparison & Fixed `0.50` vs. Validation Thresholds

- **Original 5-Pair (`N = 640`) vs. New 2-Pair (`N = 256`) at `thr = 0.50`:**
  - `improved_ln_fusion`: 5-pair `acc=0.6844`, `auc=0.7083`, `fpr=0.2719` → 2-pair `acc=0.5938`, `auc=0.5978`, `fpr=0.6797`.
  - `reg_vit`: 5-pair `acc=0.6328`, `auc=0.7819`, `fpr=0.1844` → 2-pair `acc=0.6445`, `auc=0.8489`, `fpr=0.6797` (`fnr=0.0312`).
- **Fixed `0.50` vs. Validation-Selected `tau_val`:**
  - Single-group `tau_val` varies widely (`0.260–0.751` for `improved_ln_fusion`; `0.231–0.810` for `reg_vit`), hurting pooled fusion accuracy (`reg_balanced_fusion`: `0.6618 → 0.5748`; `improved_ln_fusion`: `0.6585 → 0.6217`).

---

## 6. Root Causes Ranked by Evidence

1. **Rank 1 (Confirmed, Strongest Evidence) — Face-Scale Confounding in Upsampled FFT Features:** Upsampling small faces (`grp_828`, `~15k px²`) to `224×224` attenuates high-frequency power (`fft_hf_ratio` drops, `fft_std` rises), driving `r = -0.58` correlation between `log(bbox_area)` and real-frame fake probabilities in `improved_ln_fusion`.
2. **Rank 2 (Confirmed) — Identity/Scene Spectrum Confounding in `grp_469`:** Both `reg_fft` and fusion models separate actor/recording `469` from `481` regardless of manipulation label (`p ≈ 0.81–0.84` vs. `p ≈ 0.12`).
3. **Rank 3 (Confirmed) — Group-Level Calibration Instability & Single-Group `tau_val` Overfitting:** `reg_vit` achieves strong rank-order discrimination (`Macro AUC = 0.8407`, `grp_469 AUC = 0.8491`), but uncalibrated group-level score offsets cause `0.50` and single-group `tau_val` thresholds to fail.
4. **Rank 4 (Not a Cause) — Preprocessing Pipeline Mismatch:** No extraction or schema mismatch exists; both subsets share the exact 926D contract and `LANCZOS` `224×224` pipeline.

---

## 7. Final Verdict

**PASS WITH LIMITATIONS** — The Stage 23 forensic audit cleanly isolates face-scale FFT confounding (`grp_828`) and identity-spectrum confounding (`grp_469`) as the primary drivers of Stage 22 errors, with no pipeline defects or data leakage.
