# Stage 6 — Final Cross-Dataset Generalization Findings

---

## 1. Best-Performing Model Under Fixed `tau = 0.50` Evaluation
- **Best Overall Fixed-Threshold Model:** **`full_60_40`** achieves the highest Celeb-DF v2 Accuracy (`67.76%`), highest Balanced Accuracy (`60.45%`, 95% CI `[0.565, 0.644]`), lowest Brier score (`0.2165`), and lowest ECE (`0.0650`).
- **Close Runner-Up (Lowest Real FPR):** **`mild_70_30`** achieves `59.91%` BalAcc (`60.32%` `median`, 95% CI `[0.556, 0.641]`) with the lowest false-positive rate (`52.25%` `mean`, `51.12%` `median`) and highest precision (`72.49%`), making it the strongest balanced candidate among models already integrated into the application.
- **Highest Ranking / Uncalibrated Discrimination:** **`legacy`** achieves the highest ROC-AUC (`0.7066`, 95% CI `[0.657, 0.754]`) and PR-AUC (`0.8053`), **but** is unusable at `tau = 0.50` due to extreme positive-class saturation (`92.70%` FPR; `97.22%` on `Celeb-real`).

---

## 2. Observed Evidence vs. Hypotheses

### Observed Evidence (Directly Measured)
1. **Two Distinct Model Regimes on Celeb-DF v2:**
   - All three models trained **solely on clean FF++ `c23`** (`legacy`, `improved_ln_fusion`, corrected `vit_scale_residual`) suffer severe positive-bias shift (`89.89%–92.70%` FPR, `52.12%–52.62%` BalAcc).
   - All three models trained with **degradation/domain regularization** (`full_60_40`, `mild_70_30`, `fft_dom_vit25`) reduce FPR by `30–40 pp` (`52.25%–62.92%`) and achieve `58.09%–60.45%` BalAcc (statistically separated from the clean-only group's `[0.497, 0.549]` BalAcc CIs).
2. **Measured Input Distribution Shifts (FF++ `c23` vs. Celeb-DF v2):**
   - **FFT High-Frequency Attenuation:** Video-level Cohen's `d = -2.47` to `-2.53` across bins `78–116`, consistent across `Celeb-real`, `YouTube-real`, and `Celeb-synthesis`.
   - **ViT Semantic Shift:** Video-level centroid cosine similarity `0.8062` (95% CI `[0.7125, 0.8413]`), with `298 / 768` dimensions shifting by `|d| > 0.5`.
   - **Resolution-Driven Crop Scale:** Celeb-DF frames are `2.36×` smaller (`811×484` vs `1239×708`), producing `2.50×` smaller raw face crops (`24,175` vs `60,498 px²`) while keeping normalized face-to-frame fraction (`0.0633` vs `0.0738`) and aspect ratio (`0.728` vs `0.727`) similar.
3. **Why `fft_dom_vit25` Drops Most From FF++ (`0.7536 -> 0.6077` ROC-AUC):**
   - Upweighting FFT (`alpha_vit = 0.25`) makes `fft_dom_vit25` rely heavily on mid/high-frequency bins that experience a `-2.5` SD shift across both real and fake Celeb-DF videos.

### Hypotheses (Not Yet Isolated Causally)
- *Synthesis-Method vs. Codec Shift:* We cannot separate how much of the `0.64–0.71` ROC-AUC ceiling is due to `Celeb-synthesis` blending artifacts differing from FF++ `Deepfakes` versus YouTube H.264 recompression and celebrity identity diversity without running the Stage 4 controlled ablations on multi-method FF++.

---

## 3. Limitations & Deployment Conclusion
- **Not Production-Ready:** Even the best fixed-threshold models (`full_60_40` at `60.45%` BalAcc, `mild_70_30` at `59.91%` BalAcc) have `52%–63%` false-positive rates on authentic Celeb-DF videos. Both `legacy` and `mild_70_30` must remain labeled as uncalibrated research prototypes.
- **Path Forward:** Multi-method FF++ training (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), larger pair counts (`G >= 30+`), H.264 CRF-sweep augmentation, and external evaluation on DFDC and DeeperForensics-1.0.
