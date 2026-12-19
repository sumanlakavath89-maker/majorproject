# Stage 7 — Statistical Validity Audit

---

## 1. Threshold Selection & Calibration Methodology
- **Fixed Threshold (`tau = 0.50`):** All Celeb-DF v2 metrics (`run_external_evaluation.py#L61`) and primary FF++ comparisons (`default_0.5` / `fixed_0.50`) use an uncalibrated, pre-specified `0.50` cutoff without test-label optimization.
- **Validation-Threshold Instability (Observed in FF++):** Earlier Youden threshold audits (`video_level_robustness_evaluation/video_condition_metrics.csv`, `threshold_stability_evaluation/`) showed high fold-to-fold variance (`4` validation videos/fold), confirming that post-hoc thresholding on `G = 5` pairs is statistically unstable.
- **Calibration Reporting:** Celeb-DF v2 Brier score and 10-bin ECE (`compute_ece` in `run_external_evaluation.py#L65-L83`) are properly computed on the `518` video-level probabilities (`mean`, `median`, `trimmed_mean`).

---

## 2. Unit of Analysis & Bootstrap Confidence Intervals
- **Frame-vs.-Video Independence:**
  - *FF++ Image-Level LOPO (`N = 640` frames):* Frames within each of the `20` videos (`32` frames/video) are **not independent**; pooled `N = 640` metrics must be interpreted alongside `N = 20` video-level evaluations (`video_level_robustness_evaluation/`) and `G = 5` pair-level summaries.
  - *Celeb-DF v2 External Evaluation (`N = 518` videos):* All primary metrics, subgroup analyses, Stage 4 FFT/ViT shift checks (`N_ffpp = 20` vs `N_celeb = 518`), and 2,000-replicate stratified bootstrap 95% CIs (`celeb_df_bootstrap_ci95.csv`, `vit_scale_residual_corrected_bootstrap_ci95.csv`) operate at the **video level** (never treating correlated frames as independent).
- **Residual Correlation Risk in Celeb-DF:** Multiple clips in Celeb-DF share celebrity identities (`pair_or_subject_id`), so `518` videos are not `518` independent identities; this should be noted as a limitation.

---

## 3. Small-Sample FF++ Limitations (`G = 5` Pairs, `N = 20` Videos)
- With only `5` pairs (`1` manipulation method: `Deepfakes` `c23`), cross-pair variance is large and formal null-hypothesis significance testing (`p < 0.05`) between models on FF++ is underpowered.
- **Controlled Degradation Comparisons:** FF++ 8-condition image degradations (`clean_degradation_balanced_evaluation/run_balanced_lopo.py`) and 4-condition video degradations (`run_video_level_robustness.py`) are **valid controlled comparisons** because identical deterministic transforms are applied to the exact same `20` source videos. Conversely, Celeb-DF v2 vs. FF++ comparisons are **observational cross-dataset benchmarks** where codec, resolution, identity, and synthesis method all co-vary.
