# Complete Project Research Limitations (IEEE Manuscript Scope)

## 1. Development Dataset Limitations (FF++ C23)
- **Small Independent Sample Size (`G = 5` pairs, `N = 20` videos):** Cross-pair variance is large; formal statistical significance testing (`p < 0.05`) between models on FF++ is underpowered.
- **Single Manipulation Method (`Deepfakes`):** `Face2Face`, `FaceSwap`, and `NeuralTextures` are absent from training and FF++ evaluation.
- **Correlated Frame Samples:** The `640` LOPO frames (`32` frames × `20` videos) are autocorrelated within videos; video-level (`N = 20`) and pair-level (`G = 5`) summaries must accompany frame-level metrics.
- **Validation Threshold Instability:** Only `4` validation videos (`2` real, `2` fake) per fold exist for Youden threshold tuning (`SD 0.193–0.323`), forcing reliance on uncalibrated `tau = 0.50` or external benchmarks.
- **Subject-Identity Confounding:** In `vit_l2` space, unsupervised Silhouette score is `0.6846` by subject vs. `0.0046` by class (`identity_quality_bias_experiment/`).

---

## 2. External Generalization & Calibration Limitations (Celeb-DF v2, `N = 518`)
- **Substantial Domain Shift:** Clean-only FF++ models (`legacy`, `improved_ln_fusion`, corrected `vit_scale_residual`) suffer `89.89%–92.70%` false-positive rates on authentic Celeb-DF videos at `tau = 0.50`. Degradation-augmented models (`full_60_40` `60.45%` BalAcc, `mild_70_30` `59.91%` BalAcc) reduce FPR to `52.25%–62.92%`, which remains far from production readiness.
- **Shared Identities in Celeb-DF:** The `518` official test videos share celebrity identities across `Celeb-real` and `Celeb-synthesis`.
- **Unverified External Benchmarks:** `DFDC` and `DeeperForensics-1.0` adapters are implemented and unit-tested, but no local DFDC or DeeperForensics-1.0 evaluation has been run yet.
- **Baseline Comparability:** `legacy` (`MultimodalFusionClassifier`, single `96`-frame split) is not architecturally or split-comparable to the 5-fold `BalancedLayerNormFusionMLP` LOPO models.
