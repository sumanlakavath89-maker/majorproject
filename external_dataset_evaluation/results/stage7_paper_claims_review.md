# Stage 7 — IEEE Paper Claims Review

---

## Final Audit Status
**`2. READY WITH LIMITATIONS — paper can proceed with clearly documented limitations.`**

The experimental methodology is leak-free, reproducible, and free of threshold-tuning or external-data leakage. However, an IEEE Transactions-style manuscript must scope its claims strictly to what the data supports:

---

## Claims Supported vs. Unsupported

| Candidate Claim | Status | Required Qualification / Evidence |
|---|---|---|
| "Zero train/val/test leakage across FF++ pairs and zero overlap with Celeb-DF v2." | **SUPPORTED** | Verified by `leakage_audit.json`, `integrity_and_leakage_audit.json`, and `external_integrity_audit.json` (`0` SHA-256 overlaps). |
| "Degradation-augmented LOPO training (`full_60_40`, `mild_70_30`) improves fixed-threshold Balanced Accuracy and lowers FPR on Celeb-DF v2 vs. clean-only LN-MLP models." | **SUPPORTED** | `full_60_40`: `60.45%` `[0.565, 0.644]`; `mild_70_30`: `59.91%` `[0.556, 0.641]` vs. `improved_ln_fusion`: `52.45%` `[0.503, 0.547]` and `vit_scale_residual` (corr.): `52.12%` `[0.497, 0.548]`. |
| "Cross-dataset shift on Celeb-DF v2 co-occurs with strong mid/high-frequency FFT attenuation (`d = -2.53`) and ViT semantic shift (`cos = 0.8062`)." | **SUPPORTED** | Measured at video level (`N_ffpp=20` vs `N_celeb=518`) with 2,000-replicate bootstrap CIs. |
| "Our detector generalizes robustly to unseen real-world deepfakes / is production-ready." | **UNSUPPORTED (REJECT)** | `52%–63%` real-video FPR and `0.608–0.707` ROC-AUC on Celeb-DF v2 show substantial domain shift. |
| "Model A is statistically superior to Model B on FF++ C23." | **UNSUPPORTED (OVERCLAIMED)** | `G = 5` pairs (`N = 20` videos) is exploratory; report per-pair ranges and bootstrap CIs without significance claims. |
| "`legacy` vs. `mild_70_30` is a pure training-mixture ablation." | **UNSUPPORTED** | `legacy` differs in architecture (`BatchNorm` vs `LayerNorm`), split (`1` split vs `5`-fold ensemble), and preprocessing (`StandardScaler` vs `normalize_sample_modalities`). |
