# Pair Failure Analysis Report: `469_481` (False Negatives) & `866_878` (False Positives)

> [!NOTE]
> **Exploratory Scope:** The dataset contains only `G = 5` independent video pairs (`Deepfakes` `c23` only). All findings are exploratory diagnostics on frozen predictions and cached features, not statistically conclusive population claims.

## 1. Per-Video Score & Geometry Breakdown (`clean_224`, `mild_70_30`)

| Pair | Video (`Class`) | Crop `W x H` (Mean) | Crop Area | `mild_70_30` Mean Prob | `full_60_40` Mean Prob | `improved_ln` Mean Prob |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `183_253` | `183` (real) | `244.8 x 339.0` | 82992 | 0.1893 | 0.2504 | 0.2582 |
| `183_253` | `183_253` (deepfake) | `236.5 x 329.2` | 77850 | 0.5183 | 0.3859 | 0.6273 |
| `183_253` | `253` (real) | `274.2 x 354.1` | 97608 | 0.2565 | 0.3479 | 0.5192 |
| `183_253` | `253_183` (deepfake) | `256.6 x 344.9` | 88568 | 0.8291 | 0.6304 | 0.8780 |
| `469_481` | `469` (real) | `158.4 x 237.3` | 37642 | 0.0197 | 0.0729 | 0.6003 |
| `469_481` | `469_481` (deepfake) | `160.5 x 232.7` | 37378 | 0.0255 | 0.0784 | 0.6912 |
| `469_481` | `481` (real) | `156.6 x 209.0` | 32736 | 0.0195 | 0.0652 | 0.0715 |
| `469_481` | `481_469` (deepfake) | `154.3 x 209.5` | 32360 | 0.0396 | 0.0830 | 0.0766 |
| `585_599` | `585` (real) | `193.6 x 259.2` | 50192 | 0.1331 | 0.2815 | 0.4632 |
| `585_599` | `585_599` (deepfake) | `188.6 x 255.5` | 48197 | 0.5130 | 0.4728 | 0.5078 |
| `585_599` | `599` (real) | `200.2 x 270.8` | 54243 | 0.1076 | 0.2777 | 0.4052 |
| `585_599` | `599_585` (deepfake) | `199.2 x 268.7` | 53544 | 0.1406 | 0.3479 | 0.4477 |
| `672_720` | `672` (real) | `171.8 x 229.6` | 39467 | 0.1179 | 0.2798 | 0.2291 |
| `672_720` | `672_720` (deepfake) | `170.3 x 227.4` | 38730 | 0.5756 | 0.6061 | 0.8861 |
| `672_720` | `720` (real) | `165.9 x 229.2` | 38071 | 0.3588 | 0.4421 | 0.6272 |
| `672_720` | `720_672` (deepfake) | `166.2 x 229.5` | 38171 | 0.2660 | 0.3706 | 0.3948 |
| `866_878` | `866` (real) | `240.6 x 341.0` | 82061 | 0.3690 | 0.4004 | 0.2500 |
| `866_878` | `866_878` (deepfake) | `242.4 x 328.3` | 79592 | 0.7866 | 0.5127 | 0.4514 |
| `866_878` | `878` (real) | `269.8 x 383.6` | 103515 | 0.9230 | 0.5934 | 0.6597 |
| `866_878` | `878_866` (deepfake) | `256.1 x 378.9` | 97035 | 0.9640 | 0.7366 | 0.8773 |

## 2. Out-of-Distribution Cosine Margin Diagnostics (`clean_224`)

| Pair | Modality | Actual Class | Sim to Other REAL | Sim to Other FAKE | Fake - Real Margin |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `183_253` | `fft_norm` | real | 0.9987 | 0.9984 | -0.0003 |
| `183_253` | `fft_norm` | deepfake | 0.9991 | 0.9990 | -0.0001 |
| `183_253` | `vit_l2` | real | 0.6935 | 0.6918 | -0.0017 |
| `183_253` | `vit_l2` | deepfake | 0.6928 | 0.7006 | +0.0078 |
| `469_481` | `fft_norm` | real | 0.9978 | 0.9985 | +0.0006 |
| `469_481` | `fft_norm` | deepfake | 0.9979 | 0.9985 | +0.0007 |
| `469_481` | `vit_l2` | real | 0.6725 | 0.6479 | -0.0246 |
| `469_481` | `vit_l2` | deepfake | 0.6948 | 0.6759 | -0.0189 |
| `585_599` | `fft_norm` | real | 0.9981 | 0.9976 | -0.0005 |
| `585_599` | `fft_norm` | deepfake | 0.9979 | 0.9976 | -0.0003 |
| `585_599` | `vit_l2` | real | 0.8201 | 0.8180 | -0.0021 |
| `585_599` | `vit_l2` | deepfake | 0.8175 | 0.8263 | +0.0088 |
| `672_720` | `fft_norm` | real | 0.9978 | 0.9983 | +0.0005 |
| `672_720` | `fft_norm` | deepfake | 0.9972 | 0.9980 | +0.0007 |
| `672_720` | `vit_l2` | real | 0.7414 | 0.7320 | -0.0094 |
| `672_720` | `vit_l2` | deepfake | 0.7193 | 0.7186 | -0.0007 |
| `866_878` | `fft_norm` | real | 0.9986 | 0.9980 | -0.0006 |
| `866_878` | `fft_norm` | deepfake | 0.9991 | 0.9987 | -0.0004 |
| `866_878` | `vit_l2` | real | 0.4657 | 0.4856 | +0.0198 |
| `866_878` | `vit_l2` | deepfake | 0.4568 | 0.4819 | +0.0251 |

## 3. Visualizations
- [pair_score_distributions.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/pair_score_distributions.png)
- [pair_condition_error_heatmaps.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/pair_condition_error_heatmaps.png)
- [fft_vit_geometry_diagnostics.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/fft_vit_geometry_diagnostics.png)
- [representative_fp_fn_montage.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/representative_fp_fn_montage.png)
