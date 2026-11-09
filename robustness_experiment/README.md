# Deepfake Detection Robustness Experiment

## Overview
This package implements an isolated, self-contained **Robustness & Degradation Analysis Suite** for evaluating the pre-trained **Fourier Transform (FFT) + Vision Transformer (ViT-Base/16)** multimodal deepfake detection model under realistic visual corruptions.

### Key Objectives
- **Zero Retraining or Fine-Tuning:** The evaluation directly tests the generalization ability of the existing model weights (`outputs/fusion/checkpoints/best_checkpoint.pt`) and fitted scaler (`scaler.pkl`).
- **Zero Modification to Original Code/Data:** The original codebase (`fourier/`, `vit/`, `fusion/`, `inference/`, `main.py`) and datasets are completely untouched.
- **Realistic Digital Degradations:** Tests the model across 4 primary real-world digital corruption categories:
  1. **Low-Resolution Downsampling:** $112\times 112$ (Mild, $2\times$) and $56\times 56$ (Severe, $4\times$) resampled back to $224\times 224$.
  2. **JPEG Compression:** Re-quantization at Quality factors $Q=60$ (Mild) and $Q=30$ (Severe).
  3. **Gaussian Noise:** Electronic sensor noise at $\sigma=15.0$ (Mild) and $\sigma=30.0$ (Severe).
  4. **Gaussian Blur:** Camera defocus and motion blur at radius $r=1.5$ (Mild) and $r=3.0$ (Severe).
- **Comprehensive Evidentiary Metrics:** Computes Accuracy, Precision, Recall, Specificity, F1-Score, Balanced Accuracy, and Area Under the ROC Curve (ROC-AUC) across all conditions.

---

## Directory Structure

```
robustness_experiment/
├── __init__.py                  # Package exports
├── augmentations.py             # Pure, reproducible augmentation functions
├── evaluator.py                 # Core evaluation engine (loads existing predictor & test manifest)
├── visualizer.py                # Publication-quality plotting and comparison generator
├── run_experiment.py            # CLI entry point runner
├── README.md                    # This documentation file
└── results/                     # All generated outputs (created upon execution)
    ├── augmented_images/        # All saved augmented test images
    │   ├── low_res_mild/
    │   ├── low_res_severe/
    │   ├── jpeg_mild/
    │   ├── jpeg_severe/
    │   ├── noise_mild/
    │   ├── noise_severe/
    │   ├── blur_mild/
    │   └── blur_severe/
    ├── metrics/                 # JSON structured metric files
    │   └── robustness_metrics.json
    ├── csv/                     # Formatted CSV reports
    │   ├── robustness_comparison.csv
    │   └── per_sample_predictions.csv
    ├── graphs/                  # Matplotlib visual graphs (300 DPI)
    │   ├── metrics_comparison_bar.png
    │   ├── category_summary_bar.png
    │   ├── roc_curves_comparison.png
    │   └── sample_visualizations.png
    └── robustness_report.txt    # Human-readable formatted summary report
```

---

## How to Run

From the `DeepfakeDetection/` directory:

```powershell
# Run the complete robustness experiment (default threshold 0.50 on CPU)
python -m robustness_experiment.run_experiment

# Or directly execute the script
python robustness_experiment/run_experiment.py

# Optional: Run with a custom decision threshold
python robustness_experiment/run_experiment.py --threshold 0.60
```

---

## Evaluated Conditions

| Condition Key | Category | Severity | Description |
| :--- | :--- | :--- | :--- |
| `baseline` | Baseline | None | Original uncorrupted FaceForensics++ c23 test images |
| `low_res_mild` | Low-Resolution | Mild | Downsample $2\times$ to $112\times 112$ and upsample back to $224\times 224$ |
| `low_res_severe` | Low-Resolution | Severe | Downsample $4\times$ to $56\times 56$ and upsample back to $224\times 224$ |
| `jpeg_mild` | JPEG Compression | Mild | Re-compress with JPEG quality factor $Q = 60$ |
| `jpeg_severe` | JPEG Compression | Severe | Re-compress with JPEG quality factor $Q = 30$ |
| `noise_mild` | Gaussian Noise | Mild | Additive zero-mean Gaussian noise with $\sigma = 15.0$ |
| `noise_severe` | Gaussian Noise | Severe | Additive zero-mean Gaussian noise with $\sigma = 30.0$ |
| `blur_mild` | Gaussian Blur | Mild | Gaussian smoothing with radius $r = 1.5$ pixels |
| `blur_severe` | Gaussian Blur | Severe | Gaussian smoothing with radius $r = 3.0$ pixels |

---

## Output Artifacts & Verification

1. **`results/metrics/robustness_metrics.json`**: Complete numerical breakdown, per-condition confusion matrices, and ROC curve coordinate points.
2. **`results/csv/robustness_comparison.csv`**: Formatted spreadsheet ready for insertion into LaTeX or Word reports.
3. **`results/csv/per_sample_predictions.csv`**: Granular itemized record of each individual test sample's prediction, ground truth, logit, and probability.
4. **`results/graphs/`**: High-resolution PNGs illustrating performance trends across corruptions.

