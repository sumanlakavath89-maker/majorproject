"""
=============================================================================
Robustness Experiment: Visualization Module
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Generates publication-quality figures and comparative analysis charts:
  1. metrics_comparison_bar.png  - Grouped bar chart of Accuracy, Precision, Recall, F1, ROC-AUC
  2. category_summary_bar.png    - High-level category comparison (Baseline vs 4 Augmentations)
  3. roc_curves_comparison.png   - Overlaid ROC curves across test conditions
  4. sample_visualizations.png   - Side-by-side grid of augmented images and 2D-FFT spectra
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fourier.fft_analysis import compute_2d_fft, compute_log_magnitude_spectrum

logger = logging.getLogger(__name__)

# Configure clean aesthetic matplotlib styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})


def plot_metrics_comparison_bar(
    metrics_data: Dict[str, Any],
    output_path: Union[Path, str],
) -> Path:
    """
    Generate grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC
    across all individual test conditions.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conditions = list(metrics_data.keys())
    labels = [metrics_data[k]["display_name"] for k in conditions]

    accuracies = [metrics_data[k]["accuracy"] for k in conditions]
    precisions = [metrics_data[k]["precision"] for k in conditions]
    recalls = [metrics_data[k]["recall"] for k in conditions]
    f1_scores = [metrics_data[k]["f1_score"] for k in conditions]
    roc_aucs = [metrics_data[k]["roc_auc"] for k in conditions]

    x = np.arange(len(conditions))
    width = 0.16

    fig, ax = plt.subplots(figsize=(14, 7))

    rects1 = ax.bar(x - 2 * width, accuracies, width, label="Accuracy", color="#3b82f6", edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x - width, precisions, width, label="Precision", color="#10b981", edgecolor="black", linewidth=0.5)
    rects3 = ax.bar(x, recalls, width, label="Recall", color="#f59e0b", edgecolor="black", linewidth=0.5)
    rects4 = ax.bar(x + width, f1_scores, width, label="F1-Score", color="#8b5cf6", edgecolor="black", linewidth=0.5)
    rects5 = ax.bar(x + 2 * width, roc_aucs, width, label="ROC-AUC", color="#ef4444", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Metric Score (0.0 - 1.0)")
    ax.set_title("Performance Comparison Across Visual Robustness Conditions (FFT + ViT)", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontweight="semibold")
    ax.set_ylim(0.0, 1.08)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved metrics comparison bar chart to %s", output_path)
    return output_path


def plot_category_summary_bar(
    metrics_data: Dict[str, Any],
    output_path: Union[Path, str],
) -> Path:
    """
    Generate bar chart comparing the 5 primary groups:
    Baseline vs Low-Resolution vs JPEG Compression vs Gaussian Noise vs Blur.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Categories
    categories = [
        ("baseline", "Original (Baseline)"),
        ("low_resolution", "Low-Resolution"),
        ("jpeg_compression", "JPEG Compression"),
        ("gaussian_noise", "Gaussian Noise"),
        ("blur", "Gaussian Blur"),
    ]

    labels = []
    accs, precs, recs, f1s, aucs = [], [], [], [], []

    for cat_key, cat_label in categories:
        labels.append(cat_label)
        cat_items = [m for m in metrics_data.values() if m["category"] == cat_key]
        if not cat_items:
            continue
        accs.append(float(np.mean([m["accuracy"] for m in cat_items])))
        precs.append(float(np.mean([m["precision"] for m in cat_items])))
        recs.append(float(np.mean([m["recall"] for m in cat_items])))
        f1s.append(float(np.mean([m["f1_score"] for m in cat_items])))
        aucs.append(float(np.mean([m["roc_auc"] for m in cat_items])))

    x = np.arange(len(labels))
    width = 0.16

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(x - 2 * width, accs, width, label="Accuracy", color="#2563eb", edgecolor="black", linewidth=0.5)
    ax.bar(x - width, precs, width, label="Precision", color="#059669", edgecolor="black", linewidth=0.5)
    ax.bar(x, recs, width, label="Recall", color="#d97706", edgecolor="black", linewidth=0.5)
    ax.bar(x + width, f1s, width, label="F1-Score", color="#7c3aed", edgecolor="black", linewidth=0.5)
    ax.bar(x + 2 * width, aucs, width, label="ROC-AUC", color="#dc2626", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Robustness Summary: Baseline vs 4 Real-World Degradation Categories", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="semibold")
    ax.set_ylim(0.0, 1.08)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved category summary chart to %s", output_path)
    return output_path


def plot_roc_curves_comparison(
    metrics_data: Dict[str, Any],
    output_path: Union[Path, str],
) -> Path:
    """
    Generate overlaid Receiver Operating Characteristic (ROC) curves across test conditions.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 8))

    colors = {
        "baseline": "#1e3a8a",          # Deep navy
        "low_res_mild": "#0284c7",      # Sky blue
        "low_res_severe": "#0369a1",    # Dark sky blue
        "jpeg_mild": "#16a34a",         # Green
        "jpeg_severe": "#15803d",       # Dark green
        "noise_mild": "#d97706",        # Amber
        "noise_severe": "#b45309",      # Dark amber
        "blur_mild": "#9333ea",         # Purple
        "blur_severe": "#6b21a8",       # Dark purple
    }

    linestyles = {
        "baseline": "-",
        "low_res_mild": "--",
        "low_res_severe": ":",
        "jpeg_mild": "--",
        "jpeg_severe": ":",
        "noise_mild": "--",
        "noise_severe": ":",
        "blur_mild": "--",
        "blur_severe": ":",
    }

    for key, m in metrics_data.items():
        roc_pts = m.get("roc_curve", {})
        fpr = roc_pts.get("fpr", [])
        tpr = roc_pts.get("tpr", [])
        auc_val = m.get("roc_auc", 0.5)

        if not fpr or not tpr:
            continue

        c = colors.get(key, "#64748b")
        ls = linestyles.get(key, "-")
        lw = 2.5 if key == "baseline" else 1.8
        lbl = f"{m['display_name']} (AUC = {auc_val:.3f})"

        ax.plot(fpr, tpr, color=c, linestyle=ls, linewidth=lw, label=lbl)

    # Diagonal random guess line
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="Random Guess (AUC = 0.500)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Under Visual Corruptions", fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved ROC curves comparison to %s", output_path)
    return output_path


def generate_sample_visualizations_grid(
    sample_real_path: Union[Path, str],
    sample_deepfake_path: Union[Path, str],
    augmented_images_dir: Union[Path, str],
    output_path: Union[Path, str],
) -> Path:
    """
    Generate a visual gallery showing a real and deepfake face sample across each
    corruption condition, paired with its 2D-FFT log-magnitude spectrum.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aug_dir = Path(augmented_images_dir)

    conditions_to_show = [
        ("baseline", "Original"),
        ("low_res_severe", "Low-Res (56x56)"),
        ("jpeg_severe", "JPEG (Q=30)"),
        ("noise_severe", "Noise (σ=30)"),
        ("blur_severe", "Blur (r=3.0)"),
    ]

    fig, axes = plt.subplots(len(conditions_to_show), 4, figsize=(14, 3.2 * len(conditions_to_show)))

    real_stem = Path(sample_real_path).stem
    fake_stem = Path(sample_deepfake_path).stem

    for idx, (cond_key, cond_title) in enumerate(conditions_to_show):
        # 1. Real Image
        if cond_key == "baseline":
            real_img = Image.open(sample_real_path).convert("RGB")
            fake_img = Image.open(sample_deepfake_path).convert("RGB")
        else:
            real_file = aug_dir / cond_key / "real" / f"{real_stem}_{cond_key}.png"
            fake_file = aug_dir / cond_key / "deepfake" / f"{fake_stem}_{cond_key}.png"
            real_img = Image.open(real_file).convert("RGB") if real_file.exists() else Image.open(sample_real_path).convert("RGB")
            fake_img = Image.open(fake_file).convert("RGB") if fake_file.exists() else Image.open(sample_deepfake_path).convert("RGB")

        # Compute FFT for Real
        real_gray = np.asarray(real_img.convert("L"), dtype=np.float64) / 255.0
        real_fft = compute_2d_fft(real_gray)
        real_logmag = compute_log_magnitude_spectrum(real_fft)

        # Compute FFT for Deepfake
        fake_gray = np.asarray(fake_img.convert("L"), dtype=np.float64) / 255.0
        fake_fft = compute_2d_fft(fake_gray)
        fake_logmag = compute_log_magnitude_spectrum(fake_fft)

        # Plot row
        # Col 0: Real Image
        axes[idx, 0].imshow(real_img)
        axes[idx, 0].set_title(f"Real Face [{cond_title}]", fontsize=10, fontweight="bold")
        axes[idx, 0].axis("off")

        # Col 1: Real FFT Log-Mag
        im1 = axes[idx, 1].imshow(real_logmag, cmap="inferno")
        axes[idx, 1].set_title(f"Real 2D-FFT Spectrum", fontsize=10)
        axes[idx, 1].axis("off")

        # Col 2: Deepfake Image
        axes[idx, 2].imshow(fake_img)
        axes[idx, 2].set_title(f"Deepfake Face [{cond_title}]", fontsize=10, fontweight="bold")
        axes[idx, 2].axis("off")

        # Col 3: Deepfake FFT Log-Mag
        im3 = axes[idx, 3].imshow(fake_logmag, cmap="inferno")
        axes[idx, 3].set_title(f"Deepfake 2D-FFT Spectrum", fontsize=10)
        axes[idx, 3].axis("off")

    fig.suptitle("Visual & Frequency-Domain Impact of Image Degradations (Real vs Deepfake)", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved sample visual gallery to %s", output_path)
    return output_path

