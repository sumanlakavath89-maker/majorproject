"""
=============================================================================
Ablation Study: Scientific Visualization Engine
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Produces publication-quality figures:
1. ablation_metrics_bar.png: Comparison of Acc, Prec, Rec, Spec, F1, Balanced Acc, ROC-AUC.
2. ablation_roc_curves.png: Overlaid ROC curves with AUC annotations & chance line.
3. confusion_matrices.png: 3-panel confusion matrix comparison (FFT-only, ViT-only, Fusion).
4. training_loss_curves.png: Convergence curves for trained models.
5. radar_comparison.png: Multidimensional radar chart comparing the 3 configurations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

# Configure clean aesthetic publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
})

# Color palette for ablation configurations
CONFIG_COLORS = {
    "FFT-only (158-d)": "#E65100",        # Deep Orange
    "ViT-only (768-d)": "#1565C0",        # Deep Blue
    "FFT + ViT Fusion (926-d)": "#2E7D32"  # Forest Green
}


def plot_metrics_comparison_bar(
    metrics_by_config: Dict[str, Dict[str, float]],
    save_path: Path,
    title_suffix: str = "Test Set (Default Threshold \u03c4 = 0.50)",
) -> None:
    """
    Generate grouped bar chart comparing performance metrics across the 3 configurations.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall / Sens."),
        ("specificity", "Specificity"),
        ("f1_score", "F1-Score"),
        ("balanced_accuracy", "Bal. Accuracy"),
        ("roc_auc", "ROC-AUC"),
    ]

    configs = list(metrics_by_config.keys())
    n_configs = len(configs)
    n_metrics = len(metric_keys)

    x = np.arange(n_metrics)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    for i, cfg_name in enumerate(configs):
        cfg_metrics = metrics_by_config[cfg_name]
        values = [cfg_metrics.get(k, 0.0) * 100 for k, _ in metric_keys]
        offset = (i - (n_configs - 1) / 2) * width
        color = CONFIG_COLORS.get(cfg_name, "#455A64")

        bars = ax.bar(x + offset, values, width, label=cfg_name, color=color, alpha=0.9, edgecolor="black", linewidth=0.8)

        # Value labels above bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="semibold",
            )

    ax.set_ylabel("Metric Score (%)", fontweight="bold")
    ax.set_title(f"Ablation Performance Comparison: {title_suffix}", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys], fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_roc_curves_comparison(
    roc_data_by_config: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: Path,
) -> None:
    """
    Generate overlaid Receiver Operating Characteristic (ROC) curves.
    roc_data_by_config: Dict mapping cfg_name -> (fpr, tpr, roc_auc)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)

    for cfg_name, (fpr, tpr, auc) in roc_data_by_config.items():
        color = CONFIG_COLORS.get(cfg_name, "#333333")
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.5,
            label=f"{cfg_name} (AUC = {auc:.4f})",
        )

    # Diagonal chance line
    ax.plot([0, 1], [0, 1], linestyle="--", color="#757575", linewidth=1.5, label="Chance (AUC = 0.5000)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontweight="bold")
    ax.set_title("Test Set ROC Curves: Multimodal vs. Unimodal Ablation", fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrices_grid(
    cms_by_config: Dict[str, np.ndarray],
    save_path: Path,
    class_names: Tuple[str, str] = ("Real", "Deepfake"),
) -> None:
    """
    Plot 3-panel side-by-side confusion matrices.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    configs = list(cms_by_config.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

    cmaps = ["Oranges", "Blues", "Greens"]

    for idx, (cfg_name, cm) in enumerate(cms_by_config.items()):
        ax = axes[idx]
        cmap = cmaps[idx % len(cmaps)]

        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(cfg_name, fontweight="bold", pad=10)

        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, fontweight="bold")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names, fontweight="bold")

        # Cell annotations
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=14,
                    fontweight="bold",
                )

        ax.set_ylabel("Ground Truth Label", fontweight="bold")
        ax.set_xlabel("Predicted Label", fontweight="bold")

    plt.suptitle("Confusion Matrix Comparison Across Ablation Configurations", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_training_loss_curves(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Path,
) -> None:
    """
    Plot train vs validation loss convergence across epochs.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Panel 1: Loss
    ax_loss = axes[0]
    for cfg_name, hist in histories.items():
        epochs = hist["epoch"]
        color = CONFIG_COLORS.get(cfg_name, "#333333")
        ax_loss.plot(epochs, hist["train_loss"], linestyle="--", color=color, alpha=0.6, label=f"{cfg_name} (Train)")
        ax_loss.plot(epochs, hist["val_loss"], linestyle="-", color=color, linewidth=2.0, label=f"{cfg_name} (Val)")

    ax_loss.set_title("Training and Validation Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch", fontweight="bold")
    ax_loss.set_ylabel("BCE Loss", fontweight="bold")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    ax_loss.legend(frameon=True, fontsize=8.5)

    # Panel 2: Validation Accuracy
    ax_acc = axes[1]
    for cfg_name, hist in histories.items():
        epochs = hist["epoch"]
        color = CONFIG_COLORS.get(cfg_name, "#333333")
        ax_acc.plot(epochs, [a * 100 for a in hist["val_acc"]], linestyle="-", color=color, linewidth=2.0, label=f"{cfg_name} Val Acc")

    ax_acc.set_title("Validation Accuracy Across Epochs", fontweight="bold")
    ax_acc.set_xlabel("Epoch", fontweight="bold")
    ax_acc.set_ylabel("Accuracy (%)", fontweight="bold")
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(True, linestyle="--", alpha=0.5)
    ax_acc.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_radar_comparison(
    metrics_by_config: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """
    Generate spider / radar chart comparing multidimensional trade-offs.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    categories = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "Bal. Acc", "ROC-AUC"]
    key_mapping = ["accuracy", "precision", "recall", "specificity", "f1_score", "balanced_accuracy", "roc_auc"]
    num_vars = len(categories)

    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]  # Complete loop

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True), dpi=300)
    plt.xticks(angles[:-1], categories, color="#333333", size=10, fontweight="bold")

    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["20%", "40%", "60%", "80%", "100%"], color="#666666", size=8)
    plt.ylim(0, 1.05)

    for cfg_name, metrics in metrics_by_config.items():
        values = [metrics.get(k, 0.0) for k in key_mapping]
        values += values[:1]  # Complete loop
        color = CONFIG_COLORS.get(cfg_name, "#455A64")

        ax.plot(angles, values, linewidth=2.2, linestyle="solid", label=cfg_name, color=color)
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=True, edgecolor="#CCCCCC", fontsize=9.5)
    ax.set_title("Multidimensional Radar Evaluation: Ablation Study", fontweight="bold", pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

