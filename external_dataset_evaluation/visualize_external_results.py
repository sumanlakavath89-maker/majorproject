"""
Visualization Generator for External Dataset Evaluation Results.

All generated figures are saved strictly inside `external_dataset_evaluation/figures/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

EXT_EVAL_DIR = Path(__file__).resolve().parent


def generate_external_figures(
    video_predictions_csv: Path,
    summary_metrics_csv: Path,
    figures_dir: Optional[Path] = None,
    aggregation: str = "mean",
) -> List[Path]:
    """Generate ROC curves, PR curves, and cross-dataset Balanced Accuracy / AUC charts."""
    out_dir = Path(figures_dir) if figures_dir else (EXT_EVAL_DIR / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    vdf = pd.read_csv(video_predictions_csv)
    sdf = pd.read_csv(summary_metrics_csv)
    vdf = vdf[vdf["aggregation"] == aggregation]
    sdf = sdf[sdf["aggregation"] == aggregation]

    saved: List[Path] = []
    datasets = sorted(vdf["dataset_name"].unique())
    models = sorted(vdf["model"].unique())

    # 1. Cross-dataset Balanced Accuracy & ROC-AUC grouped bar chart
    if not sdf.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        x = np.arange(len(datasets))
        width = 0.8 / max(len(models), 1)
        for idx, m in enumerate(models):
            sub = sdf[sdf["model"] == m].set_index("dataset_name")
            bal_vals = [float(sub.loc[d, "balanced_accuracy"]) if d in sub.index else 0.0 for d in datasets]
            auc_vals = [float(sub.loc[d, "roc_auc"]) if d in sub.index else 0.0 for d in datasets]
            offset = (idx - (len(models) - 1) / 2.0) * width
            axes[0].bar(x + offset, bal_vals, width, label=m)
            axes[1].bar(x + offset, auc_vals, width, label=m)

        axes[0].set_title(f"External Balanced Accuracy ({aggregation}, tau=0.50)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(datasets, rotation=15)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        axes[0].legend(fontsize=8)

        axes[1].set_title(f"External ROC-AUC ({aggregation})")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(datasets, rotation=15)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        bar_path = out_dir / f"external_model_comparison_{aggregation}.png"
        fig.savefig(bar_path, dpi=180)
        plt.close(fig)
        saved.append(bar_path)

    # 2. Per-dataset ROC & PR curves
    for ds_name in datasets:
        sub_v = vdf[vdf["dataset_name"] == ds_name]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for m in models:
            msub = sub_v[sub_v["model"] == m]
            y_true = msub["label_int"].to_numpy()
            y_prob = msub["video_prob"].to_numpy()
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            axes[0].plot(fpr, tpr, label=f"{m} (AUC={auc(fpr, tpr):.3f})")
            axes[1].plot(rec, prec, label=f"{m} (PR={auc(rec, prec):.3f})")

        axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
        axes[0].set_title(f"{ds_name} — ROC Curves")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(fontsize=8)

        axes[1].set_title(f"{ds_name} — Precision-Recall Curves")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        curve_path = out_dir / f"{ds_name}_roc_pr_curves_{aggregation}.png"
        fig.savefig(curve_path, dpi=180)
        plt.close(fig)
        saved.append(curve_path)

    return saved
