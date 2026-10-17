"""
=============================================================================
Phase 3: ViT Feature Visualization
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module provides visual diagnostics for extracted ViT embeddings:
  1. Spatial Activation Heatmap: Projects 14x14 patch norms onto the original image.
  2. CLS Embedding Norm Distribution: Compares feature vector norms between classes.
  3. Feature summary diagnostic figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vit.vit_extractor import ViTEmbeddingResult


def save_spatial_heatmap_figure(
    result: ViTEmbeddingResult,
    output_path: Path,
) -> bool:
    """
    Generate and save a 2-panel figure showing the input image and its
    14x14 ViT spatial patch embedding activation heatmap (L2 norm per patch).

    Parameters
    ----------
    result : ViTEmbeddingResult
        Extracted features for an image.
    output_path : Path
        Destination image path.

    Returns
    -------
    bool
        True if figure was generated and saved successfully, False otherwise.
    """
    if result.error or result.spatial_grid is None:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Compute patch energy map: L2 norm along the 768 feature channels
        patch_norm_map = np.linalg.norm(result.spatial_grid, axis=-1)  # (14, 14)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=120)
        fig.patch.set_facecolor("#0F172A")

        # Left: Original RGB Image
        with Image.open(result.image_path) as pil_img:
            img_rgb = pil_img.convert("RGB")
            axes[0].imshow(img_rgb)
        axes[0].set_title(
            f"Input [{result.class_label.upper()}]: {result.image_path.name}",
            color="#E2E8F0",
            fontsize=11,
            pad=8,
        )
        axes[0].axis("off")

        # Right: ViT 14x14 Spatial Activation Map
        im = axes[1].imshow(patch_norm_map, cmap="magma", interpolation="nearest")
        axes[1].set_title(
            f"ViT-B/16 Spatial Patch Norms (14x14 grid, 768-d)",
            color="#E2E8F0",
            fontsize=11,
            pad=8,
        )
        axes[1].set_xticks(range(0, 14, 2))
        axes[1].set_yticks(range(0, 14, 2))
        axes[1].tick_params(colors="#94A3B8")
        axes[1].spines["bottom"].set_color("#334155")
        axes[1].spines["top"].set_color("#334155")
        axes[1].spines["left"].set_color("#334155")
        axes[1].spines["right"].set_color("#334155")

        cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color="#94A3B8")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94A3B8")
        cbar.set_label("Patch L2 Feature Norm", color="#94A3B8", fontsize=9)

        plt.suptitle(
            "Phase 3: Vision Transformer Spatial Feature Extraction Preview",
            color="#38BDF8",
            fontsize=13,
            weight="bold",
            y=0.98,
        )
        plt.tight_layout()
        plt.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


def save_embedding_comparison_chart(
    real_results: List[ViTEmbeddingResult],
    fake_results: List[ViTEmbeddingResult],
    output_path: Path,
) -> bool:
    """
    Generate diagnostic chart comparing CLS and patch embedding norms
    between real and deepfake classes.

    Parameters
    ----------
    real_results : List[ViTEmbeddingResult]
        Real image extraction results.
    fake_results : List[ViTEmbeddingResult]
        Deepfake image extraction results.
    output_path : Path
        Destination image path.

    Returns
    -------
    bool
        True if figure saved successfully, False otherwise.
    """
    real_valid = [r for r in real_results if r.error is None and r.cls_token is not None]
    fake_valid = [r for r in fake_results if r.error is None and r.cls_token is not None]

    if not real_valid and not fake_valid:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        real_cls_norms = [float(np.linalg.norm(r.cls_token)) for r in real_valid]
        fake_cls_norms = [float(np.linalg.norm(r.cls_token)) for r in fake_valid]

        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#1E293B")

        data = []
        labels = []
        colors = []

        if real_cls_norms:
            data.append(real_cls_norms)
            labels.append(f"Real (N={len(real_cls_norms)})")
            colors.append("#38BDF8")
        if fake_cls_norms:
            data.append(fake_cls_norms)
            labels.append(f"Deepfake (N={len(fake_cls_norms)})")
            colors.append("#F43F5E")

        bplot = ax.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            medianprops=dict(color="#FFFFFF", linewidth=2),
            boxprops=dict(linewidth=1.5),
            whiskerprops=dict(color="#94A3B8", linewidth=1.5),
            capprops=dict(color="#94A3B8", linewidth=1.5),
            flierprops=dict(marker="o", color="#F59E0B", alpha=0.6),
        )

        for patch, color in zip(bplot["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(
            "ViT-B/16 CLS Embedding L2 Norm Comparison (Feature Diagnostic)",
            color="#E2E8F0",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        ax.set_ylabel("L2 Norm of [CLS] Token (768-d)", color="#94A3B8", fontsize=10)
        ax.tick_params(colors="#94A3B8")
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        plt.tight_layout()
        plt.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False
