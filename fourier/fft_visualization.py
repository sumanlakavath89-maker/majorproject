"""
=============================================================================
Phase 2: Visualisation Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities
----------------
Save all Phase 2 visual output to disk as publication-ready PNG files:

1. save_spectrum_image()        – single spectrum panel (greyscale or colour-
                                   mapped) as an image file.
2. save_comparison_figure()     – 4-panel figure per image:
                                     original | grayscale | log-magnitude |
                                     phase spectrum.
3. save_radial_spectrum_plot()  – 1D radial power spectrum line chart.
4. save_class_comparison_figure() – side-by-side average spectra for two
                                     classes (for research exploration).

All functions use matplotlib with the non-interactive Agg backend so they
work in terminal / headless environments.  No plt.show() calls are made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")   # must be set before importing pyplot
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

from fourier.fft_analysis import FFTResult
from fourier.radial_spectrum import RadialSpectrumResult


# ---------------------------------------------------------------------------
# Colourmap used for spectra
# ---------------------------------------------------------------------------
_SPECTRUM_CMAP = "inferno"   # perceptually uniform, high-contrast


# ---------------------------------------------------------------------------
# Helper: normalise an array to [0, 1] for saving as uint8 image
# ---------------------------------------------------------------------------

def _normalise_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Linearly rescale array to [0, 255] uint8."""
    vmin, vmax = arr.min(), arr.max()
    if vmax - vmin < 1e-12:
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = (arr - vmin) / (vmax - vmin) * 255.0
    return scaled.astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Save a single spectrum panel as an image file
# ---------------------------------------------------------------------------

def save_spectrum_image(
    spectrum_array: np.ndarray,
    output_path: Path,
    title: str = "Spectrum",
    cmap: str = _SPECTRUM_CMAP,
    dpi: int = 150,
) -> bool:
    """
    Save a 2D spectrum array as a colour-mapped PNG.

    Parameters
    ----------
    spectrum_array : np.ndarray, shape (H, W)
        The spectrum data (e.g., log-magnitude or phase).
    output_path : Path
        Destination file path.
    title : str
        Figure title.
    cmap : str
        Matplotlib colourmap name.
    dpi : int
        Output resolution.

    Returns
    -------
    bool
        True on success, False on error.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0F172A")
        im = ax.imshow(spectrum_array, cmap=cmap, aspect="equal")
        ax.set_title(title, color="white", fontsize=11, pad=8)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="white")
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return True
    except Exception as exc:
        plt.close("all")
        print(f"  [!] save_spectrum_image failed for {output_path.name}: {exc}")
        return False


# ---------------------------------------------------------------------------
# 2. 4-panel comparison figure for a single image
# ---------------------------------------------------------------------------

def save_comparison_figure(
    result: FFTResult,
    output_path: Path,
    dpi: int = 200,
) -> bool:
    """
    Save a 4-panel figure:
        [Original RGB] | [Grayscale] | [Log-Magnitude Spectrum] | [Phase Spectrum]

    Parameters
    ----------
    result : FFTResult
        Populated FFTResult from fft_analysis.process_single_image().
    output_path : Path
        Destination PNG path.
    dpi : int
        Output resolution.

    Returns
    -------
    bool
        True on success.
    """
    if result.error is not None:
        print(f"  [!] Skipping comparison figure — FFT error: {result.error}")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Load original RGB for the first panel
        original_rgb = None
        try:
            with Image.open(result.image_path) as img:
                original_rgb = img.convert("RGB")
        except Exception:
            pass  # panel will show grayscale instead

        fig = plt.figure(figsize=(16, 4), facecolor="#0F172A")
        gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.25)

        panel_texts = [
            "Original (RGB)",
            "Grayscale (Input to FFT)",
            "Log-Magnitude Spectrum",
            "Phase Spectrum (radians)",
        ]

        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]

        # Panel 0 – original RGB or grayscale fallback
        if original_rgb is not None:
            axes[0].imshow(original_rgb)
        else:
            axes[0].imshow(result.grayscale_array, cmap="gray")

        # Panel 1 – grayscale
        axes[1].imshow(result.grayscale_array, cmap="gray")

        # Panel 2 – log-magnitude spectrum
        im2 = axes[2].imshow(result.log_magnitude, cmap=_SPECTRUM_CMAP)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # Panel 3 – phase spectrum
        im3 = axes[3].imshow(result.phase, cmap="twilight_shifted")
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

        for ax, txt in zip(axes, panel_texts):
            ax.set_title(txt, color="white", fontsize=9, pad=6)
            ax.axis("off")

        # Super-title with class label and filename
        label_colour = "#60A5FA" if result.class_label == "real" else "#F87171"
        fig.suptitle(
            f"[{result.class_label.upper()}]  {result.image_path.name}  "
            f"| Size: {result.image_size[0]}×{result.image_size[1]}",
            color=label_colour,
            fontsize=11,
            fontweight="bold",
            y=1.01,
        )

        plt.savefig(output_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return True

    except Exception as exc:
        plt.close("all")
        print(f"  [!] save_comparison_figure failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# 3. Radial power spectrum line chart
# ---------------------------------------------------------------------------

def save_radial_spectrum_plot(
    rps: RadialSpectrumResult,
    output_path: Path,
    label: str = "",
    color: str = "#60A5FA",
    dpi: int = 150,
) -> bool:
    """
    Plot the 1D radial power spectrum (log-power vs. radius) and save to PNG.

    Parameters
    ----------
    rps : RadialSpectrumResult
        Computed radial spectrum.
    output_path : Path
        Destination PNG path.
    label : str
        Legend label (e.g. image filename or class name).
    color : str
        Line colour.
    dpi : int
        Output resolution.

    Returns
    -------
    bool
    """
    if rps.error is not None:
        print(f"  [!] Skipping radial plot — error: {rps.error}")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="#0F172A")
        ax.set_facecolor("#1E293B")
        ax.plot(rps.radii, rps.log_power, color=color, linewidth=1.5,
                label=label or "power spectrum")
        ax.set_xlabel("Spatial Frequency (radius from DC, pixels)", color="white", fontsize=10)
        ax.set_ylabel("log(1 + Mean Power)", color="white", fontsize=10)
        ax.set_title("Azimuthally-Averaged Radial Power Spectrum", color="white",
                     fontsize=11, fontweight="bold")
        ax.tick_params(colors="white")
        ax.spines[:].set_edgecolor("#475569")
        ax.legend(facecolor="#334155", edgecolor="#475569", labelcolor="white", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3, color="#94A3B8")
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return True

    except Exception as exc:
        plt.close("all")
        print(f"  [!] save_radial_spectrum_plot failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# 4. Class-comparison figure (average log-magnitude + average radial power)
# ---------------------------------------------------------------------------

def save_class_comparison_figure(
    real_results: list[FFTResult],
    fake_results: list[FFTResult],
    real_mean_rps: Optional[np.ndarray],
    fake_mean_rps: Optional[np.ndarray],
    rps_radii: Optional[np.ndarray],
    output_path: Path,
    dpi: int = 200,
) -> bool:
    """
    Generate a 2-row figure comparing real and deepfake frequency features:

    Row 1 (top): up to 3 log-magnitude spectrum examples per class.
    Row 2 (bottom): average radial power spectrum curves overlaid.

    Parameters
    ----------
    real_results : list[FFTResult]
        FFT results for real images (up to 3 are shown).
    fake_results : list[FFTResult]
        FFT results for deepfake images (up to 3 are shown).
    real_mean_rps : np.ndarray or None
        Mean log-power curve for the real class.
    fake_mean_rps : np.ndarray or None
        Mean log-power curve for the deepfake class.
    rps_radii : np.ndarray or None
        Radii array (shared x-axis for RPS curves).
    output_path : Path
        Destination PNG path.
    dpi : int

    Returns
    -------
    bool
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_examples = 3
    valid_real = [r for r in real_results if r.error is None][:n_examples]
    valid_fake = [r for r in fake_results if r.error is None][:n_examples]
    n_cols = max(n_examples, 1)

    try:
        fig = plt.figure(figsize=(n_cols * 4 + 2, 9), facecolor="#0F172A")
        outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45,
                                  height_ratios=[2, 1])

        # ── Row 1: example spectra ────────────────────────────────────────
        spec_grid = gridspec.GridSpecFromSubplotSpec(
            2, n_cols, subplot_spec=outer[0], hspace=0.3, wspace=0.15
        )

        for row_idx, (results, row_label, cval) in enumerate([
            (valid_real, "REAL", "#60A5FA"),
            (valid_fake, "DEEPFAKE", "#F87171"),
        ]):
            for col_idx in range(n_cols):
                ax = fig.add_subplot(spec_grid[row_idx, col_idx])
                ax.set_facecolor("#1E293B")
                if col_idx < len(results):
                    ax.imshow(results[col_idx].log_magnitude, cmap=_SPECTRUM_CMAP)
                    short = results[col_idx].image_path.stem[:12]
                    ax.set_title(f"{row_label}: {short}", color=cval,
                                 fontsize=8, pad=4)
                else:
                    ax.text(0.5, 0.5, "—", ha="center", va="center",
                            color="#64748B", fontsize=14)
                ax.axis("off")

        # ── Row 2: average radial power spectra ───────────────────────────
        ax_rps = fig.add_subplot(outer[1])
        ax_rps.set_facecolor("#1E293B")

        has_any = False
        if real_mean_rps is not None and rps_radii is not None:
            ax_rps.plot(rps_radii, real_mean_rps, color="#60A5FA",
                        linewidth=2.0, label=f"Real (n={len(valid_real)})")
            has_any = True
        if fake_mean_rps is not None and rps_radii is not None:
            ax_rps.plot(rps_radii, fake_mean_rps, color="#F87171",
                        linewidth=2.0, label=f"Deepfake (n={len(valid_fake)})")
            has_any = True

        if not has_any:
            ax_rps.text(0.5, 0.5, "No radial spectrum data available",
                        ha="center", va="center", color="#64748B",
                        fontsize=12, transform=ax_rps.transAxes)

        ax_rps.set_xlabel("Spatial Frequency (radius, pixels)", color="white", fontsize=10)
        ax_rps.set_ylabel("log(1 + Mean Power)", color="white", fontsize=10)
        ax_rps.set_title(
            "Average Radial Power Spectrum -- Real vs Deepfake\n"
            "[!] Exploratory only: differences here do NOT constitute classification",
            color="white", fontsize=10, fontweight="bold",
        )
        ax_rps.tick_params(colors="white")
        ax_rps.spines[:].set_edgecolor("#475569")
        ax_rps.legend(facecolor="#334155", edgecolor="#475569",
                      labelcolor="white", fontsize=9)
        ax_rps.grid(True, linestyle="--", alpha=0.3, color="#94A3B8")

        fig.suptitle(
            "Phase 2 — Frequency Domain Analysis (FFT)\n"
            "Log-Magnitude Spectra & Radial Power Spectra",
            color="white", fontsize=13, fontweight="bold", y=1.01,
        )

        plt.savefig(output_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return True

    except Exception as exc:
        plt.close("all")
        print(f"  [!] save_class_comparison_figure failed: {exc}")
        return False
