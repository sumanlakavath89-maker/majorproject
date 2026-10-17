"""
=============================================================================
Phase 2: Radial Power Spectrum Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities
----------------
Compute the azimuthally-averaged radial power spectrum (RPS) from a 2D-FFT.

Background
----------
GAN-generated images often exhibit a characteristic "spectral peak" pattern
at specific spatial frequencies due to the checkerboard artifacts produced
by transposed-convolution upsampling layers.  Diffusion models leave
different but equally detectable high-frequency residuals.

By averaging the 2D power spectrum |F(u,v)|² over concentric rings (bins of
equal radius from the DC centre), we collapse the 2D spectrum to a 1D curve
P(r).  This 1D signal can then be:
  - Visualised and compared between real and deepfake classes.
  - Used as a feature vector for downstream classifiers (Phase 4).

IMPORTANT: Frequency artifacts differ across deepfake methods, resolutions,
and compression levels.  A single radial profile is not sufficient to
classify an image reliably.  This module provides exploratory analysis only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class RadialSpectrumResult:
    """
    Container for the radial power spectrum of a single image.

    Attributes
    ----------
    radii : np.ndarray, shape (N,)
        Bin centre radii in pixels (spatial frequency from DC).
    power : np.ndarray, shape (N,)
        Mean power |F|² in each radial bin.
    log_power : np.ndarray, shape (N,)
        log(1 + power) for visualisation.
    num_bins : int
        Number of radial bins (equal to min(H, W) // 2).
    image_shape : tuple
        (H, W) of the input FFT array.
    error : Optional[str]
        Non-None if computation failed.
    """

    radii: np.ndarray = field(repr=False)
    power: np.ndarray = field(repr=False)
    log_power: np.ndarray = field(repr=False)
    num_bins: int = 0
    image_shape: tuple = (0, 0)
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def _build_radius_grid(shape: tuple) -> np.ndarray:
    """
    Build a 2D array where each element contains the Euclidean distance
    from the array centre (the DC component after fftshift).

    Parameters
    ----------
    shape : tuple
        (H, W) of the FFT array.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float64
        Pixel distances from centre.
    """
    H, W = shape
    cy, cx = H // 2, W // 2        # centre coordinates after fftshift

    # Build coordinate grids relative to centre
    y_idx = np.arange(H) - cy
    x_idx = np.arange(W) - cx
    xx, yy = np.meshgrid(x_idx, y_idx)

    return np.sqrt(xx ** 2 + yy ** 2)


def compute_radial_power_spectrum(
    fft_shifted: np.ndarray,
    num_bins: Optional[int] = None,
) -> RadialSpectrumResult:
    """
    Compute the azimuthally-averaged radial power spectrum.

    The power spectrum P(u, v) = |F(u, v)|² is computed first, then
    averaged over concentric rings of integer radius to yield a 1D
    profile P(r).

    Parameters
    ----------
    fft_shifted : np.ndarray, shape (H, W), dtype complex128
        Zero-centred 2D-FFT output (fftshift already applied).
    num_bins : int, optional
        Number of radial bins.  Defaults to min(H, W) // 2, which gives
        one bin per pixel-radius up to the Nyquist limit.

    Returns
    -------
    RadialSpectrumResult
    """
    if fft_shifted.ndim != 2:
        return RadialSpectrumResult(
            radii=np.array([]),
            power=np.array([]),
            log_power=np.array([]),
            error=f"Expected 2D array, got shape {fft_shifted.shape}",
        )

    H, W = fft_shifted.shape
    max_radius = min(H, W) // 2
    n_bins = num_bins if num_bins is not None else max_radius

    if n_bins < 1:
        return RadialSpectrumResult(
            radii=np.array([]),
            power=np.array([]),
            log_power=np.array([]),
            error="Image too small to compute radial spectrum.",
        )

    # Power spectrum: |F|²
    power_2d = np.abs(fft_shifted) ** 2

    # Distance grid
    radius_grid = _build_radius_grid((H, W))

    # Bin edges: 0 → max_radius in n_bins steps
    bin_edges = np.linspace(0, max_radius, n_bins + 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Accumulate mean power in each ring
    mean_power = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        mask = (radius_grid >= bin_edges[i]) & (radius_grid < bin_edges[i + 1])
        if mask.any():
            mean_power[i] = power_2d[mask].mean()
        # else: leave as 0 (outer bins may be empty for non-square images)

    log_power = np.log1p(mean_power)

    return RadialSpectrumResult(
        radii=bin_centres,
        power=mean_power,
        log_power=log_power,
        num_bins=n_bins,
        image_shape=(H, W),
        error=None,
    )


def compute_mean_radial_spectrum(
    rps_list: list[RadialSpectrumResult],
) -> Optional[np.ndarray]:
    """
    Average multiple radial power spectra of the same length into one curve.

    Useful for comparing average frequency profiles of a whole class.

    Parameters
    ----------
    rps_list : list of RadialSpectrumResult
        Results from multiple images (must all have the same num_bins).

    Returns
    -------
    np.ndarray or None
        Mean log-power curve, or None if the list is empty or inconsistent.
    """
    valid = [r for r in rps_list if r.error is None and len(r.log_power) > 0]
    if not valid:
        return None

    target_len = valid[0].num_bins
    if not all(r.num_bins == target_len for r in valid):
        return None       # mismatched bin counts — cannot average

    stacked = np.vstack([r.log_power for r in valid])   # (N_images, N_bins)
    return stacked.mean(axis=0)
