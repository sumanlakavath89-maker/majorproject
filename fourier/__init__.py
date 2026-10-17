"""
=============================================================================
Phase 2: Fourier Transform Analysis Package
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This package provides Fourier / frequency-domain analysis for deepfake
detection research.  It is intentionally non-classifying: it computes and
visualises frequency-domain features but does NOT make real-vs-fake decisions.

Sub-modules
-----------
fft_analysis       – Core 2D-FFT computation (magnitude, phase, log spectra).
radial_spectrum    – Azimuthally-averaged radial power spectrum.
fft_visualization  – Saving spectrum images and comparison figures.
fft_pipeline       – High-level runner that ties all sub-modules together.
"""

from fourier.fft_analysis import (
    load_image_as_grayscale,
    compute_2d_fft,
    compute_log_magnitude_spectrum,
    compute_phase_spectrum,
    FFTResult,
)
from fourier.radial_spectrum import (
    compute_radial_power_spectrum,
    RadialSpectrumResult,
)
from fourier.fft_visualization import (
    save_spectrum_image,
    save_comparison_figure,
    save_radial_spectrum_plot,
    save_class_comparison_figure,
)
from fourier.fft_pipeline import run_fft_pipeline

__all__ = [
    # fft_analysis
    "load_image_as_grayscale",
    "compute_2d_fft",
    "compute_log_magnitude_spectrum",
    "compute_phase_spectrum",
    "FFTResult",
    # radial_spectrum
    "compute_radial_power_spectrum",
    "RadialSpectrumResult",
    # fft_visualization
    "save_spectrum_image",
    "save_comparison_figure",
    "save_radial_spectrum_plot",
    "save_class_comparison_figure",
    # fft_pipeline
    "run_fft_pipeline",
]
