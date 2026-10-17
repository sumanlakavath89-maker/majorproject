"""
=============================================================================
Phase 2: Core 2D-FFT Analysis Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities
----------------
1. Load a processed 224×224 RGB image and convert it to grayscale.
2. Apply the 2D Discrete Fourier Transform (2D-DFT via numpy.fft.fft2).
3. Shift the zero-frequency component to the centre of the spectrum.
4. Compute the log-magnitude spectrum (used for visualisation).
5. Compute the raw phase spectrum.
6. Return all results in a clean, typed dataclass (FFTResult).

Design notes
------------
* We use grayscale (luminance) because deepfake frequency artifacts are
  primarily spatial/structural, not chromatic.  Phase 2 operates in 2-D.
* Log-transform (log(1 + |F|)) compresses the huge dynamic range of FFT
  magnitudes so they can be plotted and compared visually.
* Nothing in this module classifies or predicts labels.  It is purely
  a feature-extraction step for research and visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

#: Standard image size expected from Phase 1 preprocessing.
EXPECTED_IMAGE_SIZE: Tuple[int, int] = (224, 224)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class FFTResult:
    """
    Container for all frequency-domain results derived from a single image.

    Attributes
    ----------
    image_path : Path
        Absolute path to the source image file.
    class_label : str
        'real' or 'deepfake' (inferred from directory name by default).
    grayscale_array : np.ndarray, shape (H, W), dtype float64
        Normalised [0, 1] grayscale pixel array.
    fft_shifted : np.ndarray, shape (H, W), dtype complex128
        Zero-centred 2D-FFT output (after fftshift).
    log_magnitude : np.ndarray, shape (H, W), dtype float64
        log(1 + |fft_shifted|) — ready for visualisation.
    phase : np.ndarray, shape (H, W), dtype float64
        Phase angle in radians, range [-π, π].
    image_size : Tuple[int, int]
        (width, height) of the input image.
    error : Optional[str]
        Non-None if loading or processing failed.
    """

    image_path: Path
    class_label: str
    grayscale_array: np.ndarray = field(repr=False)
    fft_shifted: np.ndarray = field(repr=False)
    log_magnitude: np.ndarray = field(repr=False)
    phase: np.ndarray = field(repr=False)
    image_size: Tuple[int, int] = (0, 0)
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def load_image_as_grayscale(
    image_path: Path,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Open an image file, convert it to grayscale, and normalise pixel values
    to the [0.0, 1.0] range.

    Parameters
    ----------
    image_path : Path
        Path to a supported image file (.png, .jpg, .jpeg, .webp).

    Returns
    -------
    (array, None)  on success — float64 ndarray of shape (H, W).
    (None, error_msg)  on failure.
    """
    if not image_path.exists():
        return None, f"File not found: {image_path}"
    if image_path.stat().st_size == 0:
        return None, f"Zero-byte file: {image_path.name}"

    try:
        with Image.open(image_path) as img:
            img.verify()          # integrity check

        with Image.open(image_path) as img:
            img.load()
            gray = img.convert("L")          # luminance grayscale
            arr = np.asarray(gray, dtype=np.float64) / 255.0
            return arr, None

    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as err:
        return None, f"Cannot read image ({image_path.name}): {err}"
    except Exception as err:
        return None, f"Unexpected error ({image_path.name}): {err}"


def compute_2d_fft(
    grayscale_array: np.ndarray,
) -> np.ndarray:
    """
    Compute the 2D Discrete Fourier Transform and shift the DC component
    to the centre of the output array.

    Parameters
    ----------
    grayscale_array : np.ndarray, shape (H, W), dtype float64
        Normalised grayscale pixel array.

    Returns
    -------
    np.ndarray, shape (H, W), dtype complex128
        Zero-centred FFT output (fftshift applied).
    """
    fft_raw = np.fft.fft2(grayscale_array)
    fft_shifted = np.fft.fftshift(fft_raw)
    return fft_shifted


def compute_log_magnitude_spectrum(
    fft_shifted: np.ndarray,
) -> np.ndarray:
    """
    Compute the log-magnitude spectrum from a shifted FFT array.

    Formula: log(1 + |F|)

    The logarithm compresses the very large range of FFT magnitudes (DC
    component is often 10⁵× larger than high-frequency components) so that
    both regions are visible in the same plot.

    Parameters
    ----------
    fft_shifted : np.ndarray, dtype complex128
        Zero-centred 2D-FFT output.

    Returns
    -------
    np.ndarray, dtype float64
        Log-magnitude spectrum values (non-negative).
    """
    return np.log1p(np.abs(fft_shifted))


def compute_phase_spectrum(
    fft_shifted: np.ndarray,
) -> np.ndarray:
    """
    Extract the phase angle from a shifted FFT array.

    Values are in radians, in the range [-π, π].

    Parameters
    ----------
    fft_shifted : np.ndarray, dtype complex128
        Zero-centred 2D-FFT output.

    Returns
    -------
    np.ndarray, dtype float64
        Phase spectrum in radians.
    """
    return np.angle(fft_shifted)


def infer_class_label(image_path: Path) -> str:
    """
    Infer 'real' or 'deepfake' from the image's parent directory name.
    Falls back to 'unknown' if neither token is found.

    Parameters
    ----------
    image_path : Path
        Path to the image file.

    Returns
    -------
    str
        One of 'real', 'deepfake', or 'unknown'.
    """
    parts = [p.lower() for p in image_path.parts]
    if "deepfake" in parts:
        return "deepfake"
    if "real" in parts:
        return "real"
    return "unknown"


def process_single_image(
    image_path: Path,
    class_label: Optional[str] = None,
) -> FFTResult:
    """
    Full single-image FFT processing pipeline:
    load → grayscale → FFT → log-magnitude → phase.

    Parameters
    ----------
    image_path : Path
        Path to the image file.
    class_label : str, optional
        If provided, overrides the label inferred from the directory name.

    Returns
    -------
    FFTResult
        All frequency-domain results, or an error-flagged result if loading
        fails.
    """
    label = class_label if class_label is not None else infer_class_label(image_path)

    # --- Load ---
    gray_arr, err = load_image_as_grayscale(image_path)
    if gray_arr is None:
        # Return an error-flagged result with empty arrays
        empty = np.zeros((1, 1), dtype=np.float64)
        return FFTResult(
            image_path=image_path,
            class_label=label,
            grayscale_array=empty,
            fft_shifted=empty.astype(complex),
            log_magnitude=empty,
            phase=empty,
            image_size=(0, 0),
            error=err,
        )

    h, w = gray_arr.shape
    # --- FFT ---
    fft_shifted = compute_2d_fft(gray_arr)
    log_mag = compute_log_magnitude_spectrum(fft_shifted)
    phase = compute_phase_spectrum(fft_shifted)

    return FFTResult(
        image_path=image_path,
        class_label=label,
        grayscale_array=gray_arr,
        fft_shifted=fft_shifted,
        log_magnitude=log_mag,
        phase=phase,
        image_size=(w, h),
        error=None,
    )
