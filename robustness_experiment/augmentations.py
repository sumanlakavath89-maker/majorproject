"""
=============================================================================
Robustness Experiment: Image Augmentation Module
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module provides pure, reproducible functions for applying real-world visual
degradations and corruptions to face crop images:
  1. Low-Resolution (downsampling followed by bicubic upsampling)
  2. JPEG Compression (lossy frequency quantization)
  3. Gaussian Noise (additive sensor noise simulation)
  4. Gaussian Blur (optical defocus and motion blur simulation)

All functions operate on and return standard PIL.Image.Image objects (RGB, 224x224).
Original images and datasets remain completely untouched.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageFilter


# Target standardized image dimensions
TARGET_SIZE: Tuple[int, int] = (224, 224)


def apply_low_resolution(
    image: Image.Image,
    scale_factor: int = 2,
    interpolation_down: int = Image.Resampling.BILINEAR,
    interpolation_up: int = Image.Resampling.BICUBIC,
) -> Image.Image:
    """
    Simulate low-resolution sensor capture or distant face camera capture.
    
    Downsamples the 224x224 image by scale_factor (e.g. factor 2 -> 112x112,
    factor 4 -> 56x56) and resamples back to 224x224, destroying fine high-frequency details.

    Parameters
    ----------
    image : Image.Image
        Input RGB face image.
    scale_factor : int
        Downsampling factor (e.g. 2, 4).
    interpolation_down : int
        Resampling filter for downscaling.
    interpolation_up : int
        Resampling filter for upscaling.

    Returns
    -------
    Image.Image
        Augmented 224x224 RGB image.
    """
    img = image.convert("RGB")
    orig_w, orig_h = img.size
    low_w = max(16, orig_w // scale_factor)
    low_h = max(16, orig_h // scale_factor)

    downscaled = img.resize((low_w, low_h), resample=interpolation_down)
    upscaled = downscaled.resize((orig_w, orig_h), resample=interpolation_up)
    return upscaled


def apply_jpeg_compression(
    image: Image.Image,
    quality: int = 50,
) -> Image.Image:
    """
    Simulate lossy social media compression and 8x8 DCT block quantization.

    Parameters
    ----------
    image : Image.Image
        Input RGB face image.
    quality : int
        JPEG quality factor (1-100, where lower values represent stronger compression).

    Returns
    -------
    Image.Image
        Augmented 224x224 RGB image with JPEG compression artifacts.
    """
    img = image.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB")
    return compressed


def apply_gaussian_noise(
    image: Image.Image,
    sigma: float = 15.0,
    seed: Optional[int] = 42,
) -> Image.Image:
    """
    Simulate low-light electronic sensor noise by adding zero-mean Gaussian noise.

    Parameters
    ----------
    image : Image.Image
        Input RGB face image.
    sigma : float
        Standard deviation of Gaussian noise in pixel intensity range [0, 255].
    seed : Optional[int]
        Random seed for reproducibility.

    Returns
    -------
    Image.Image
        Augmented 224x224 RGB image with additive noise.
    """
    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=arr.shape)
    noisy_arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(noisy_arr, mode="RGB")


def apply_gaussian_blur(
    image: Image.Image,
    radius: float = 2.0,
) -> Image.Image:
    """
    Simulate camera defocus or motion blur via Gaussian smoothing.

    Parameters
    ----------
    image : Image.Image
        Input RGB face image.
    radius : float
        Blur radius in pixels (approximate standard deviation of Gaussian kernel).

    Returns
    -------
    Image.Image
        Augmented 224x224 RGB image with blurred high frequencies.
    """
    img = image.convert("RGB")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    return blurred


@dataclass(frozen=True)
class AugmentationCondition:
    """
    Specification of a robustness test condition.
    """
    name: str
    category: str              # 'low_resolution', 'jpeg_compression', 'gaussian_noise', 'blur', 'baseline'
    severity: str              # 'none', 'mild', 'severe'
    display_name: str
    description: str
    func: Optional[Callable[[Image.Image], Image.Image]]


def get_standard_conditions(seed: int = 42) -> Dict[str, AugmentationCondition]:
    """
    Returns the comprehensive suite of robustness conditions, covering:
      - Baseline (Original uncorrupted test images)
      - Low-Resolution: Mild (scale 2x = 112x112) and Severe (scale 4x = 56x56)
      - JPEG Compression: Mild (Q=60) and Severe (Q=30)
      - Gaussian Noise: Mild (sigma=15) and Severe (sigma=30)
      - Gaussian Blur: Mild (radius=1.5) and Severe (radius=3.0)

    Also provides standard alias conditions mapping directly to the 4 requested categories.
    """
    conditions = {
        "baseline": AugmentationCondition(
            name="baseline",
            category="baseline",
            severity="none",
            display_name="Original (Baseline)",
            description="Original uncorrupted FaceForensics++ c23 test images",
            func=lambda img: img.convert("RGB"),
        ),
        # 1. Low Resolution
        "low_res_mild": AugmentationCondition(
            name="low_res_mild",
            category="low_resolution",
            severity="mild",
            display_name="Low-Res Mild (112x112)",
            description="Downsampled 2x to 112x112 and upsampled back to 224x224",
            func=lambda img: apply_low_resolution(img, scale_factor=2),
        ),
        "low_res_severe": AugmentationCondition(
            name="low_res_severe",
            category="low_resolution",
            severity="severe",
            display_name="Low-Res Severe (56x56)",
            description="Downsampled 4x to 56x56 and upsampled back to 224x224",
            func=lambda img: apply_low_resolution(img, scale_factor=4),
        ),
        # 2. JPEG Compression
        "jpeg_mild": AugmentationCondition(
            name="jpeg_mild",
            category="jpeg_compression",
            severity="mild",
            display_name="JPEG Compression (Q=60)",
            description="Lossy JPEG re-compression with quality factor 60",
            func=lambda img: apply_jpeg_compression(img, quality=60),
        ),
        "jpeg_severe": AugmentationCondition(
            name="jpeg_severe",
            category="jpeg_compression",
            severity="severe",
            display_name="JPEG Compression (Q=30)",
            description="Lossy JPEG re-compression with quality factor 30",
            func=lambda img: apply_jpeg_compression(img, quality=30),
        ),
        # 3. Gaussian Noise
        "noise_mild": AugmentationCondition(
            name="noise_mild",
            category="gaussian_noise",
            severity="mild",
            display_name="Gaussian Noise (σ=15)",
            description="Additive zero-mean Gaussian noise with sigma=15",
            func=lambda img: apply_gaussian_noise(img, sigma=15.0, seed=seed),
        ),
        "noise_severe": AugmentationCondition(
            name="noise_severe",
            category="gaussian_noise",
            severity="severe",
            display_name="Gaussian Noise (σ=30)",
            description="Additive zero-mean Gaussian noise with sigma=30",
            func=lambda img: apply_gaussian_noise(img, sigma=30.0, seed=seed),
        ),
        # 4. Blur
        "blur_mild": AugmentationCondition(
            name="blur_mild",
            category="blur",
            severity="mild",
            display_name="Gaussian Blur (r=1.5)",
            description="Gaussian blur with radius=1.5 pixels",
            func=lambda img: apply_gaussian_blur(img, radius=1.5),
        ),
        "blur_severe": AugmentationCondition(
            name="blur_severe",
            category="blur",
            severity="severe",
            display_name="Gaussian Blur (r=3.0)",
            description="Gaussian blur with radius=3.0 pixels",
            func=lambda img: apply_gaussian_blur(img, radius=3.0),
        ),
    }
    return conditions

