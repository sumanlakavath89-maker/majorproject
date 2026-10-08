"""
=============================================================================
Phase 1: Dataset Preprocessing Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module is responsible for:
1. Scanning raw image directories without altering original data.
2. Detecting, logging, and skipping corrupted or unreadable files gracefully.
3. Converting images to standard RGB color format.
4. Resizing images to 224x224 using high-quality resampling (Lanczos / Bicubic).
5. Saving processed images into their respective train/val/test split directories.
6. Preserving high image quality for upcoming Phase 2 (FFT) and Phase 3 (ViT).
"""

from pathlib import Path
from typing import Tuple, Optional, List, Dict
from PIL import Image, UnidentifiedImageError
import numpy as np


# Standard image formats supported by the pipeline
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Standard image resolution for Vision Transformer input
TARGET_IMAGE_SIZE = (224, 224)


def is_supported_image(file_path: Path) -> bool:
    """
    Check if a file has a supported image extension (case-insensitive).

    Args:
        file_path (Path): Path to the candidate file.

    Returns:
        bool: True if supported, False otherwise.
    """
    return file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def validate_and_load_image(file_path: Path) -> Tuple[Optional[Image.Image], Optional[str]]:
    """
    Attempt to open, verify, and load an image file safely.
    Handles unreadable/corrupted files gracefully without crashing.

    Args:
        file_path (Path): Path to the image file.

    Returns:
        Tuple[Optional[Image.Image], Optional[str]]:
            - (Image.Image in RGB, None) if valid and readable.
            - (None, error_message) if invalid or corrupted.
    """
    if not file_path.exists():
        return None, f"File does not exist: {file_path.name}"

    if file_path.stat().st_size == 0:
        return None, f"Zero-byte empty file: {file_path.name}"

    try:
        # First check integrity using verify
        with Image.open(file_path) as img:
            img.verify()

        # Reopen to fully load pixel data and convert to standard 3-channel RGB
        # (verify() closes or invalidates the original file pointer in Pillow)
        with Image.open(file_path) as img:
            # Fully load pixel buffers into memory
            img.load()
            
            # Convert any color mode (RGBA, Grayscale 'L', CMYK, Palette 'P') to RGB
            rgb_img = img.convert("RGB")
            
            # Return a copy detached from any file handles
            return rgb_img.copy(), None

    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as err:
        return None, f"Corrupted or unsupported image ({file_path.name}): {str(err)}"
    except Exception as err:
        return None, f"Unexpected error reading ({file_path.name}): {str(err)}"


def resize_image_high_quality(img: Image.Image, target_size: Tuple[int, int] = TARGET_IMAGE_SIZE) -> Image.Image:
    """
    Resize image to the target dimensions using Lanczos filter.
    Lanczos resampling preserves high-frequency structural details
    essential for Fourier Transform (Phase 2) and Vision Transformers (Phase 3).

    Args:
        img (Image.Image): Input PIL Image in RGB format.
        target_size (Tuple[int, int]): Desired width and height (default: (224, 224)).

    Returns:
        Image.Image: Resized image of size target_size.
    """
    # Use LANCZOS (highest quality anti-aliasing resampling in Pillow)
    return img.resize(target_size, resample=Image.Resampling.LANCZOS)


def preprocess_single_image(
    src_path: Path,
    dest_path: Path,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE
) -> Tuple[bool, Optional[str]]:
    """
    Process a single image from source path and save to destination path.
    Pipeline:
      1. Safe validation & loading
      2. Conversion to RGB
      3. High-quality resize to target_size (224x224)
      4. Save as lossless PNG (preserves frequency domain characteristics)

    The original raw file remains completely untouched.

    Args:
        src_path (Path): Path to original raw image.
        dest_path (Path): Path where processed image will be written.
        target_size (Tuple[int, int]): Output dimensions.

    Returns:
        Tuple[bool, Optional[str]]: (Success boolean, Error message or None).
    """
    rgb_img, err = validate_and_load_image(src_path)
    if rgb_img is None:
        return False, err

    try:
        resized_img = resize_image_high_quality(rgb_img, target_size=target_size)
        
        # Ensure destination folder exists
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as PNG to avoid JPEG compression artifacts in frequency domain
        # Or save preserving format if destination already specifies extension
        resized_img.save(dest_path, format="PNG", optimize=True)
        return True, None
    except Exception as err:
        return False, f"Failed to save processed image {dest_path.name}: {str(err)}"


def scan_directory_for_images(directory_path: Path) -> List[Path]:
    """
    Scan a directory for all supported image files.

    Args:
        directory_path (Path): Directory to scan.

    Returns:
        List[Path]: Sorted list of image paths.
    """
    if not directory_path.exists() or not directory_path.is_dir():
        return []

    images = [
        p for p in directory_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.name)


def inspect_raw_dataset(raw_dir: Path) -> Dict[str, any]:
    """
    Inspect raw dataset directories, testing image readability.
    Does NOT modify or move any files.

    Args:
        raw_dir (Path): Path to dataset/raw/

    Returns:
        Dict[str, any]: Summary containing valid files and corrupted files per class.
    """
    real_dir = raw_dir / "real"
    deepfake_dir = raw_dir / "deepfake"

    results = {
        "real": {"valid": [], "corrupted": []},
        "deepfake": {"valid": [], "corrupted": []},
    }

    for label, dir_path in [("real", real_dir), ("deepfake", deepfake_dir)]:
        all_candidates = scan_directory_for_images(dir_path)
        for img_path in all_candidates:
            img, err = validate_and_load_image(img_path)
            if img is not None:
                results[label]["valid"].append(img_path)
            else:
                results[label]["corrupted"].append((img_path, err))

    return results
