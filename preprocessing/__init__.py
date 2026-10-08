"""
=============================================================================
Deepfake Detection Preprocessing Package
Phase 1: Dataset Validation, Deduplication, Splitting & Resizing
=============================================================================
"""

from preprocessing.preprocess_images import (
    SUPPORTED_EXTENSIONS,
    TARGET_IMAGE_SIZE,
    is_supported_image,
    validate_and_load_image,
    resize_image_high_quality,
    preprocess_single_image,
    scan_directory_for_images,
    inspect_raw_dataset,
)

from preprocessing.split_dataset import (
    compute_file_sha256,
    compute_pixel_content_hash,
    detect_duplicates_in_dataset,
    compute_stratified_split_indices,
    split_and_preprocess_dataset,
)

from preprocessing.dataset_statistics import (
    count_images_in_splits,
    compile_dataset_statistics,
    save_statistics_reports,
    generate_class_distribution_chart,
    generate_sample_visualizations,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "TARGET_IMAGE_SIZE",
    "is_supported_image",
    "validate_and_load_image",
    "resize_image_high_quality",
    "preprocess_single_image",
    "scan_directory_for_images",
    "inspect_raw_dataset",
    "compute_file_sha256",
    "compute_pixel_content_hash",
    "detect_duplicates_in_dataset",
    "compute_stratified_split_indices",
    "split_and_preprocess_dataset",
    "count_images_in_splits",
    "compile_dataset_statistics",
    "save_statistics_reports",
    "generate_class_distribution_chart",
    "generate_sample_visualizations",
]
