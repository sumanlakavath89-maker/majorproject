"""
=============================================================================
Phase 1: Dataset Splitting & Deduplication Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module is responsible for:
1. Detecting duplicate/identical images via cryptographic & pixel-content hashing.
2. Preventing data leakage across training, validation, and testing sets.
3. Splitting deduplicated images reproducibly (70% Train, 15% Val, 15% Test).
4. Ensuring stratified class balance across all splits.
5. Coordinating image preprocessing and output directory generation.
"""

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

from preprocessing.preprocess_images import (
    validate_and_load_image,
    preprocess_single_image,
    scan_directory_for_images,
    TARGET_IMAGE_SIZE,
)


def compute_file_sha256(file_path: Path) -> str:
    """
    Compute SHA-256 hash of raw file bytes.

    Args:
        file_path (Path): Path to file.

    Returns:
        str: Hexadecimal SHA-256 digest.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_pixel_content_hash(file_path: Path) -> Tuple[Optional[str], Optional[str]]:
    """
    Compute SHA-256 hash based on normalized RGB pixel data.
    This detects duplicate images even if metadata or file containers differ.

    Args:
        file_path (Path): Path to image.

    Returns:
        Tuple[Optional[str], Optional[str]]: (Hash string, Error message if unreadable)
    """
    img, err = validate_and_load_image(file_path)
    if img is None:
        return None, err

    # Compute hash of raw RGB byte buffer
    pixel_bytes = img.tobytes()
    hasher = hashlib.sha256()
    hasher.update(f"{img.size}_{img.mode}".encode("utf-8"))
    hasher.update(pixel_bytes)
    return hasher.hexdigest(), None


def compute_image_dhash(file_path: Path, hash_size: int = 8) -> Tuple[Optional[str], Optional[str]]:
    """
    Compute difference hash (dHash) for an image.
    Robust against JPEG re-compression, metadata stripping, and minor format shifts.

    Args:
        file_path (Path): Path to image.
        hash_size (int): Grid size for difference calculation (default 8 -> 64-bit hash).

    Returns:
        Tuple[Optional[str], Optional[str]]: (dHash hex string, Error message if unreadable)
    """
    img, err = validate_and_load_image(file_path)
    if img is None:
        return None, err

    # Resize to (hash_size + 1, hash_size) in grayscale
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.array(resized, dtype=np.int32)

    # Compute adjacent pixel differences
    diff = pixels[:, 1:] > pixels[:, :-1]

    # Convert binary differences to 64-bit integer hex string
    bit_str = "".join("1" if b else "0" for b in diff.flatten())
    dhash_hex = f"{int(bit_str, 2):016x}"
    return dhash_hex, None


def detect_duplicates_in_dataset(
    image_paths: List[Path],
    use_pixel_hash: bool = True
) -> Tuple[List[Path], List[Dict[str, any]]]:
    """
    Detect and isolate duplicate images using file hashing and perceptual dHash.
    Prevents data leakage by ensuring only one unique copy proceeds to splits.

    Args:
        image_paths (List[Path]): List of image paths to check.
        use_pixel_hash (bool): If True, also computes perceptual difference hash.

    Returns:
        Tuple[List[Path], List[Dict[str, any]]]:
            - unique_paths: List of unique non-duplicate image paths.
            - duplicates_log: List of records describing identified duplicates.
    """
    seen_file_hashes: Dict[str, Path] = {}
    seen_dhashes: Dict[str, Path] = {}
    unique_paths: List[Path] = []
    duplicates_log: List[Dict[str, any]] = []

    for img_path in image_paths:
        # 1. Exact file byte hash (SHA-256)
        file_hash = compute_file_sha256(img_path)

        # 2. Perceptual dHash
        dhash = None
        if use_pixel_hash:
            dhash, err = compute_image_dhash(img_path)
            if err is not None:
                # Corrupted files are skipped / logged in validation
                continue

        # Check for duplication in either byte-level or perceptual hash
        is_duplicate = False
        original_match = None
        duplicate_reason = None

        if file_hash in seen_file_hashes:
            is_duplicate = True
            original_match = seen_file_hashes[file_hash]
            duplicate_reason = f"Identical file SHA-256 ({file_hash[:12]}...)"
        elif dhash and dhash in seen_dhashes:
            is_duplicate = True
            original_match = seen_dhashes[dhash]
            duplicate_reason = f"Identical perceptual dHash ({dhash})"

        if is_duplicate:
            duplicates_log.append({
                "duplicate_path": str(img_path),
                "original_path": str(original_match),
                "filename": img_path.name,
                "reason": duplicate_reason,
                "file_hash": file_hash,
                "dhash": dhash or "N/A",
            })
        else:
            seen_file_hashes[file_hash] = img_path
            if dhash:
                seen_dhashes[dhash] = img_path
            unique_paths.append(img_path)

    return unique_paths, duplicates_log


def compute_stratified_split_indices(
    total_count: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Dict[str, List[int]]:
    """
    Partition indices into train, val, and test subsets reproducibly.
    Guarantees that train + val + test partition all available samples.

    Args:
        total_count (int): Number of items in the class.
        train_ratio (float): Ratio of training samples (default: 0.70).
        val_ratio (float): Ratio of validation samples (default: 0.15).
        test_ratio (float): Ratio of test samples (default: 0.15).
        random_seed (int): Seed for reproducibility.

    Returns:
        Dict[str, List[int]]: Dictionary containing list of indices for 'train', 'val', 'test'.
    """
    if total_count == 0:
        return {"train": [], "val": [], "test": []}

    rng = np.random.RandomState(random_seed)
    indices = np.arange(total_count)
    rng.shuffle(indices)

    # Edge cases for very small datasets
    if total_count == 1:
        return {"train": indices.tolist(), "val": [], "test": []}
    elif total_count == 2:
        return {"train": [indices[0]], "val": [indices[1]], "test": []}

    n_train = int(np.round(train_ratio * total_count))
    n_val = int(np.round(val_ratio * total_count))
    
    # Ensure train gets at least 1 and val gets at least 1 if count >= 3
    n_train = max(1, min(n_train, total_count - 2))
    n_val = max(1, min(n_val, total_count - n_train - 1))
    n_test = total_count - n_train - n_val

    # If rounding left n_test as 0 on small counts, adjust
    if n_test == 0 and total_count >= 3:
        if n_train > 1:
            n_train -= 1
            n_test += 1
        elif n_val > 1:
            n_val -= 1
            n_test += 1

    train_idx = indices[:n_train].tolist()
    val_idx = indices[n_train:n_train + n_val].tolist()
    test_idx = indices[n_train + n_val:].tolist()

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }


def split_and_preprocess_dataset(
    raw_dir: Path,
    processed_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE
) -> Dict[str, any]:
    """
    Execute full Phase 1 dataset preparation pipeline:
    1. Scan raw images from real/ and deepfake/
    2. Detect and filter corrupted files
    3. Detect and filter duplicate files (avoiding data leakage)
    4. Stratify into 70% Train, 15% Val, 15% Test
    5. Preprocess each image (RGB conversion, 224x224 Lanczos resize)
    6. Save into dataset/processed/{split}/{class}/
    7. Generate detailed manifest dataframe

    Args:
        raw_dir (Path): Path to dataset/raw/
        processed_dir (Path): Path to dataset/processed/
        train_ratio (float): Ratio for training set (0.70).
        val_ratio (float): Ratio for validation set (0.15).
        test_ratio (float): Ratio for testing set (0.15).
        random_seed (int): Seed for reproducible splits.
        target_size (Tuple[int, int]): Dimensions for processed images (224, 224).

    Returns:
        Dict[str, any]: Comprehensive pipeline execution summary.
    """
    classes = ["real", "deepfake"]
    
    # Tracking statistics
    manifest_rows = []
    all_duplicates = []
    all_corrupted = []
    split_counts = {
        "train": {"real": 0, "deepfake": 0, "total": 0},
        "val": {"real": 0, "deepfake": 0, "total": 0},
        "test": {"real": 0, "deepfake": 0, "total": 0},
    }

    print("\n" + "=" * 60)
    print("PHASE 1: DATASET PREPROCESSING & STRATIFIED SPLIT")
    print(f"Random Seed: {random_seed} | Target Resolution: {target_size[0]}x{target_size[1]}")
    print(f"Ratios: Train={train_ratio*100:.0f}%, Val={val_ratio*100:.0f}%, Test={test_ratio*100:.0f}%")
    print("=" * 60)

    for class_name in classes:
        class_raw_dir = raw_dir / class_name
        candidate_files = scan_directory_for_images(class_raw_dir)

        print(f"\n[Scanning Class: '{class_name}'] Found {len(candidate_files)} image files in {class_raw_dir.name}/")

        # Step 1: Detect corrupted images
        valid_files = []
        for file_path in tqdm(candidate_files, desc=f"Validating {class_name}"):
            img, err = validate_and_load_image(file_path)
            if img is not None:
                valid_files.append(file_path)
            else:
                all_corrupted.append({
                    "class": class_name,
                    "filename": file_path.name,
                    "filepath": str(file_path),
                    "error": err
                })

        # Step 2: Detect duplicates to prevent data leakage
        unique_files, duplicates = detect_duplicates_in_dataset(valid_files, use_pixel_hash=True)
        for d in duplicates:
            d["class"] = class_name
            all_duplicates.append(d)

        print(f"  -> Valid: {len(valid_files)} | Corrupted: {len(candidate_files) - len(valid_files)} | Duplicates: {len(duplicates)} | Unique Clean: {len(unique_files)}")

        if len(unique_files) == 0:
            print(f"  [Warning] No valid unique images found for class '{class_name}'.")
            continue

        # Step 3: Compute reproducible stratified split
        splits_idx = compute_stratified_split_indices(
            total_count=len(unique_files),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed
        )

        # Step 4: Preprocess and save images into split directories
        for split_name, idx_list in splits_idx.items():
            split_files = [unique_files[i] for i in idx_list]
            split_counts[split_name][class_name] = len(split_files)
            split_counts[split_name]["total"] += len(split_files)

            desc = f"Processing {split_name}/{class_name}"
            for src_path in tqdm(split_files, desc=desc, leave=False):
                # Standardize output filename to avoid collision and keep clean naming:
                # e.g., real_00001.png or {stem}.png
                dest_filename = f"{src_path.stem}.png"
                dest_path = processed_dir / split_name / class_name / dest_filename

                success, err = preprocess_single_image(src_path, dest_path, target_size=target_size)
                if success:
                    manifest_rows.append({
                        "filename": dest_filename,
                        "class": class_name,
                        "split": split_name,
                        "raw_source_path": str(src_path),
                        "processed_path": str(dest_path),
                        "resolution": f"{target_size[0]}x{target_size[1]}",
                        "color_mode": "RGB"
                    })
                else:
                    all_corrupted.append({
                        "class": class_name,
                        "filename": src_path.name,
                        "filepath": str(src_path),
                        "error": err
                    })

    manifest_df = pd.DataFrame(manifest_rows)
    duplicates_df = pd.DataFrame(all_duplicates)
    corrupted_df = pd.DataFrame(all_corrupted)

    return {
        "manifest_df": manifest_df,
        "duplicates_df": duplicates_df,
        "corrupted_df": corrupted_df,
        "split_counts": split_counts,
        "total_processed": len(manifest_rows),
        "total_duplicates": len(all_duplicates),
        "total_corrupted": len(all_corrupted),
    }
