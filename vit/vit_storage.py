"""
=============================================================================
Phase 3: ViT Storage and Cross-Modal Feature Mapping
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module manages saving, loading, and cross-modal mapping of extracted
ViT features:
  1. Per-image .npz files: saves cls_token, patch_tokens, spatial_grid, etc.
  2. Aggregated .npz files: enables fast batch loading for Phase 4 fusion.
  3. Feature Identity Index (JSON): maintains 1-to-1 mapping between
     Phase 2 FFT features (logmag, RPS) and Phase 3 ViT embeddings (CLS, spatial).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from vit.vit_extractor import ViTEmbeddingResult


def save_single_embedding(
    result: ViTEmbeddingResult,
    features_dir: Path,
) -> Optional[Path]:
    """
    Save an individual image's ViT features to a compressed .npz archive.

    Pattern: features_dir/{class_label}/{stem}_vit.npz

    Parameters
    ----------
    result : ViTEmbeddingResult
        Extraction result to persist.
    features_dir : Path
        Directory where feature archives will be placed.

    Returns
    -------
    Optional[Path]
        Path to saved .npz file, or None if result contains an error.
    """
    if result.error or result.cls_token is None:
        return None

    class_dir = features_dir / result.class_label
    class_dir.mkdir(parents=True, exist_ok=True)

    stem = result.image_path.stem
    npz_path = class_dir / f"{stem}_vit.npz"

    np.savez_compressed(
        npz_path,
        cls_token=result.cls_token,
        patch_tokens=result.patch_tokens,
        spatial_grid=result.spatial_grid,
        mean_patch_token=result.mean_patch_token,
        stem=stem,
        class_label=result.class_label,
        image_path=str(result.image_path),
        device_used=result.device_used,
    )
    return npz_path


def load_single_embedding(
    npz_path: Union[Path, str],
) -> Dict[str, Union[np.ndarray, str]]:
    """
    Load a single image's ViT feature archive.

    Returns
    -------
    dict
        Dictionary containing 'cls_token', 'patch_tokens', 'spatial_grid',
        'mean_patch_token', 'stem', 'class_label', 'image_path'.
    """
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"Feature archive not found: {p}")

    with np.load(p, allow_pickle=False) as data:
        return {
            "cls_token": data["cls_token"],
            "patch_tokens": data["patch_tokens"],
            "spatial_grid": data["spatial_grid"],
            "mean_patch_token": data["mean_patch_token"],
            "stem": str(data["stem"]),
            "class_label": str(data["class_label"]),
            "image_path": str(data["image_path"]),
        }


def save_aggregated_embeddings(
    results: List[ViTEmbeddingResult],
    output_path: Path,
    class_label: Optional[str] = None,
) -> Path:
    """
    Save multiple ViT embedding results into a single consolidated .npz file.

    Parameters
    ----------
    results : List[ViTEmbeddingResult]
        List of extraction results.
    output_path : Path
        Destination .npz path.
    class_label : Optional[str]
        Filter by class_label if specified.

    Returns
    -------
    Path
        Path to the saved consolidated archive.
    """
    valid = [
        r for r in results
        if r.error is None and r.cls_token is not None and (class_label is None or r.class_label == class_label)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not valid:
        # Create empty placeholder archive
        np.savez_compressed(
            output_path,
            stems=np.array([], dtype=str),
            cls_tokens=np.empty((0, 768), dtype=np.float32),
            mean_patch_tokens=np.empty((0, 768), dtype=np.float32),
            spatial_grids=np.empty((0, 14, 14, 768), dtype=np.float32),
            labels=np.array([], dtype=np.int64),
            image_paths=np.array([], dtype=str),
        )
        return output_path

    stems = np.array([r.image_path.stem for r in valid], dtype=str)
    cls_tokens = np.stack([r.cls_token for r in valid], axis=0)                # (N, 768)
    mean_patches = np.stack([r.mean_patch_token for r in valid], axis=0)        # (N, 768)
    spatial_grids = np.stack([r.spatial_grid for r in valid], axis=0)          # (N, 14, 14, 768)
    labels = np.array([1 if r.class_label == "deepfake" else 0 for r in valid], dtype=np.int64)
    image_paths = np.array([str(r.image_path) for r in valid], dtype=str)

    np.savez_compressed(
        output_path,
        stems=stems,
        cls_tokens=cls_tokens,
        mean_patch_tokens=mean_patches,
        spatial_grids=spatial_grids,
        labels=labels,
        image_paths=image_paths,
    )
    return output_path


def build_cross_modal_mapping(
    processed_dir: Path,
    fourier_dir: Path,
    vit_dir: Path,
    output_index_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict:
    """
    Build a cross-modal identity index mapping processed images to their
    Phase 2 FFT features and Phase 3 ViT embeddings.

    Parameters
    ----------
    processed_dir : Path
        Root directory of preprocessed images (dataset/processed/).
    fourier_dir : Path
        Outputs directory for Fourier features (outputs/fourier/).
    vit_dir : Path
        Outputs directory for ViT features (outputs/vit/).
    output_index_path : Optional[Path]
        If specified, save the resulting index as a JSON file.
    project_root : Optional[Path]
        If specified, format paths relative to project root for portability.

    Returns
    -------
    dict
        Structured cross-modal index containing per-image feature paths and fusion readiness.
    """
    index: Dict[str, Dict] = {}
    summary = {
        "total_images": 0,
        "with_fft_logmag": 0,
        "with_fft_rps": 0,
        "with_vit_embedding": 0,
        "fusion_ready": 0,
    }

    def _rel(path: Path) -> str:
        if project_root is not None:
            try:
                return str(path.relative_to(project_root)).replace("\\", "/")
            except ValueError:
                pass
        return str(path).replace("\\", "/")

    fft_features_dir = fourier_dir / "features"
    vit_features_dir = vit_dir / "features"

    for split in ("train", "val", "test"):
        for cls_label in ("real", "deepfake"):
            class_folder = processed_dir / split / cls_label
            if not class_folder.exists():
                continue

            for img_path in sorted(class_folder.glob("*.png")):
                stem = img_path.stem
                summary["total_images"] += 1

                # FFT feature paths
                fft_logmag = fft_features_dir / cls_label / f"{stem}_logmag.npy"
                fft_rps = fft_features_dir / cls_label / f"{stem}_rps.npy"
                has_fft_logmag = fft_logmag.exists()
                has_fft_rps = fft_rps.exists()
                has_fft = has_fft_logmag and has_fft_rps

                if has_fft_logmag:
                    summary["with_fft_logmag"] += 1
                if has_fft_rps:
                    summary["with_fft_rps"] += 1

                # ViT feature path
                vit_npz = vit_features_dir / cls_label / f"{stem}_vit.npz"
                has_vit = vit_npz.exists()

                if has_vit:
                    summary["with_vit_embedding"] += 1

                is_fusion_ready = has_fft and has_vit
                if is_fusion_ready:
                    summary["fusion_ready"] += 1

                index[stem] = {
                    "stem": stem,
                    "split": split,
                    "class_label": cls_label,
                    "image_path": _rel(img_path),
                    "fft_features": {
                        "logmag_path": _rel(fft_logmag) if has_fft_logmag else None,
                        "rps_path": _rel(fft_rps) if has_fft_rps else None,
                        "exists": has_fft,
                    },
                    "vit_features": {
                        "npz_path": _rel(vit_npz) if has_vit else None,
                        "exists": has_vit,
                    },
                    "fusion_ready": is_fusion_ready,
                }

    mapping_payload = {
        "description": "Cross-Modal Identity Index linking FFT frequency features to ViT spatial embeddings",
        "project_phase": "Phase 3 (ViT Feature Extraction)",
        "summary": summary,
        "images": index,
    }

    if output_index_path is not None:
        output_index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_index_path, "w", encoding="utf-8") as f:
            json.dump(mapping_payload, f, indent=4)

    return mapping_payload
