"""
=============================================================================
Phase 4: Multimodal Dataset & Feature Construction Module
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Load dataset manifest (dataset/manifest.csv or dataset/manifest.json).
2. Validate zero data leakage across splits (zero source video and zero pair overlap).
3. Load / compute 158-bin Fourier Radial Power Spectrum features (log-power).
4. Load 768-dimensional Vision Transformer [CLS] token embeddings.
5. Concatenate both representations into a multimodal feature vector of shape (926,).
6. Build and persist the full dataset matrix of shape (160, 926).
7. Partition into identity-safe Train (96), Validation (32), and Test (32) splits.
8. Fit StandardScaler strictly on the training partition only to prevent statistical leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fourier.fft_analysis import compute_2d_fft, load_image_as_grayscale
from fourier.radial_spectrum import compute_radial_power_spectrum


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FFT_BINS: int = 158
VIT_EMBEDDING_DIM: int = 768
TOTAL_FEATURE_DIM: int = 926  # 158 + 768 = 926
EXPECTED_TOTAL_SAMPLES: int = 160


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------

@dataclass
class FusionDataSplit:
    """Container for a single multimodal dataset split."""
    X: np.ndarray             # Shape: (N, 926), float32
    y: np.ndarray             # Shape: (N,), int64 (0=real, 1=deepfake)
    stems: List[str]          # Image stems
    pair_ids: List[str]       # Video pair IDs
    source_video_ids: List[str]  # Source video IDs
    split_name: str           # 'train', 'val', or 'test'

    def __len__(self) -> int:
        return len(self.y)

    @property
    def class_counts(self) -> Dict[str, int]:
        n_real = int((self.y == 0).sum())
        n_fake = int((self.y == 1).sum())
        return {"real": n_real, "deepfake": n_fake}


# ---------------------------------------------------------------------------
# Manifest Loading & Zero Leakage Verification
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path) -> pd.DataFrame:
    """
    Load dataset manifest from CSV or JSON.

    Parameters
    ----------
    manifest_path : Path
        Path to manifest.csv or manifest.json.

    Returns
    -------
    pd.DataFrame
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at: {manifest_path}")

    if manifest_path.suffix.lower() == ".json":
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = data.get("images", data)
        df = pd.DataFrame(records)
    else:
        df = pd.read_csv(manifest_path)

    required_cols = {"stem", "class_label", "split", "pair_id", "source_video_id", "image_path"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    return df


def verify_split_leakage(df: pd.DataFrame) -> Dict:
    """
    Verify strictly that no source video or related pair leaks across splits.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset manifest dataframe containing 'split', 'pair_id', and 'source_video_id'.

    Returns
    -------
    dict
        Verification summary detailing pair and video sets per split.

    Raises
    ------
    ValueError
        If any overlap of source video IDs or pair IDs is detected across splits.
    """
    splits = {"train", "val", "test"}
    present_splits = set(df["split"].unique())
    if not present_splits.issubset(splits):
        raise ValueError(f"Unexpected splits found in manifest: {present_splits - splits}")

    pairs_by_split: Dict[str, set] = {}
    videos_by_split: Dict[str, set] = {}

    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        pairs_by_split[s] = set(sub["pair_id"].dropna().astype(str).unique())
        
        # Source video IDs can be single id or pair if extracted from manipulation
        vids = set()
        for vid in sub["source_video_id"].dropna().astype(str):
            for part in vid.split("_"):
                vids.add(part)
        videos_by_split[s] = vids

    # Check pair disjointness
    tv_pair_leak = pairs_by_split["train"].intersection(pairs_by_split["val"])
    tt_pair_leak = pairs_by_split["train"].intersection(pairs_by_split["test"])
    vt_pair_leak = pairs_by_split["val"].intersection(pairs_by_split["test"])

    # Check source video disjointness
    tv_vid_leak = videos_by_split["train"].intersection(videos_by_split["val"])
    tt_vid_leak = videos_by_split["train"].intersection(videos_by_split["test"])
    vt_vid_leak = videos_by_split["val"].intersection(videos_by_split["test"])

    has_leak = any([tv_pair_leak, tt_pair_leak, vt_pair_leak,
                    tv_vid_leak, tt_vid_leak, vt_vid_leak])

    if has_leak:
        raise ValueError(
            f"DATA LEAKAGE DETECTED!\n"
            f"Train/Val pair leak: {tv_pair_leak}\n"
            f"Train/Test pair leak: {tt_pair_leak}\n"
            f"Val/Test pair leak: {vt_pair_leak}\n"
            f"Train/Val video leak: {tv_vid_leak}\n"
            f"Train/Test video leak: {tt_vid_leak}\n"
            f"Val/Test video leak: {vt_vid_leak}"
        )

    return {
        "is_leak_free": True,
        "pairs": {s: sorted(list(pairs_by_split[s])) for s in ("train", "val", "test")},
        "source_videos": {s: sorted(list(videos_by_split[s])) for s in ("train", "val", "test")},
        "counts": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
    }


# ---------------------------------------------------------------------------
# Multimodal Feature Extraction and Loading
# ---------------------------------------------------------------------------

def extract_or_load_fft_rps(
    image_path: Path,
    class_label: str,
    stem: str,
    fourier_features_dir: Path,
    num_bins: int = FFT_BINS,
) -> np.ndarray:
    """
    Load precomputed 158-bin RPS feature or compute and save it from the image.

    Returns
    -------
    np.ndarray, shape (num_bins,), dtype float32
    """
    fourier_features_dir = Path(fourier_features_dir)
    target_path = fourier_features_dir / class_label / f"{stem}_rps.npy"

    if target_path.exists():
        try:
            arr = np.load(target_path)
            if arr.shape == (num_bins,):
                return arr.astype(np.float32)
        except Exception:
            pass

    # Compute directly from image
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Cannot compute FFT, image not found: {image_path}")

    gray_arr, err = load_image_as_grayscale(image_path)
    if err or gray_arr is None:
        raise RuntimeError(f"Failed to load image for FFT ({image_path.name}): {err}")

    fft_shifted = compute_2d_fft(gray_arr)
    rps = compute_radial_power_spectrum(fft_shifted, num_bins=num_bins)

    if rps.error or rps.log_power is None or len(rps.log_power) != num_bins:
        raise RuntimeError(f"RPS calculation error for {stem}: {rps.error}")

    rps_feature = rps.log_power.astype(np.float32)

    # Cache to disk for persistence
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(target_path, rps_feature)

    return rps_feature


def load_vit_embedding(
    stem: str,
    class_label: str,
    vit_features_dir: Path,
) -> np.ndarray:
    """
    Load pre-extracted ViT [CLS] token embedding.

    Returns
    -------
    np.ndarray, shape (768,), dtype float32
    """
    vit_features_dir = Path(vit_features_dir)
    npz_path = vit_features_dir / class_label / f"{stem}_vit.npz"

    if not npz_path.exists():
        raise FileNotFoundError(f"ViT feature file not found: {npz_path}")

    with np.load(npz_path) as data:
        if "cls_token" not in data:
            raise KeyError(f"Missing 'cls_token' in {npz_path}")
        cls_tok = data["cls_token"].astype(np.float32)

    if cls_tok.shape != (VIT_EMBEDDING_DIM,):
        raise ValueError(
            f"Unexpected ViT CLS embedding shape for {stem}: {cls_tok.shape}, expected ({VIT_EMBEDDING_DIM},)"
        )

    return cls_tok


def build_fusion_matrix(
    manifest_df: pd.DataFrame,
    fourier_features_dir: Path,
    vit_features_dir: Path,
    num_bins: int = FFT_BINS,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Construct the fused multimodal feature matrix X and label vector y.

    Parameters
    ----------
    manifest_df : pd.DataFrame
        Loaded manifest dataframe.
    fourier_features_dir : Path
        Directory storing outputs/fourier/features.
    vit_features_dir : Path
        Directory storing outputs/vit/features.
    num_bins : int
        Number of FFT radial frequency bins (default: 158).

    Returns
    -------
    X : np.ndarray, shape (N, 926), dtype float32
    y : np.ndarray, shape (N,), dtype int64
    metadata : dict
    """
    features_list: List[np.ndarray] = []
    labels_list: List[int] = []
    stems_list: List[str] = []
    splits_list: List[str] = []
    pairs_list: List[str] = []
    videos_list: List[str] = []

    for _, row in manifest_df.iterrows():
        stem = str(row["stem"])
        cls_label = str(row["class_label"]).lower()
        split = str(row["split"])
        pair_id = str(row["pair_id"])
        source_vid = str(row["source_video_id"])
        img_path = Path(row["image_path"])

        # 1. Fourier 158-d feature
        fft_feat = extract_or_load_fft_rps(
            image_path=img_path,
            class_label=cls_label,
            stem=stem,
            fourier_features_dir=fourier_features_dir,
            num_bins=num_bins,
        )

        # 2. ViT 768-d feature
        vit_feat = load_vit_embedding(
            stem=stem,
            class_label=cls_label,
            vit_features_dir=vit_features_dir,
        )

        # 3. Multimodal Concatenation (158 + 768 = 926)
        fused = np.concatenate([fft_feat, vit_feat], axis=-1).astype(np.float32)
        if fused.shape != (TOTAL_FEATURE_DIM,):
            raise ValueError(f"Fusion vector for {stem} has invalid shape {fused.shape}")

        features_list.append(fused)
        labels_list.append(1 if cls_label == "deepfake" else 0)
        stems_list.append(stem)
        splits_list.append(split)
        pairs_list.append(pair_id)
        videos_list.append(source_vid)

    X = np.stack(features_list, axis=0)
    y = np.array(labels_list, dtype=np.int64)

    metadata = {
        "stems": stems_list,
        "splits": splits_list,
        "pair_ids": pairs_list,
        "source_video_ids": videos_list,
        "feature_dim_fft": num_bins,
        "feature_dim_vit": VIT_EMBEDDING_DIM,
        "feature_dim_total": TOTAL_FEATURE_DIM,
        "total_samples": len(y),
    }

    return X, y, metadata


# ---------------------------------------------------------------------------
# Split Preparation & Identity-Safe Scaling
# ---------------------------------------------------------------------------

def prepare_multimodal_splits(
    manifest_path: Path,
    fourier_features_dir: Path,
    vit_features_dir: Path,
    output_dir: Path,
    scale_features: bool = True,
) -> Tuple[FusionDataSplit, FusionDataSplit, FusionDataSplit, Optional[StandardScaler]]:
    """
    Load manifest, verify zero leakage, construct feature matrix (160, 926),
    partition into train/val/test splits, and fit scaler strictly on train.

    Returns
    -------
    train_split, val_split, test_split, scaler
    """
    df = load_manifest(manifest_path)
    leak_report = verify_split_leakage(df)

    X, y, meta = build_fusion_matrix(
        manifest_df=df,
        fourier_features_dir=fourier_features_dir,
        vit_features_dir=vit_features_dir,
        num_bins=FFT_BINS,
    )

    if X.shape != (EXPECTED_TOTAL_SAMPLES, TOTAL_FEATURE_DIM):
        raise ValueError(
            f"Fusion feature matrix has shape {X.shape}, expected ({EXPECTED_TOTAL_SAMPLES}, {TOTAL_FEATURE_DIM})"
        )

    # Save full matrix archive for reproducible analysis
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "fusion_feature_matrix.npz",
        X=X,
        y=y,
        stems=np.array(meta["stems"]),
        splits=np.array(meta["splits"]),
        pair_ids=np.array(meta["pair_ids"]),
        source_video_ids=np.array(meta["source_video_ids"]),
    )

    splits_arr = np.array(meta["splits"])
    train_idx = np.where(splits_arr == "train")[0]
    val_idx = np.where(splits_arr == "val")[0]
    test_idx = np.where(splits_arr == "test")[0]

    X_train = X[train_idx].copy()
    y_train = y[train_idx].copy()
    X_val = X[val_idx].copy()
    y_val = y[val_idx].copy()
    X_test = X[test_idx].copy()
    y_test = y[test_idx].copy()

    scaler: Optional[StandardScaler] = None
    if scale_features:
        # Fit scaler STRICTLY on train split to prevent data leakage
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_val = scaler.transform(X_val).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    train_split = FusionDataSplit(
        X=X_train,
        y=y_train,
        stems=[meta["stems"][i] for i in train_idx],
        pair_ids=[meta["pair_ids"][i] for i in train_idx],
        source_video_ids=[meta["source_video_ids"][i] for i in train_idx],
        split_name="train",
    )

    val_split = FusionDataSplit(
        X=X_val,
        y=y_val,
        stems=[meta["stems"][i] for i in val_idx],
        pair_ids=[meta["pair_ids"][i] for i in val_idx],
        source_video_ids=[meta["source_video_ids"][i] for i in val_idx],
        split_name="val",
    )

    test_split = FusionDataSplit(
        X=X_test,
        y=y_test,
        stems=[meta["stems"][i] for i in test_idx],
        pair_ids=[meta["pair_ids"][i] for i in test_idx],
        source_video_ids=[meta["source_video_ids"][i] for i in test_idx],
        split_name="test",
    )

    return train_split, val_split, test_split, scaler
