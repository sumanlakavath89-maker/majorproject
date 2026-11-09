"""
=============================================================================
Ablation Study: Feature Slicing & Dataset Partitioning
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Load precomputed multimodal features from outputs/fusion/fusion_feature_matrix.npz.
2. Slice features cleanly according to ablation configuration:
     - FFT-only: indices [0:158] (158-d Radial Power Spectrum)
     - ViT-only: indices [158:926] (768-d CLS token embedding)
     - Fusion:   indices [0:926] (926-d concatenated representation)
3. Enforce the exact same video-pair-based disjoint splits:
     - Train: Pairs 183_253, 469_481, 585_599 (96 samples, 48 Real / 48 Deepfake)
     - Val:   Pair 672_720 (32 samples, 16 Real / 16 Deepfake)
     - Test:  Pair 866_878 (32 samples, 16 Real / 16 Deepfake)
4. Fit StandardScaler strictly on the training partition only (zero leakage).
5. Build PyTorch DataLoader objects for training and validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Constants
FFT_FEATURE_DIM: int = 158
VIT_FEATURE_DIM: int = 768
FUSION_FEATURE_DIM: int = 926


@dataclass
class AblationSplitData:
    """Container for split arrays and metadata."""
    name: str
    X: np.ndarray             # Unscaled features
    X_scaled: np.ndarray      # Scaled features
    y: np.ndarray             # Binary ground truth [0 = real, 1 = deepfake]
    stems: np.ndarray
    pair_ids: np.ndarray

    def to_dataloader(self, batch_size: int = 16, shuffle: bool = False) -> DataLoader:
        tensor_x = torch.from_numpy(self.X_scaled).float()
        tensor_y = torch.from_numpy(self.y).float().unsqueeze(-1)
        dataset = TensorDataset(tensor_x, tensor_y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def load_ablation_splits(
    feature_matrix_path: Path,
    config_name: str,
) -> Tuple[AblationSplitData, AblationSplitData, AblationSplitData, StandardScaler]:
    """
    Load, slice, and scale dataset partitions for a specific ablation configuration.

    Parameters
    ----------
    feature_matrix_path : Path
        Path to outputs/fusion/fusion_feature_matrix.npz.
    config_name : str
        'fft_only', 'vit_only', or 'fusion'.

    Returns
    -------
    train_split : AblationSplitData
    val_split : AblationSplitData
    test_split : AblationSplitData
    scaler : StandardScaler (fitted on train split only)
    """
    feature_matrix_path = Path(feature_matrix_path)
    if not feature_matrix_path.exists():
        raise FileNotFoundError(f"Feature matrix archive not found: {feature_matrix_path}")

    with np.load(feature_matrix_path, allow_pickle=True) as data:
        X_all = data["X"]
        y_all = data["y"]
        splits_all = data["splits"]
        stems_all = data["stems"]
        pair_ids_all = data["pair_ids"]

    # Slice features
    if config_name == "fft_only":
        X_sub = X_all[:, :FFT_FEATURE_DIM]
    elif config_name == "vit_only":
        X_sub = X_all[:, FFT_FEATURE_DIM:FUSION_FEATURE_DIM]
    elif config_name == "fusion":
        X_sub = X_all[:, :FUSION_FEATURE_DIM]
    else:
        raise ValueError(f"Unknown ablation configuration: {config_name}. Must be 'fft_only', 'vit_only', or 'fusion'.")

    # Split masks
    train_mask = (splits_all == "train")
    val_mask = (splits_all == "val")
    test_mask = (splits_all == "test")

    X_train_raw = X_sub[train_mask]
    y_train = y_all[train_mask].astype(int)
    stems_train = stems_all[train_mask]
    pairs_train = pair_ids_all[train_mask]

    X_val_raw = X_sub[val_mask]
    y_val = y_all[val_mask].astype(int)
    stems_val = stems_all[val_mask]
    pairs_val = pair_ids_all[val_mask]

    X_test_raw = X_sub[test_mask]
    y_test = y_all[test_mask].astype(int)
    stems_test = stems_all[test_mask]
    pairs_test = pair_ids_all[test_mask]

    # Verify zero subject leakage
    train_pairs_set = set(pairs_train)
    val_pairs_set = set(pairs_val)
    test_pairs_set = set(pairs_test)

    assert len(train_pairs_set.intersection(val_pairs_set)) == 0, "Leakage between train and val pairs!"
    assert len(train_pairs_set.intersection(test_pairs_set)) == 0, "Leakage between train and test pairs!"
    assert len(val_pairs_set.intersection(test_pairs_set)) == 0, "Leakage between val and test pairs!"

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    train_split = AblationSplitData(
        name="train",
        X=X_train_raw,
        X_scaled=X_train_scaled,
        y=y_train,
        stems=stems_train,
        pair_ids=pairs_train,
    )

    val_split = AblationSplitData(
        name="val",
        X=X_val_raw,
        X_scaled=X_val_scaled,
        y=y_val,
        stems=stems_val,
        pair_ids=pairs_val,
    )

    test_split = AblationSplitData(
        name="test",
        X=X_test_raw,
        X_scaled=X_test_scaled,
        y=y_test,
        stems=stems_test,
        pair_ids=pairs_test,
    )

    return train_split, val_split, test_split, scaler

