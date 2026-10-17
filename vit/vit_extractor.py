"""
=============================================================================
Phase 3: Vision Transformer (ViT) Feature Extractor
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module provides the core Vision Transformer feature extraction logic:
  - Model: Pretrained ViT-Base/16 (224x224 RGB inputs, patch size 16x16, dim 768)
  - Device: CPU execution supported by default; GPU (CUDA) used if available
  - Extraction: Spatial feature embeddings (196 patch tokens, 14x14 spatial grid)
                as well as the global CLS representation token (768-d).
  - Reproducibility: Model is locked in eval() mode with gradients disabled.

NOTE: This module extracts feature embeddings for downstream fusion in Phase 4.
      It does NOT train a classifier or make deepfake vs real predictions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import ViT_B_16_Weights, vit_b_16

logger = logging.getLogger(__name__)

# Standard ViT-Base/16 architecture constants
DEFAULT_IMAGE_SIZE: int = 224
PATCH_SIZE: int = 16
EMBEDDING_DIM: int = 768
GRID_SIZE: int = DEFAULT_IMAGE_SIZE // PATCH_SIZE  # 14
NUM_PATCHES: int = GRID_SIZE * GRID_SIZE           # 196
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class ViTEmbeddingResult:
    """
    Structured container for extracted ViT features of an image.

    Attributes
    ----------
    image_path : Path
        Path to the analyzed image.
    class_label : str
        Assigned ground-truth / folder class label ('real', 'deepfake', 'unknown').
    cls_token : Optional[np.ndarray]
        Global representation embedding of shape (768,), float32.
    patch_tokens : Optional[np.ndarray]
        Spatial patch embeddings of shape (196, 768), float32.
    spatial_grid : Optional[np.ndarray]
        Spatial patch embeddings reshaped to (14, 14, 768), float32.
    mean_patch_token : Optional[np.ndarray]
        Spatial average of all 196 patch tokens of shape (768,), float32.
    image_size : Tuple[int, int]
        Input image resolution (H, W), default (224, 224).
    device_used : str
        Device on which extraction took place ('cpu' or 'cuda').
    error : Optional[str]
        Error description if feature extraction failed, else None.
    """
    image_path: Path
    class_label: str = "unknown"
    cls_token: Optional[np.ndarray] = None
    patch_tokens: Optional[np.ndarray] = None
    spatial_grid: Optional[np.ndarray] = None
    mean_patch_token: Optional[np.ndarray] = None
    image_size: Tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    device_used: str = "cpu"
    error: Optional[str] = None

    def as_dict(self) -> Dict:
        """Return metadata dictionary (excluding large arrays for lightweight logging)."""
        return {
            "image_path": str(self.image_path),
            "stem": self.image_path.stem,
            "class_label": self.class_label,
            "has_cls_token": self.cls_token is not None,
            "has_patch_tokens": self.patch_tokens is not None,
            "has_spatial_grid": self.spatial_grid is not None,
            "cls_token_shape": list(self.cls_token.shape) if self.cls_token is not None else None,
            "patch_tokens_shape": list(self.patch_tokens.shape) if self.patch_tokens is not None else None,
            "spatial_grid_shape": list(self.spatial_grid.shape) if self.spatial_grid is not None else None,
            "image_size": list(self.image_size),
            "device_used": self.device_used,
            "error": self.error,
        }


def get_default_vit_transform() -> transforms.Compose:
    """
    Get the standard torchvision preprocessing pipeline for ViT-Base/16.
    Uses ImageNet mean/std normalization and 224x224 bilinear resize.
    """
    return transforms.Compose([
        transforms.Resize(
            (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ViTFeatureExtractor:
    """
    Modular Vision Transformer feature extractor for deepfake detection.

    Extracts both global (CLS token) and local spatial (196 patch tokens,
    14x14 grid) embeddings from ViT-Base/16.

    Parameters
    ----------
    model_name : str
        Model architecture identifier, default 'vit_b_16'.
    pretrained : bool
        If True, download / load pretrained ImageNet weights (ViT_B_16_Weights.DEFAULT).
        If False, instantiate model with random weights (useful for offline testing).
    device : Optional[str]
        Target execution device ('cpu', 'cuda', or None for auto-detection).
    weights : Optional[ViT_B_16_Weights]
        Specific torchvision weights enum instance (optional override).
    """

    def __init__(
        self,
        model_name: str = "vit_b_16",
        pretrained: bool = True,
        device: Optional[str] = None,
        weights: Optional[Union[ViT_B_16_Weights, str]] = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained

        # Determine target compute device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Determine weights configuration
        if weights is not None:
            self.weights = weights
        elif pretrained:
            self.weights = ViT_B_16_Weights.DEFAULT
        else:
            self.weights = None

        # Build ViT model and set strictly to evaluation mode
        self.model = self._initialize_model()
        self.model.to(self.device)
        self.model.eval()

        # Disable gradient calculations on all model parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Preprocessing transformation pipeline
        if self.weights is not None and hasattr(self.weights, "transforms"):
            try:
                self.transform = self.weights.transforms()
            except Exception:
                self.transform = get_default_vit_transform()
        else:
            self.transform = get_default_vit_transform()

    def _initialize_model(self) -> nn.Module:
        """Instantiate torchvision ViT model with selected weights."""
        if self.model_name == "vit_b_16":
            return vit_b_16(weights=self.weights)
        else:
            raise ValueError(
                f"Unsupported model architecture: {self.model_name}. "
                "Supported: 'vit_b_16'."
            )

    def preprocess_image(
        self,
        image_input: Union[Path, str, Image.Image, np.ndarray],
    ) -> torch.Tensor:
        """
        Load (if necessary) and preprocess an image into a normalized PyTorch tensor.

        Parameters
        ----------
        image_input : Path, str, Image.Image, or np.ndarray
            Input image representation.

        Returns
        -------
        torch.Tensor
            Preprocessed tensor of shape (3, 224, 224).

        Raises
        ------
        ValueError, FileNotFoundError
            If image cannot be read or processed.
        """
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found at path: {img_path}")
            try:
                with Image.open(img_path) as pil_img:
                    pil_img = pil_img.convert("RGB")
                    tensor = self.transform(pil_img)
            except Exception as e:
                raise ValueError(f"Corrupted or invalid image at {img_path}: {e}")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
            tensor = self.transform(pil_img)
        elif isinstance(image_input, np.ndarray):
            # Check shape: (H, W, 3) or (H, W)
            if image_input.ndim == 2:
                pil_img = Image.fromarray(image_input).convert("RGB")
            elif image_input.ndim == 3 and image_input.shape[2] == 3:
                pil_img = Image.fromarray(image_input.astype(np.uint8), mode="RGB")
            elif image_input.ndim == 3 and image_input.shape[2] == 4:
                pil_img = Image.fromarray(image_input.astype(np.uint8), mode="RGBA").convert("RGB")
            else:
                raise ValueError(f"Unsupported numpy image array shape: {image_input.shape}")
            tensor = self.transform(pil_img)
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        return tensor

    def extract_from_tensor(
        self,
        batch_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract CLS and spatial patch token embeddings from a preprocessed batch tensor.

        Parameters
        ----------
        batch_tensor : torch.Tensor
            Batch tensor of shape (B, 3, 224, 224).

        Returns
        -------
        cls_tokens : torch.Tensor
            Global CLS token embeddings of shape (B, 768).
        patch_tokens : torch.Tensor
            Spatial patch embeddings of shape (B, 196, 768).
        """
        # Ensure tensor is on active device
        x = batch_tensor.to(self.device)

        with torch.no_grad():
            n = x.shape[0]
            # 1. Project 16x16 image patches: (B, 3, 224, 224) -> (B, 196, 768)
            proj = self.model._process_input(x)

            # 2. Prepend learnable [CLS] token to patch sequence: (B, 197, 768)
            batch_class_token = self.model.class_token.expand(n, -1, -1)
            tokens = torch.cat([batch_class_token, proj], dim=1)

            # 3. Pass through 12-layer Vision Transformer encoder (includes position encoding & LayerNorm)
            encoded = self.model.encoder(tokens)  # (B, 197, 768)

            # 4. Separate CLS token and spatial patch embeddings
            cls_tokens = encoded[:, 0, :]         # (B, 768)
            patch_tokens = encoded[:, 1:, :]      # (B, 196, 768)

        return cls_tokens, patch_tokens

    def extract_single(
        self,
        image_path: Union[Path, str],
        class_label: Optional[str] = None,
    ) -> ViTEmbeddingResult:
        """
        Extract spatial and global ViT embeddings for a single image file.

        Safely catches read / corrupt file errors and returns a structured result.

        Parameters
        ----------
        image_path : Path or str
            Path to image file.
        class_label : Optional[str]
            Class label ('real', 'deepfake', etc.). If None, inferred from path.

        Returns
        -------
        ViTEmbeddingResult
            Structured result containing numpy embeddings and metadata.
        """
        p = Path(image_path)
        if class_label is None:
            # Infer from parent folders
            parts = [part.lower() for part in p.parts]
            if "real" in parts:
                class_label = "real"
            elif "deepfake" in parts:
                class_label = "deepfake"
            else:
                class_label = "unknown"

        try:
            tensor = self.preprocess_image(p)  # (3, 224, 224)
            batch = tensor.unsqueeze(0)        # (1, 3, 224, 224)

            cls_tensor, patch_tensor = self.extract_from_tensor(batch)

            # Convert to CPU numpy float32 arrays
            cls_arr = cls_tensor.squeeze(0).cpu().numpy().astype(np.float32)       # (768,)
            patch_arr = patch_tensor.squeeze(0).cpu().numpy().astype(np.float32)   # (196, 768)
            spatial_grid = patch_arr.reshape(GRID_SIZE, GRID_SIZE, EMBEDDING_DIM)  # (14, 14, 768)
            mean_patch = np.mean(patch_arr, axis=0).astype(np.float32)             # (768,)

            return ViTEmbeddingResult(
                image_path=p,
                class_label=class_label,
                cls_token=cls_arr,
                patch_tokens=patch_arr,
                spatial_grid=spatial_grid,
                mean_patch_token=mean_patch,
                image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
                device_used=str(self.device),
                error=None,
            )
        except Exception as e:
            return ViTEmbeddingResult(
                image_path=p,
                class_label=class_label,
                cls_token=None,
                patch_tokens=None,
                spatial_grid=None,
                mean_patch_token=None,
                image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
                device_used=str(self.device),
                error=str(e),
            )

    def extract_batch(
        self,
        image_paths: List[Union[Path, str]],
        class_labels: Optional[List[str]] = None,
        batch_size: int = 16,
    ) -> List[ViTEmbeddingResult]:
        """
        Extract ViT embeddings for a list of image paths using mini-batching.

        Parameters
        ----------
        image_paths : List[Path or str]
            Paths to image files.
        class_labels : Optional[List[str]]
            Matching labels for each image, or None to infer automatically.
        batch_size : int
            Number of images per model forward pass.

        Returns
        -------
        List[ViTEmbeddingResult]
            List of results aligned with input paths.
        """
        results: List[ViTEmbeddingResult] = [None] * len(image_paths)  # type: ignore

        # Prepare paths and labels
        paths = [Path(p) for p in image_paths]
        if class_labels is None:
            labels = []
            for p in paths:
                parts = [part.lower() for part in p.parts]
                if "real" in parts:
                    labels.append("real")
                elif "deepfake" in parts:
                    labels.append("deepfake")
                else:
                    labels.append("unknown")
        else:
            labels = class_labels

        total = len(paths)
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            chunk_paths = paths[start_idx:end_idx]
            chunk_labels = labels[start_idx:end_idx]

            valid_tensors: List[torch.Tensor] = []
            valid_indices: List[int] = []

            for offset, (p, lbl) in enumerate(zip(chunk_paths, chunk_labels)):
                global_idx = start_idx + offset
                try:
                    tensor = self.preprocess_image(p)
                    valid_tensors.append(tensor)
                    valid_indices.append(global_idx)
                except Exception as e:
                    results[global_idx] = ViTEmbeddingResult(
                        image_path=p,
                        class_label=lbl,
                        cls_token=None,
                        patch_tokens=None,
                        spatial_grid=None,
                        mean_patch_token=None,
                        image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
                        device_used=str(self.device),
                        error=str(e),
                    )

            if valid_tensors:
                batch_tensor = torch.stack(valid_tensors, dim=0)  # (B_valid, 3, 224, 224)
                cls_tokens, patch_tokens = self.extract_from_tensor(batch_tensor)

                cls_np = cls_tokens.cpu().numpy().astype(np.float32)
                patch_np = patch_tokens.cpu().numpy().astype(np.float32)

                for i, global_idx in enumerate(valid_indices):
                    p = paths[global_idx]
                    lbl = labels[global_idx]
                    cls_arr = cls_np[i]
                    patch_arr = patch_np[i]
                    spatial_grid = patch_arr.reshape(GRID_SIZE, GRID_SIZE, EMBEDDING_DIM)
                    mean_patch = np.mean(patch_arr, axis=0).astype(np.float32)

                    results[global_idx] = ViTEmbeddingResult(
                        image_path=p,
                        class_label=lbl,
                        cls_token=cls_arr,
                        patch_tokens=patch_arr,
                        spatial_grid=spatial_grid,
                        mean_patch_token=mean_patch,
                        image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
                        device_used=str(self.device),
                        error=None,
                    )

        return results
