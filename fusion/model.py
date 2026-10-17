"""
=============================================================================
Phase 4: Multimodal Fusion Classifier Network
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Architecture:
- Input: 926-dimensional concatenated feature vector:
    * 158-d Fourier Radial Power Spectrum (azimuthally-averaged frequency profile)
    * 768-d Vision Transformer (ViT-Base/16) [CLS] token spatial embedding
- Multilayer Perceptron (MLP) with Batch Normalization, ReLU activation, and Dropout.
- Binary classification head outputting raw logits for numerical stability with BCEWithLogitsLoss.
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn


class MultimodalFusionClassifier(nn.Module):
    """
    Multimodal deepfake classifier combining frequency and spatial representations.

    Parameters
    ----------
    in_features : int
        Input dimensionality (default: 926).
    hidden_dims : Tuple[int, int]
        Hidden layer sizes (default: (256, 64)).
    dropout : float
        Dropout probability for regularization (default: 0.3).
    """

    def __init__(
        self,
        in_features: int = 926,
        hidden_dims: Tuple[int, int] = (256, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout

        h1, h2 = hidden_dims

        self.block1 = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.block2 = nn.Sequential(
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=max(0.1, dropout * 0.7)),
        )

        self.head = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass producing binary logits.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 926)
            Batch of multimodal feature vectors.

        Returns
        -------
        torch.Tensor, shape (B, 1)
            Raw unnormalized logits.
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.block1(x)
        h = self.block2(h)
        logits = self.head(h)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: Union[torch.Tensor, np.ndarray], device: str = "cpu") -> np.ndarray:
        """
        Compute predicted probabilities for the positive class (deepfake = 1).

        Parameters
        ----------
        x : Tensor or ndarray, shape (B, 926)
        device : str

        Returns
        -------
        np.ndarray, shape (B,) in [0.0, 1.0]
        """
        self.eval()
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(x).float().to(device)
        else:
            t = x.float().to(device)

        if t.dim() == 1:
            t = t.unsqueeze(0)

        logits = self.forward(t).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    @torch.no_grad()
    def predict(
        self,
        x: Union[torch.Tensor, np.ndarray],
        threshold: float = 0.5,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Compute binary class predictions (0=real, 1=deepfake).
        """
        probs = self.predict_proba(x, device=device)
        return (probs >= threshold).astype(np.int64)
