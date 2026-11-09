"""
=============================================================================
Ablation Study: Neural Network Architectures
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module provides modular Multi-Layer Perceptron (MLP) binary classifiers
tailored for the three ablation study configurations:
  1. FFT-only (158 input features)
  2. ViT-only (768 input features)
  3. Fusion (926 input features)
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn


class AblationClassifier(nn.Module):
    """
    Parametric MLP classifier for deepfake detection ablation experiments.

    Parameters
    ----------
    in_features : int
        Input dimensionality (158 for FFT-only, 768 for ViT-only, 926 for Fusion).
    hidden_dims : Tuple[int, int]
        Dimensionality of hidden layers (e.g. (128, 64) for FFT, (256, 64) for ViT/Fusion).
    dropout : float
        Dropout probability for regularization (default: 0.3).
    """

    def __init__(
        self,
        in_features: int,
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
        Forward pass producing raw binary logits.

        Parameters
        ----------
        x : torch.Tensor, shape (B, in_features) or (in_features,)

        Returns
        -------
        torch.Tensor, shape (B, 1)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.block1(x)
        h = self.block2(h)
        logits = self.head(h)
        return logits

    @torch.no_grad()
    def predict_proba(
        self,
        x: Union[torch.Tensor, np.ndarray],
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Compute predicted positive class probabilities (deepfake = 1).
        """
        self.eval()
        if isinstance(x, np.ndarray):
            tensor_x = torch.from_numpy(x).float().to(device)
        else:
            tensor_x = x.float().to(device)

        logits = self.forward(tensor_x).squeeze(-1)
        probs = torch.sigmoid(logits)
        return probs.cpu().numpy()

