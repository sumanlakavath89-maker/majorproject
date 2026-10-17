"""
=============================================================================
Phase 4: Multimodal Feature Fusion and Classifier Training
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This package implements Phase 4 multimodal feature fusion:
1. Feature Matrix Construction:
   - ViT Spatial Embedding: [CLS] token embedding of shape (768,)
   - Fourier Frequency Features: 158-bin Radial Power Spectrum of shape (158,)
   - Concatenated Fusion Matrix: Shape (160, 926) for 160 FaceForensics++ face crops.
2. Manifest Compliance & Zero Leakage:
   - Video pair-disjoint Train (96), Validation (32), Test (32) splits.
   - Zero source video or pair ID leakage across splits.
   - Scaler fitted strictly on the training partition only.
3. Checkpoint-Driven Model Selection:
   - PyTorch MultimodalFusionClassifier (926 -> 256 -> 64 -> 1).
   - Validation-performance-based checkpointing (best_checkpoint.pt).
4. Strictly Isolated Test Set Evaluation:
   - Test evaluation performed strictly after model selection terminates.
   - Comprehensive forensic metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
"""

from __future__ import annotations

from fusion.dataset import (
    FFT_BINS,
    VIT_EMBEDDING_DIM,
    TOTAL_FEATURE_DIM,
    FusionDataSplit,
    build_fusion_matrix,
    load_manifest,
    prepare_multimodal_splits,
    verify_split_leakage,
)
from fusion.model import MultimodalFusionClassifier
from fusion.trainer import FusionTrainer
from fusion.evaluator import FusionEvaluator
from fusion.pipeline import run_fusion_pipeline

__all__ = [
    "FFT_BINS",
    "VIT_EMBEDDING_DIM",
    "TOTAL_FEATURE_DIM",
    "FusionDataSplit",
    "build_fusion_matrix",
    "load_manifest",
    "prepare_multimodal_splits",
    "verify_split_leakage",
    "MultimodalFusionClassifier",
    "FusionTrainer",
    "FusionEvaluator",
    "run_fusion_pipeline",
]
