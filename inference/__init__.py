"""
=============================================================================
Phase 5: End-to-End Image & Video Inference Package
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This package implements Phase 5 real-time deepfake inference:
1. DeepfakePredictor: loads Phase 4 checkpoint, training scaler, extracts 926-d feature vector.
2. ImageDeepfakeDetector: facial detection via YuNet, 25% margin padding, 224x224 Lanczos resize.
3. VideoDeepfakeDetector: uniform temporal sampling, per-frame inference, majority vote and mean score aggregation.
4. launch_web_demo: local interactive forensic demonstration web application.
"""

from __future__ import annotations

from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import RESEARCH_PROTOTYPE_DISCLAIMER, DeepfakePredictor
from inference.video_inference import VideoDeepfakeDetector
from inference.web_demo import launch_web_demo

__all__ = [
    "DeepfakePredictor",
    "ImageDeepfakeDetector",
    "VideoDeepfakeDetector",
    "launch_web_demo",
    "RESEARCH_PROTOTYPE_DISCLAIMER",
]
