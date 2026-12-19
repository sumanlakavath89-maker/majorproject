"""
=============================================================================
Phase 5: End-to-End Image & Video Inference Package
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This package implements Phase 5 real-time deepfake inference:
1. DeepfakePredictor: loads Phase 4 checkpoint, training scaler, extracts 926-d feature vector.
2. ImageDeepfakeDetector: single-face detection via YuNet, 25% margin padding, 224x224 Lanczos resize.
3. GroupPhotoDeepfakeDetector: multi-face detection, independent face classification, green/red bounding boxes.
4. VideoDeepfakeDetector: uniform temporal sampling, per-frame inference, majority vote and mean score aggregation.
5. launch_web_demo: local interactive forensic demonstration web application.
"""

from __future__ import annotations

from inference.group_photo_inference import GroupPhotoDeepfakeDetector
from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import (
    EXPERIMENTAL_MILD_DISCLAIMER,
    RESEARCH_PROTOTYPE_DISCLAIMER,
    DeepfakePredictor,
)
from inference.video_inference import VideoDeepfakeDetector
from inference.web_demo import launch_web_demo

DEFAULT_YUNET_THRESHOLDS = {
    "image": 0.70,
    "group": 0.60,
    "video": 0.75,
    "extraction": 0.80,
}

__all__ = [
    "DeepfakePredictor",
    "ImageDeepfakeDetector",
    "GroupPhotoDeepfakeDetector",
    "VideoDeepfakeDetector",
    "launch_web_demo",
    "RESEARCH_PROTOTYPE_DISCLAIMER",
    "EXPERIMENTAL_MILD_DISCLAIMER",
    "DEFAULT_YUNET_THRESHOLDS",
]
