"""
=============================================================================
Phase 5: Single-Image Deepfake Detection Module
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Accept image files (.png, .jpg, .jpeg, .webp, .bmp).
2. Validate image integrity and handle errors gracefully.
3. Detect facial regions using OpenCV YuNet face detector with 25% margin padding.
4. If no face is detected with high confidence, attempt multi-scale thresholding or handle gracefully.
5. Standardize face crop to 224x224 RGB via Lanczos interpolation.
6. Extract multimodal features and produce forensic prediction verdict.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from inference.predictor import RESEARCH_PROTOTYPE_DISCLAIMER, DeepfakePredictor
from preprocessing.video_dataset import ensure_yunet_model

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class ImageDeepfakeDetector:
    """
    End-to-end single-image deepfake detector.

    Parameters
    ----------
    predictor : DeepfakePredictor
        Initialized predictor with checkpoint and scaler.
    models_dir : Path
        Directory containing face_detection_yunet.onnx.
    min_face_confidence : float
        YuNet face detection confidence threshold (default: 0.70).
    margin_ratio : float
        Margin padding added to facial bounding box (default: 0.25).
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        models_dir: Optional[Path] = None,
        min_face_confidence: float = 0.70,
        margin_ratio: float = 0.25,
    ) -> None:
        self.predictor = predictor
        self.min_face_confidence = min_face_confidence
        self.margin_ratio = margin_ratio

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(models_dir)
        self.yunet_model_path = ensure_yunet_model(self.models_dir / "face_detection_yunet.onnx")

    def _detect_and_crop_face(
        self,
        img_bgr: np.ndarray,
    ) -> Tuple[Optional[Image.Image], Optional[float], Optional[Tuple[int, int, int, int]]]:
        """
        Detect the largest face in the BGR image and crop with margin padding.

        Returns
        -------
        cropped_pil, face_confidence, (x, y, w, h)
        """
        h_orig, w_orig = img_bgr.shape[:2]
        detector = cv2.FaceDetectorYN_create(
            str(self.yunet_model_path),
            "",
            (w_orig, h_orig),
            score_threshold=self.min_face_confidence,
        )
        _, faces = detector.detect(img_bgr)

        # Fallback to lower threshold if not initially detected
        if (faces is None or len(faces) == 0) and self.min_face_confidence > 0.50:
            detector.setScoreThreshold(0.50)
            _, faces = detector.detect(img_bgr)

        if faces is None or len(faces) == 0:
            return None, None, None

        # Choose the largest face by bounding box area
        best_face = max(faces, key=lambda f: f[2] * f[3])
        conf = float(best_face[-1])
        x, y, w, h = best_face[0:4].astype(int)

        # 25% margin padding
        margin_x = int(w * self.margin_ratio)
        margin_y = int(h * self.margin_ratio)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(w_orig, x + w + margin_x)
        y2 = min(h_orig, y + h + margin_y)

        crop_bgr = img_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 20 or crop_bgr.shape[1] < 20:
            return None, None, None

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb).resize((224, 224), Image.Resampling.LANCZOS)

        return pil_crop, conf, (x, y, w, h)

    def detect_image(
        self,
        image_input: Union[Path, str, Image.Image, np.ndarray],
        force_direct_crop: bool = False,
    ) -> Dict:
        """
        Execute deepfake detection on an input image.

        Parameters
        ----------
        image_input : Path, str, PIL Image, or numpy array
        force_direct_crop : bool
            If True, treats the image as an already-cropped facial patch without running YuNet.

        Returns
        -------
        dict
            Structured detection results.
        """
        # 1. Validation and Loading
        img_path_str = str(image_input) if isinstance(image_input, (str, Path)) else "in_memory_image"
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                return {
                    "status": "ERROR",
                    "error": f"Image file not found: {p}",
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
            if p.stat().st_size == 0:
                return {
                    "status": "ERROR",
                    "error": f"Zero-byte corrupted image file: {p.name}",
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
            try:
                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    # Try PIL fallback
                    with Image.open(p) as pil_raw:
                        img_bgr = cv2.cvtColor(np.array(pil_raw.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception as err:
                return {
                    "status": "ERROR",
                    "error": f"Unreadable or corrupted image file: {err}",
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
        elif isinstance(image_input, np.ndarray):
            img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR) if image_input.ndim == 3 else image_input
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            return {
                "status": "ERROR",
                "error": f"Unsupported input type: {type(image_input)}",
                "prediction": "INDETERMINATE",
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        # 2. Facial Detection & Preprocessing
        if force_direct_crop:
            # Image is already a cropped face
            pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            proc_crop = pil_rgb.resize((224, 224), Image.Resampling.LANCZOS)
            face_detected = True
            face_conf = 1.0
            bbox = (0, 0, img_bgr.shape[1], img_bgr.shape[0])
        else:
            proc_crop, face_conf, bbox = self._detect_and_crop_face(img_bgr)
            face_detected = proc_crop is not None

            # Fallback if image is already 224x224 (e.g. from dataset/processed/):
            if not face_detected and img_bgr.shape[:2] == (224, 224):
                pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                proc_crop = pil_rgb
                face_detected = True
                face_conf = 0.50
                bbox = (0, 0, 224, 224)

        if not face_detected or proc_crop is None:
            return {
                "status": "NO_FACE_DETECTED",
                "image_path": img_path_str,
                "prediction": "INDETERMINATE",
                "score": 0.0,
                "message": (
                    f"No facial region detected with confidence >= {self.min_face_confidence}. "
                    "Ensure face is well-lit and oriented towards camera."
                ),
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        # 3. Predict on 224x224 crop
        pred_res = self.predictor.predict_face_crop(proc_crop)

        return {
            "status": "SUCCESS",
            "image_path": img_path_str,
            "prediction": pred_res["prediction"],
            "score": pred_res["score"],
            "raw_logit": pred_res["raw_logit"],
            "threshold": pred_res["threshold"],
            "face_detected": True,
            "face_confidence": float(face_conf),
            "face_bbox": [int(v) for v in bbox] if bbox else None,
            "crop_size": [224, 224],
            "feature_dim": pred_res["feature_dim"],
            "fft_energy_mean": pred_res["fft_energy_mean"],
            "vit_norm": pred_res["vit_norm"],
            "is_calibrated": False,
            "disclaimer": pred_res["disclaimer"],
        }
