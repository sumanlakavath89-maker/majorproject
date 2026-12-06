"""
=============================================================================
Phase 5 Extension: Group-Photo Deepfake Detection Module
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Accept a single image (group photo, portrait, or scene with multiple people).
2. Detect ALL facial regions using OpenCV YuNet face detector (not just the largest).
3. Crop, pad (25% margin), and resize each detected face to 224×224 RGB.
4. Extract 158-d Fourier RPS + 768-d ViT CLS features (926-d total) per face.
5. Classify each face independently with the trained MLP model and scaler.
6. Overlay colored bounding boxes (green=REAL, red=DEEPFAKE) with individual
   confidence scores on the original image.
7. Return a structured result dict with per-face verdicts and overall summary.
8. Handle small faces, blurred faces, and no-face scenarios gracefully.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from inference.predictor import RESEARCH_PROTOTYPE_DISCLAIMER, DeepfakePredictor
from preprocessing.video_dataset import ensure_yunet_model

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_FACE_DIM = 20          # Minimum padded crop dimension (pixels)
FALLBACK_THRESHOLD = 0.45  # Secondary confidence threshold if initial detection finds 0 faces


class GroupPhotoDeepfakeDetector:
    """
    Multi-face deepfake detector for group photographs.

    Detects ALL faces in a single image (not just the largest), classifies
    each face independently with the trained FFT+ViT MLP model, and returns
    per-face verdicts with an annotated bounding-box overlay image.

    Parameters
    ----------
    predictor : DeepfakePredictor
        Initialized predictor with checkpoint, scaler, and ViT extractor.
    models_dir : Path, optional
        Directory containing face_detection_yunet.onnx.
    min_face_confidence : float
        YuNet detection confidence threshold (default: 0.60).
        Falls back to FALLBACK_THRESHOLD (0.45) if no faces found at this level.
    margin_ratio : float
        Fractional margin added around each bounding box (default: 0.25).
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        models_dir: Optional[Path] = None,
        min_face_confidence: float = 0.60,
        margin_ratio: float = 0.25,
    ) -> None:
        self.predictor = predictor
        self.min_face_confidence = min_face_confidence
        self.margin_ratio = margin_ratio

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(models_dir)
        self.yunet_model_path = ensure_yunet_model(
            self.models_dir / "face_detection_yunet.onnx"
        )

    def detect_group_faces(self, img_bgr: np.ndarray) -> List[Dict]:
        """Backward-compatible alias for _detect_all_faces()."""
        return self._detect_all_faces(img_bgr)

    def _detect_all_faces(
        self,
        img_bgr: np.ndarray,
    ) -> List[Dict]:
        """
        Detect ALL faces in a BGR image using YuNet.

        Unlike image_inference._detect_and_crop_face() which picks only the
        largest face, this method returns every face above the confidence
        threshold, sorted by area (largest first).

        Parameters
        ----------
        img_bgr : np.ndarray
            Full BGR image (any resolution).

        Returns
        -------
        list of dict, each with keys:
            'bbox'       : [x, y, w, h] original YuNet detection box
            'confidence' : float detection score
        Sorted by bounding box area descending.
        """
        h_orig, w_orig = img_bgr.shape[:2]
        detector = cv2.FaceDetectorYN_create(
            str(self.yunet_model_path),
            "",
            (w_orig, h_orig),
            score_threshold=self.min_face_confidence,
        )
        _, faces = detector.detect(img_bgr)

        # Fallback: lower threshold if zero faces detected initially
        if (faces is None or len(faces) == 0) and self.min_face_confidence > FALLBACK_THRESHOLD:
            logger.debug(
                "No faces at threshold %.2f; retrying at %.2f",
                self.min_face_confidence,
                FALLBACK_THRESHOLD,
            )
            detector.setScoreThreshold(FALLBACK_THRESHOLD)
            _, faces = detector.detect(img_bgr)

        if faces is None or len(faces) == 0:
            return []

        face_records = []
        for face in faces:
            x, y, w, h = face[0:4].astype(int)
            conf = float(face[-1])
            # Clamp to image bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_orig - x)
            h = min(h, h_orig - y)
            if w > 0 and h > 0:
                face_records.append({"bbox": [x, y, w, h], "confidence": conf})

        # Sort by area descending (largest face first)
        face_records.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
        return face_records

    def _crop_face(
        self,
        img_bgr: np.ndarray,
        bbox: List[int],
    ) -> Tuple[Optional[Image.Image], Optional[List[int]]]:
        """
        Apply margin padding and crop a single face to 224×224 PIL Image.

        Parameters
        ----------
        img_bgr : np.ndarray
            Source BGR image.
        bbox : [x, y, w, h]
            YuNet detection bounding box.

        Returns
        -------
        (pil_crop_224, padded_bbox) or (None, None) if crop is too small.
        padded_bbox is [x1, y1, x2, y2] (clamped).
        """
        h_orig, w_orig = img_bgr.shape[:2]
        x, y, w, h = bbox

        margin_x = int(w * self.margin_ratio)
        margin_y = int(h * self.margin_ratio)

        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(w_orig, x + w + margin_x)
        y2 = min(h_orig, y + h + margin_y)

        crop_bgr = img_bgr[y1:y2, x1:x2]
        if (
            crop_bgr.size == 0
            or crop_bgr.shape[0] < MIN_FACE_DIM
            or crop_bgr.shape[1] < MIN_FACE_DIM
        ):
            return None, None

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb).resize((224, 224), Image.Resampling.LANCZOS)
        return pil_crop, [x1, y1, x2, y2]

    def _annotate_image(
        self,
        img_bgr: np.ndarray,
        per_face_results: List[Dict],
    ) -> str:
        """
        Draw colored bounding boxes and labels on the image for each face.

        Green (BGR: 0,255,0)  → REAL
        Red   (BGR: 0,0,255)  → DEEPFAKE

        Returns
        -------
        str : base64-encoded PNG of the annotated image.
        """
        annotated = img_bgr.copy()

        for face in per_face_results:
            bbox = face["bbox"]          # original [x, y, w, h]
            prediction = face["prediction"]
            score = face["score"]
            face_idx = face["face_index"]

            x, y, w, h = bbox
            x2 = x + w
            y2 = y + h

            color_bgr = (0, 255, 0) if prediction == "REAL" else (0, 0, 255)
            verdict_short = "REAL" if prediction == "REAL" else "FAKE"
            label = f"F{face_idx}: {verdict_short} {score:.4f}"

            # Draw rectangle
            cv2.rectangle(annotated, (x, y), (x2, y2), color_bgr, 2)

            # Draw label above bounding box
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            label_y = max(y - 6, text_h + 4)
            # Background rectangle for readability
            cv2.rectangle(
                annotated,
                (x, label_y - text_h - baseline - 2),
                (x + text_w + 2, label_y + baseline - 2),
                color_bgr,
                cv2.FILLED,
            )
            # White text on colored background
            cv2.putText(
                annotated, label,
                (x + 1, label_y - baseline),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
            )

        # Encode to PNG and base64
        success, buf = cv2.imencode(".png", annotated)
        if not success:
            return ""
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def detect_group_photo(
        self,
        image_input: Union[Path, str, Image.Image, np.ndarray],
    ) -> Dict:
        """
        Run multi-face deepfake detection on a group photograph.

        Parameters
        ----------
        image_input : Path, str, PIL Image, or numpy array (RGB)
            The image to analyze.

        Returns
        -------
        dict with keys:
            status, image_path, total_faces_detected, faces_analyzed,
            faces_skipped, overall_verdict, deepfake_count, real_count,
            max_deepfake_score, per_face_results, annotated_image_b64,
            disclaimer.
        """
        img_path_str = (
            str(image_input) if isinstance(image_input, (str, Path)) else "in_memory_image"
        )

        # ── 1. Load image ──────────────────────────────────────────────────────
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                return {
                    "status": "ERROR",
                    "error": f"Image file not found: {p}",
                    "image_path": img_path_str,
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
            if p.stat().st_size == 0:
                return {
                    "status": "ERROR",
                    "error": f"Zero-byte corrupted image file: {p.name}",
                    "image_path": img_path_str,
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
            try:
                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    with Image.open(p) as pil_raw:
                        img_bgr = cv2.cvtColor(
                            np.array(pil_raw.convert("RGB")), cv2.COLOR_RGB2BGR
                        )
            except (UnidentifiedImageError, Exception) as err:
                return {
                    "status": "ERROR",
                    "error": f"Unreadable or corrupted image: {err}",
                    "image_path": img_path_str,
                    "prediction": "INDETERMINATE",
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
        elif isinstance(image_input, np.ndarray):
            # Accept RGB numpy arrays; convert to BGR for OpenCV
            if image_input.ndim == 3 and image_input.shape[2] == 3:
                img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = image_input.copy()
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            return {
                "status": "ERROR",
                "error": f"Unsupported input type: {type(image_input)}",
                "image_path": img_path_str,
                "prediction": "INDETERMINATE",
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        if img_bgr is None or img_bgr.size == 0:
            return {
                "status": "ERROR",
                "error": "Failed to decode image (empty array after loading).",
                "image_path": img_path_str,
                "prediction": "INDETERMINATE",
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        # ── 2. Detect all faces ────────────────────────────────────────────────
        face_records = self._detect_all_faces(img_bgr)

        if not face_records:
            return {
                "status": "NO_FACE_DETECTED",
                "image_path": img_path_str,
                "total_faces_detected": 0,
                "faces_analyzed": 0,
                "faces_skipped": 0,
                "overall_verdict": "INDETERMINATE",
                "deepfake_count": 0,
                "real_count": 0,
                "max_deepfake_score": 0.0,
                "per_face_results": [],
                "annotated_image_b64": None,
                "message": (
                    f"No facial regions detected with confidence >= {self.min_face_confidence} "
                    f"(also tried fallback threshold {FALLBACK_THRESHOLD}). "
                    "Ensure faces are well-lit, unobstructed, and large enough in the image."
                ),
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        total_detected = len(face_records)

        # ── 3. Crop, classify each face ────────────────────────────────────────
        per_face_results: List[Dict] = []
        skipped = 0

        for idx, fr in enumerate(face_records):
            bbox = fr["bbox"]
            conf = fr["confidence"]

            pil_crop, padded_bbox = self._crop_face(img_bgr, bbox)

            if pil_crop is None:
                skipped += 1
                logger.debug(
                    "Face %d skipped: crop too small or empty (bbox=%s).", idx, bbox
                )
                continue

            # Run inference through existing predictor
            try:
                pred_dict = self.predictor.predict_face_crop(pil_crop)
            except Exception as exc:
                logger.warning("Face %d inference failed: %s", idx, exc)
                skipped += 1
                continue

            per_face_results.append({
                "face_index": idx,
                "face_confidence": round(conf, 4),
                "bbox": [int(v) for v in bbox],
                "padded_bbox": [int(v) for v in padded_bbox],
                "crop_size": [224, 224],
                "prediction": pred_dict["prediction"],
                "score": round(pred_dict["score"], 4),
                "raw_logit": round(pred_dict["raw_logit"], 4),
                "threshold": pred_dict["threshold"],
                "fft_energy_mean": round(pred_dict["fft_energy_mean"], 6),
                "vit_norm": round(pred_dict["vit_norm"], 4),
                "is_calibrated": False,
            })

        faces_analyzed = len(per_face_results)

        # ── 4. Aggregate results ───────────────────────────────────────────────
        if faces_analyzed == 0:
            return {
                "status": "NO_FACE_DETECTED",
                "image_path": img_path_str,
                "total_faces_detected": total_detected,
                "faces_analyzed": 0,
                "faces_skipped": skipped,
                "overall_verdict": "INDETERMINATE",
                "deepfake_count": 0,
                "real_count": 0,
                "max_deepfake_score": 0.0,
                "per_face_results": [],
                "annotated_image_b64": None,
                "message": (
                    f"Detected {total_detected} face(s) but all were too small or low quality "
                    f"(minimum dimension: {MIN_FACE_DIM}px after padding). "
                    "Try a higher-resolution image."
                ),
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        deepfake_faces = [f for f in per_face_results if f["prediction"] == "DEEPFAKE"]
        real_faces = [f for f in per_face_results if f["prediction"] == "REAL"]

        deepfake_count = len(deepfake_faces)
        real_count = len(real_faces)

        # Overall verdict: flag as DEEPFAKE if ANY face is classified deepfake
        if deepfake_count > 0:
            overall_verdict = "DEEPFAKE"
        else:
            overall_verdict = "REAL"

        max_deepfake_score = (
            max(f["score"] for f in deepfake_faces) if deepfake_faces else 0.0
        )

        # ── 5. Generate annotated image ────────────────────────────────────────
        annotated_b64 = self._annotate_image(img_bgr, per_face_results)

        return {
            "status": "SUCCESS",
            "image_path": img_path_str,
            "total_faces_detected": total_detected,
            "faces_analyzed": faces_analyzed,
            "faces_skipped": skipped,
            "overall_verdict": overall_verdict,
            "deepfake_count": deepfake_count,
            "real_count": real_count,
            "max_deepfake_score": round(max_deepfake_score, 4),
            "per_face_results": per_face_results,
            "annotated_image_b64": annotated_b64,
            "is_calibrated": False,
            "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
        }
