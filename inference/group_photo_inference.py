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
MIXED_SCALE_THRESHOLD = 0.50  # Secondary native-resolution pass for missed small faces
MIXED_SCALE_NMS_IOU = 0.35    # IoU threshold for merging primary & secondary passes
FALLBACK_THRESHOLD = 0.45  # Fallback threshold when combined detection finds 0 faces
ABSTENTION_PREDICTION = "ABSTAIN_LOW_RES"
ABSTENTION_REASON_LOW_RES = "BELOW_MIN_CROP_DIMENSION"
ABSTENTION_COLOR_BGR = (0, 180, 255)  # Neutral amber in BGR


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

    @staticmethod
    def _extract_face_records(
        faces: Optional[np.ndarray],
        w_orig: int,
        h_orig: int,
    ) -> List[Dict]:
        """Convert raw YuNet detections into clamped bbox/confidence records."""
        if faces is None or len(faces) == 0:
            return []

        records: List[Dict] = []
        for face in faces:
            x, y, w, h = face[0:4].astype(int)
            conf = float(face[-1])
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_orig - x)
            h = min(h, h_orig - y)
            if w > 0 and h > 0:
                records.append({"bbox": [x, y, w, h], "confidence": conf})
        return records

    @staticmethod
    def _compute_iou(box_a: List[int], box_b: List[int]) -> float:
        """Compute Intersection-over-Union for two [x, y, w, h] boxes."""
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax1 + aw, bx1 + bw)
        iy2 = min(ay1 + ah, by1 + bh)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def _merge_detections_nms(
        cls,
        primary_records: List[Dict],
        secondary_records: List[Dict],
        iou_threshold: float = MIXED_SCALE_NMS_IOU,
    ) -> List[Dict]:
        """Merge primary and secondary detections using confidence-ordered NMS."""
        tagged = [(1, rec) for rec in primary_records] + [
            (0, rec) for rec in secondary_records
        ]
        tagged.sort(key=lambda item: (item[1]["confidence"], item[0]), reverse=True)

        kept: List[Dict] = []
        for _, candidate in tagged:
            if all(
                cls._compute_iou(candidate["bbox"], existing["bbox"]) < iou_threshold
                for existing in kept
            ):
                kept.append(candidate)
        return kept

    def _detect_all_faces(
        self,
        img_bgr: np.ndarray,
    ) -> List[Dict]:
        """
        Detect ALL faces in a BGR image using YuNet.

        Runs a primary pass at `min_face_confidence` (0.60), a secondary
        native-resolution pass at `MIXED_SCALE_THRESHOLD` (0.50) merged via
        IoU-based NMS (0.35) to recover missed smaller faces even when larger
        faces are present, and falls back to `FALLBACK_THRESHOLD` (0.45)
        exclusively when the combined result is empty.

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
        face_records = self._extract_face_records(faces, w_orig, h_orig)

        # Mixed-scale secondary pass at 0.50 even when primary already found faces
        if self.min_face_confidence > MIXED_SCALE_THRESHOLD:
            detector.setScoreThreshold(MIXED_SCALE_THRESHOLD)
            _, secondary_faces = detector.detect(img_bgr)
            secondary_records = self._extract_face_records(
                secondary_faces, w_orig, h_orig
            )
            if secondary_records:
                face_records = self._merge_detections_nms(
                    face_records,
                    secondary_records,
                    iou_threshold=MIXED_SCALE_NMS_IOU,
                )

        # Fallback: lower threshold to 0.45 exclusively if combined result is empty
        if not face_records and self.min_face_confidence > FALLBACK_THRESHOLD:
            logger.debug(
                "No faces in primary/mixed-scale passes; retrying at %.2f",
                FALLBACK_THRESHOLD,
            )
            detector.setScoreThreshold(FALLBACK_THRESHOLD)
            _, fallback_faces = detector.detect(img_bgr)
            face_records = self._extract_face_records(fallback_faces, w_orig, h_orig)

        if not face_records:
            return []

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
            score = face.get("score")
            face_idx = face["face_index"]

            x, y, w, h = bbox
            x2 = x + w
            y2 = y + h

            if face.get("abstained") or prediction == ABSTENTION_PREDICTION:
                color_bgr = ABSTENTION_COLOR_BGR
                label = f"F{face_idx}: LOW-RES (ABSTAIN)"
            else:
                color_bgr = (0, 255, 0) if prediction == "REAL" else (0, 0, 255)
                verdict_short = "REAL" if prediction == "REAL" else "FAKE"
                score_val = float(score) if isinstance(score, (int, float)) else 0.0
                label = f"F{face_idx}: {verdict_short} {score_val:.4f}"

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

    @staticmethod
    def _error_response(error_msg: str, img_path_str: str) -> Dict:
        """Build a schema-consistent ERROR response with zero face counts."""
        return {
            "status": "ERROR",
            "classification_status": "ERROR",
            "error": error_msg,
            "image_path": img_path_str,
            "total_faces_detected": 0,
            "detected_face_count": 0,
            "faces_analyzed": 0,
            "classified_face_count": 0,
            "faces_skipped": 0,
            "abstained_face_count": 0,
            "abstention_reasons": {},
            "overall_verdict": "INDETERMINATE",
            "prediction": "INDETERMINATE",
            "deepfake_count": 0,
            "real_count": 0,
            "max_deepfake_score": 0.0,
            "per_face_results": [],
            "annotated_image_b64": None,
            "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
        }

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
            status, classification_status, image_path, total_faces_detected,
            detected_face_count, faces_analyzed, classified_face_count,
            faces_skipped, abstained_face_count, abstention_reasons,
            overall_verdict, deepfake_count, real_count, max_deepfake_score,
            per_face_results, annotated_image_b64, disclaimer.
        """
        img_path_str = (
            str(image_input) if isinstance(image_input, (str, Path)) else "in_memory_image"
        )

        # ── 1. Load image ──────────────────────────────────────────────────────
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                return self._error_response(f"Image file not found: {p}", img_path_str)
            if p.stat().st_size == 0:
                return self._error_response(
                    f"Zero-byte corrupted image file: {p.name}", img_path_str
                )
            try:
                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    with Image.open(p) as pil_raw:
                        img_bgr = cv2.cvtColor(
                            np.array(pil_raw.convert("RGB")), cv2.COLOR_RGB2BGR
                        )
            except (UnidentifiedImageError, Exception) as err:
                return self._error_response(
                    f"Unreadable or corrupted image: {err}", img_path_str
                )
        elif isinstance(image_input, np.ndarray):
            # Accept RGB numpy arrays; convert to BGR for OpenCV
            if image_input.ndim == 3 and image_input.shape[2] == 3:
                img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = image_input.copy()
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            return self._error_response(
                f"Unsupported input type: {type(image_input)}", img_path_str
            )

        if img_bgr is None or img_bgr.size == 0:
            return self._error_response(
                "Failed to decode image (empty array after loading).", img_path_str
            )

        # ── 2. Detect all faces ────────────────────────────────────────────────
        face_records = self._detect_all_faces(img_bgr)

        if not face_records:
            return {
                "status": "NO_FACE_DETECTED",
                "classification_status": "NO_FACE_DETECTED",
                "image_path": img_path_str,
                "total_faces_detected": 0,
                "detected_face_count": 0,
                "faces_analyzed": 0,
                "classified_face_count": 0,
                "faces_skipped": 0,
                "abstained_face_count": 0,
                "abstention_reasons": {},
                "overall_verdict": "INDETERMINATE",
                "prediction": "INDETERMINATE",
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
        h_orig, w_orig = img_bgr.shape[:2]

        # ── 3. Crop, classify each face (or abstain if below MIN_FACE_DIM) ─────
        per_face_results: List[Dict] = []
        skipped = 0
        abstained_low_res = 0

        for idx, fr in enumerate(face_records):
            bbox = fr["bbox"]
            conf = fr["confidence"]

            pil_crop, padded_bbox = self._crop_face(img_bgr, bbox)

            if pil_crop is None:
                bx, by, bw, bh = bbox
                mx = int(bw * self.margin_ratio)
                my = int(bh * self.margin_ratio)
                px1 = max(0, bx - mx)
                py1 = max(0, by - my)
                px2 = min(w_orig, bx + bw + mx)
                py2 = min(h_orig, by + bh + my)
                cw = max(0, px2 - px1)
                ch = max(0, py2 - py1)
                skipped += 1
                abstained_low_res += 1
                logger.debug(
                    "Face %d abstained (%s): crop %dx%d < MIN_FACE_DIM=%d (bbox=%s).",
                    idx, ABSTENTION_PREDICTION, cw, ch, MIN_FACE_DIM, bbox,
                )
                per_face_results.append({
                    "face_index": idx,
                    "face_confidence": round(conf, 4),
                    "bbox": [int(v) for v in bbox],
                    "padded_bbox": [int(px1), int(py1), int(px2), int(py2)],
                    "crop_size": [int(cw), int(ch)],
                    "prediction": ABSTENTION_PREDICTION,
                    "abstained": True,
                    "abstention_reason": ABSTENTION_REASON_LOW_RES,
                    "score": None,
                    "raw_logit": None,
                    "threshold": None,
                    "fft_energy_mean": None,
                    "vit_norm": None,
                    "is_calibrated": False,
                    "warnings": [
                        f"LOW_RES: Padded crop {cw}x{ch}px below MIN_FACE_DIM={MIN_FACE_DIM}px"
                    ],
                })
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
                "abstained": False,
                "abstention_reason": None,
                "score": round(pred_dict["score"], 4),
                "raw_logit": round(pred_dict["raw_logit"], 4),
                "threshold": pred_dict["threshold"],
                "fft_energy_mean": round(pred_dict["fft_energy_mean"], 6),
                "vit_norm": round(pred_dict["vit_norm"], 4),
                "is_calibrated": False,
            })

        classified_faces = [f for f in per_face_results if not f.get("abstained")]
        faces_analyzed = len(classified_faces)
        abstention_reasons = (
            {ABSTENTION_REASON_LOW_RES: abstained_low_res}
            if abstained_low_res > 0
            else {}
        )

        # ── 4. Aggregate results ───────────────────────────────────────────────
        if faces_analyzed == 0:
            if abstained_low_res > 0:
                annotated_b64 = self._annotate_image(img_bgr, per_face_results)
                return {
                    "status": "INSUFFICIENT_EVIDENCE",
                    "classification_status": "INSUFFICIENT_EVIDENCE",
                    "image_path": img_path_str,
                    "total_faces_detected": total_detected,
                    "detected_face_count": total_detected,
                    "faces_analyzed": 0,
                    "classified_face_count": 0,
                    "faces_skipped": skipped,
                    "abstained_face_count": abstained_low_res,
                    "abstention_reasons": abstention_reasons,
                    "overall_verdict": "INSUFFICIENT_EVIDENCE",
                    "prediction": "INDETERMINATE",
                    "deepfake_count": 0,
                    "real_count": 0,
                    "max_deepfake_score": 0.0,
                    "per_face_results": per_face_results,
                    "annotated_image_b64": annotated_b64,
                    "is_calibrated": False,
                    "message": (
                        f"Detected {total_detected} face(s), all below minimum padded crop "
                        f"dimension ({MIN_FACE_DIM}px); abstained from classification due to "
                        "insufficient resolution evidence."
                    ),
                    "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
                }
            return {
                "status": "NO_FACE_DETECTED",
                "classification_status": "NO_FACE_DETECTED",
                "image_path": img_path_str,
                "total_faces_detected": total_detected,
                "detected_face_count": total_detected,
                "faces_analyzed": 0,
                "classified_face_count": 0,
                "faces_skipped": skipped,
                "abstained_face_count": 0,
                "abstention_reasons": {},
                "overall_verdict": "INDETERMINATE",
                "prediction": "INDETERMINATE",
                "deepfake_count": 0,
                "real_count": 0,
                "max_deepfake_score": 0.0,
                "per_face_results": [],
                "annotated_image_b64": None,
                "message": (
                    f"Detected {total_detected} face(s) but all failed inference."
                ),
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        deepfake_faces = [f for f in classified_faces if f["prediction"] == "DEEPFAKE"]
        real_faces = [f for f in classified_faces if f["prediction"] == "REAL"]

        deepfake_count = len(deepfake_faces)
        real_count = len(real_faces)

        # Overall verdict: flag as DEEPFAKE if ANY classified face is deepfake
        if deepfake_count > 0:
            overall_verdict = "DEEPFAKE"
        else:
            overall_verdict = "REAL"

        max_deepfake_score = (
            max(f["score"] for f in deepfake_faces) if deepfake_faces else 0.0
        )
        classification_status = (
            "PARTIAL_ABSTENTION" if abstained_low_res > 0 else "CLASSIFIED"
        )

        # ── 5. Generate annotated image ────────────────────────────────────────
        annotated_b64 = self._annotate_image(img_bgr, per_face_results)

        result_dict = {
            "status": "SUCCESS",
            "classification_status": classification_status,
            "image_path": img_path_str,
            "total_faces_detected": total_detected,
            "detected_face_count": total_detected,
            "faces_analyzed": faces_analyzed,
            "classified_face_count": faces_analyzed,
            "faces_skipped": skipped,
            "abstained_face_count": abstained_low_res,
            "abstention_reasons": abstention_reasons,
            "overall_verdict": overall_verdict,
            "prediction": overall_verdict,
            "deepfake_count": deepfake_count,
            "real_count": real_count,
            "max_deepfake_score": round(max_deepfake_score, 4),
            "per_face_results": per_face_results,
            "annotated_image_b64": annotated_b64,
            "is_calibrated": False,
            "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
        }
        if abstained_low_res > 0:
            result_dict["message"] = (
                f"Classified {faces_analyzed} face(s); abstained on {abstained_low_res} "
                f"low-resolution face(s) below {MIN_FACE_DIM}px padded crop dimension."
            )
        return result_dict
