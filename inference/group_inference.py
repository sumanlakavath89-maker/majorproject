"""
=============================================================================
Phase 5: Multi-Face Group Photo Deepfake Detection Module
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Accept image files (.png, .jpg, .jpeg, .webp, .bmp), PIL Images, or BGR ndarrays.
2. Detect all faces in the image using OpenCV YuNet face detector.
3. Handle small, blurred, and undetected faces gracefully with quality diagnostics.
4. For each face:
   a. Crop with 25% margin padding, clamp to boundaries.
   b. Assess quality (Laplacian variance for blur, min dimension for resolution).
   c. Resize to 224x224 RGB via Lanczos interpolation.
   d. Extract 158-d Fourier RPS + 768-d ViT-Base/16 CLS token (926-d multimodal vector).
   e. Standardize via training scaler and classify independently using the existing MLP model.
5. Render visual bounding boxes on annotated output:
   - Green (BGR: 46, 204, 113 / #2ecc71) for REAL faces.
   - Red (BGR: 41, 41, 231 / #e74c3c) for DEEPFAKE faces.
   - Individual badge overlays with Face ID, verdict, confidence, and quality flags.
   - Professional forensic summary banner at top.
6. Preserve existing model checkpoints, single-face detection, and video inference pipelines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from inference.predictor import RESEARCH_PROTOTYPE_DISCLAIMER, DeepfakePredictor
from preprocessing.video_dataset import ensure_yunet_model

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Color definitions in BGR format for OpenCV rendering
COLOR_REAL_BGR = (46, 204, 113)      # #2ecc71 Emerald Green
COLOR_DEEPFAKE_BGR = (41, 41, 231)   # #e74c3c Vibrant Red
COLOR_WARNING_BGR = (243, 156, 18)   # #f39c12 Amber Warning
COLOR_TEXT_WHITE = (255, 255, 255)
COLOR_BANNER_BG = (28, 28, 30)       # Dark charcoal


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two boxes [x, y, w, h]."""
    xa1, ya1, wa, ha = box_a
    xb1, yb1, wb, hb = box_b
    xa2, ya2 = xa1 + wa, ya1 + ha
    xb2, yb2 = xb1 + wb, yb1 + hb

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, wa) * max(0, ha)
    area_b = max(0, wb) * max(0, hb)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _non_max_suppression_boxes(
    boxes: List[Tuple[int, int, int, int, float]], iou_thresh: float = 0.40
) -> List[int]:
    """
    Standard Non-Maximum Suppression for bounding boxes.
    Each box is (x, y, w, h, score). Returns indices of kept boxes.
    """
    if not boxes:
        return []

    # Sort boxes by descending score
    indices = list(range(len(boxes)))
    indices.sort(key=lambda i: boxes[i][4], reverse=True)

    keep = []
    while indices:
        current = indices.pop(0)
        keep.append(current)
        indices = [
            i for i in indices
            if _compute_iou(boxes[current][:4], boxes[i][:4]) < iou_thresh
        ]

    # Return keep sorted by original left-to-right order (x coordinate)
    keep.sort(key=lambda i: boxes[i][0])
    return keep


class GroupPhotoDeepfakeDetector:
    """
    Multi-face group photo deepfake detector.

    Parameters
    ----------
    predictor : DeepfakePredictor
        Initialized predictor with Phase 4 checkpoint and training-only scaler.
    models_dir : Path, optional
        Directory containing face_detection_yunet.onnx.
    min_face_confidence : float
        YuNet face detection confidence threshold (default: 0.55).
    margin_ratio : float
        Margin padding added to facial bounding boxes (default: 0.25).
    min_face_size : int
        Minimum face width/height in pixels for quality flagging (default: 32).
    blur_threshold : float
        Laplacian variance threshold for blur quality flagging (default: 50.0).
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        models_dir: Optional[Path] = None,
        min_face_confidence: float = 0.55,
        margin_ratio: float = 0.25,
        min_face_size: int = 32,
        blur_threshold: float = 50.0,
    ) -> None:
        self.predictor = predictor
        self.min_face_confidence = min_face_confidence
        self.margin_ratio = margin_ratio
        self.min_face_size = min_face_size
        self.blur_threshold = blur_threshold

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(models_dir)
        self.yunet_model_path = ensure_yunet_model(self.models_dir / "face_detection_yunet.onnx")

    def _load_image(
        self, image_input: Union[Path, str, Image.Image, np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
        """
        Validate and load input image into BGR numpy array.

        Returns
        -------
        img_bgr, filename_or_desc, error_msg
        """
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                return None, str(p), f"Image file not found: {p}"
            if p.stat().st_size == 0:
                return None, p.name, f"Zero-byte corrupted image file: {p.name}"

            try:
                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    with Image.open(p) as pil_raw:
                        img_bgr = cv2.cvtColor(np.array(pil_raw.convert("RGB")), cv2.COLOR_RGB2BGR)
                return img_bgr, p.name, None
            except Exception as err:
                return None, p.name, f"Unreadable image file: {err}"

        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0:
                return None, "numpy_array", "Empty numpy array provided."
            if image_input.ndim == 2:
                img_bgr = cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            elif image_input.shape[2] == 4:
                img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGBA2BGR)
            else:
                img_bgr = image_input.copy()
            return img_bgr, "in_memory_array", None

        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return img_bgr, "pil_image", None

        else:
            return None, "unsupported_type", f"Unsupported input type: {type(image_input)}"

    def detect_group_faces(
        self, img_bgr: np.ndarray, threshold_override: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect, crop, analyze, and classify all faces in a BGR image.

        Returns
        -------
        List[Dict[str, Any]]
            List of structured per-face detection records.
        """
        h_orig, w_orig = img_bgr.shape[:2]
        detector = cv2.FaceDetectorYN_create(
            str(self.yunet_model_path),
            "",
            (w_orig, h_orig),
            score_threshold=self.min_face_confidence,
        )
        _, raw_faces = detector.detect(img_bgr)

        # Fallback to lower threshold (0.40) if no faces found
        if (raw_faces is None or len(raw_faces) == 0) and self.min_face_confidence > 0.40:
            detector.setScoreThreshold(0.40)
            _, raw_faces = detector.detect(img_bgr)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        # Candidate boxes for NMS
        raw_box_tuples = [
            (int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1]))
            for f in raw_faces
        ]
        kept_indices = _non_max_suppression_boxes(raw_box_tuples, iou_thresh=0.40)

        # Sort remaining faces left-to-right for consistent numbering
        faces_to_process = [raw_faces[i] for i in kept_indices]
        faces_to_process.sort(key=lambda f: f[0])

        results = []
        eff_threshold = threshold_override if threshold_override is not None else self.predictor.threshold

        for idx, face_data in enumerate(faces_to_process, start=1):
            x, y, w, h = face_data[0:4].astype(int)
            conf = float(face_data[-1])

            warnings: List[str] = []

            # Resolution diagnostic
            if min(w, h) < self.min_face_size:
                warnings.append(
                    f"LOW_RESOLUTION_WARNING: Face crop size ({w}x{h}) is below {self.min_face_size}px; "
                    "high-frequency feature fidelity may be attenuated by upsampling."
                )

            # 25% margin expansion
            margin_x = int(w * self.margin_ratio)
            margin_y = int(h * self.margin_ratio)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w_orig, x + w + margin_x)
            y2 = min(h_orig, y + h + margin_y)

            crop_w = x2 - x1
            crop_h = y2 - y1

            if crop_w < 10 or crop_h < 10:
                continue

            crop_bgr = img_bgr[y1:y2, x1:x2]

            # Blur diagnostic via Laplacian variance
            gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            blur_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
            if blur_var < self.blur_threshold:
                warnings.append(
                    f"BLUR_WARNING: Laplacian variance ({blur_var:.1f}) is below {self.blur_threshold:.1f}; "
                    "optical or motion blur may obscure synthesis artifacts."
                )

            # Lanczos resize to 224x224 RGB
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb).resize((224, 224), Image.Resampling.LANCZOS)

            # Predict using existing multimodal pipeline
            orig_thresh = self.predictor.threshold
            if threshold_override is not None:
                self.predictor.threshold = threshold_override

            try:
                pred_res = self.predictor.predict_face_crop(pil_crop)
            finally:
                self.predictor.threshold = orig_thresh

            face_record: Dict[str, Any] = {
                "face_id": idx,
                "box": [int(x), int(y), int(w), int(h)],
                "expanded_box": [int(x1), int(y1), int(crop_w), int(crop_h)],
                "detection_confidence": round(conf, 4),
                "verdict": pred_res["prediction"],
                "score": round(pred_res["score"], 4),
                "confidence_percent": round(
                    (pred_res["score"] if pred_res["prediction"] == "DEEPFAKE" else 1.0 - pred_res["score"]) * 100.0,
                    1
                ),
                "raw_logit": round(pred_res["raw_logit"], 4),
                "threshold": round(float(eff_threshold), 4),
                "laplacian_blur_var": round(blur_var, 2),
                "warnings": warnings,
                "has_warnings": len(warnings) > 0,
                "diagnostics": {
                    "fft_energy_mean": round(float(pred_res["fft_energy_mean"]), 4),
                    "vit_norm": round(float(pred_res["vit_norm"]), 4),
                    "crop_width_px": int(crop_w),
                    "crop_height_px": int(crop_h),
                },
            }
            results.append(face_record)

        return results

    def annotate_image(
        self,
        img_bgr: np.ndarray,
        faces_results: List[Dict[str, Any]],
        show_banner: bool = True,
    ) -> np.ndarray:
        """
        Render visual bounding boxes and labels onto a copy of the image.

        Rules:
        - Green (BGR 46, 204, 113) for REAL faces.
        - Red (BGR 41, 41, 231) for DEEPFAKE faces.
        - Filled background label badge with Face ID, verdict, and confidence score.
        - Prominent top forensic summary banner.
        """
        annotated = img_bgr.copy()
        h_img, w_img = annotated.shape[:2]

        # Dynamic scaling based on image dimension
        diag = np.sqrt(w_img * w_img + h_img * h_img)
        line_thick = max(2, int(diag / 450))
        font_scale = max(0.45, diag / 1800)
        badge_pad = max(4, int(diag / 250))

        # 1. Annotate each face
        for face in faces_results:
            x, y, w, h = face["box"]
            verdict = face["verdict"]
            score = face["score"]
            face_id = face["face_id"]
            has_warn = face.get("has_warnings", False)

            # Choose color strictly: Green for REAL, Red for DEEPFAKE
            color = COLOR_DEEPFAKE_BGR if verdict == "DEEPFAKE" else COLOR_REAL_BGR

            # Draw outer bounding box
            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                color,
                thickness=line_thick,
                lineType=cv2.LINE_AA,
            )

            # Draw corner accents for high-tech forensic aesthetic
            corner_len = max(8, int(min(w, h) * 0.15))
            c_thick = line_thick + 1
            # Top-left
            cv2.line(annotated, (x, y), (x + corner_len, y), color, c_thick, cv2.LINE_AA)
            cv2.line(annotated, (x, y), (x, y + corner_len), color, c_thick, cv2.LINE_AA)
            # Top-right
            cv2.line(annotated, (x + w, y), (x + w - corner_len, y), color, c_thick, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y), (x + w, y + corner_len), color, c_thick, cv2.LINE_AA)
            # Bottom-left
            cv2.line(annotated, (x, y + h), (x + corner_len, y + h), color, c_thick, cv2.LINE_AA)
            cv2.line(annotated, (x, y + h), (x, y + h - corner_len), color, c_thick, cv2.LINE_AA)
            # Bottom-right
            cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), color, c_thick, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), color, c_thick, cv2.LINE_AA)

            # Label text
            conf_pct = face.get("confidence_percent", round(score * 100.0, 1))
            warn_tag = " !" if has_warn else ""
            label_text = f"#{face_id} {verdict} ({conf_pct:.1f}%){warn_tag}"

            font = cv2.FONT_HERSHEY_DUPLEX
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, 1)

            # Badge position (above box, or inside box if too close to top)
            badge_y2 = y - 4 if y - text_h - 10 > 35 else y + text_h + 10
            badge_y1 = badge_y2 - text_h - badge_pad * 2
            badge_x1 = max(0, x)
            badge_x2 = min(w_img, x + text_w + badge_pad * 2)

            # Badge background
            cv2.rectangle(
                annotated,
                (badge_x1, badge_y1),
                (badge_x2, badge_y2),
                color,
                thickness=-1,
            )
            # Badge text
            cv2.putText(
                annotated,
                label_text,
                (badge_x1 + badge_pad, badge_y2 - badge_pad - 1),
                font,
                font_scale,
                COLOR_TEXT_WHITE,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        # 2. Render top summary banner if enabled
        if show_banner:
            total_faces = len(faces_results)
            real_count = sum(1 for f in faces_results if f["verdict"] == "REAL")
            fake_count = sum(1 for f in faces_results if f["verdict"] == "DEEPFAKE")

            banner_h = max(38, int(h_img * 0.065))
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w_img, banner_h), COLOR_BANNER_BG, -1)
            cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)

            # Status pill color on left edge of banner
            status_color = COLOR_DEEPFAKE_BGR if fake_count > 0 else (
                COLOR_REAL_BGR if total_faces > 0 else (120, 120, 120)
            )
            cv2.rectangle(annotated, (0, 0), (max(6, int(w_img * 0.01)), banner_h), status_color, -1)

            if total_faces == 0:
                banner_text = "GROUP FORENSIC AUDIT: No faces detected with sufficient confidence"
            else:
                group_verdict_str = "DEEPFAKE DETECTED" if fake_count > 0 else "ALL FACES AUTHENTIC"
                banner_text = (
                    f"FORENSIC AUDIT: {total_faces} Face(s) | "
                    f"Authentic: {real_count} | Manipulated: {fake_count} | Verdict: {group_verdict_str}"
                )

            b_font_scale = max(0.42, min(0.75, (w_img / 1100.0) * 0.55))
            b_y = int(banner_h * 0.65)
            b_x = max(12, int(w_img * 0.02))

            cv2.putText(
                annotated,
                banner_text,
                (b_x, b_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                b_font_scale,
                COLOR_TEXT_WHITE,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        return annotated

    def detect_group(
        self,
        image_input: Union[Path, str, Image.Image, np.ndarray],
        threshold_override: Optional[float] = None,
        annotate: bool = True,
        output_annotated_path: Optional[Union[Path, str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute full end-to-end multi-face group photo deepfake detection.

        Parameters
        ----------
        image_input : Path, str, PIL Image, or numpy array
        threshold_override : float, optional
            Decision boundary override (defaults to predictor's threshold).
        annotate : bool
            Whether to render bounding boxes and generate annotated image.
        output_annotated_path : Path or str, optional
            Filepath to save the annotated output image.

        Returns
        -------
        Dict[str, Any]
            Structured detection results, per-face details, and group summary.
        """
        # 1. Validation and Loading
        img_bgr, filename_desc, err_msg = self._load_image(image_input)
        if err_msg is not None or img_bgr is None:
            return {
                "status": "ERROR",
                "error": err_msg,
                "image_name": filename_desc,
                "total_faces": 0,
                "real_count": 0,
                "deepfake_count": 0,
                "group_verdict": "INDETERMINATE",
                "faces": [],
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        h_orig, w_orig = img_bgr.shape[:2]

        # 2. Multi-face Detection and Classification
        faces_results = self.detect_group_faces(img_bgr, threshold_override=threshold_override)

        if not faces_results:
            return {
                "status": "NO_FACES_DETECTED",
                "image_name": filename_desc,
                "image_dimensions": [w_orig, h_orig],
                "total_faces": 0,
                "real_count": 0,
                "deepfake_count": 0,
                "group_verdict": "NO_FACES_DETECTED",
                "message": (
                    f"No facial regions detected with confidence >= {self.min_face_confidence}. "
                    "Ensure faces in the group photo are visible and reasonably lit."
                ),
                "faces": [],
                "annotated_saved_to": None,
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        # 3. Aggregate Group Summary
        total_faces = len(faces_results)
        real_count = sum(1 for f in faces_results if f["verdict"] == "REAL")
        fake_count = sum(1 for f in faces_results if f["verdict"] == "DEEPFAKE")

        group_verdict = "DEEPFAKE_PRESENT" if fake_count > 0 else "ALL_REAL"
        scores = [f["score"] for f in faces_results]
        max_score = max(scores) if scores else 0.0
        mean_score = float(np.mean(scores)) if scores else 0.0

        # 4. Annotation
        annotated_saved_to: Optional[str] = None
        annotated_bgr: Optional[np.ndarray] = None

        if annotate or output_annotated_path is not None:
            annotated_bgr = self.annotate_image(img_bgr, faces_results, show_banner=True)

            if output_annotated_path is not None:
                save_p = Path(output_annotated_path)
                save_p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_p), annotated_bgr)
                annotated_saved_to = str(save_p.resolve())

        eff_threshold = threshold_override if threshold_override is not None else self.predictor.threshold

        return {
            "status": "SUCCESS",
            "image_name": filename_desc,
            "image_dimensions": [w_orig, h_orig],
            "total_faces": total_faces,
            "real_count": real_count,
            "deepfake_count": fake_count,
            "group_verdict": group_verdict,
            "group_status_description": (
                f"{fake_count} manipulated face(s) detected out of {total_faces} analyzed"
                if fake_count > 0
                else f"All {total_faces} face(s) verified authentic"
            ),
            "max_deepfake_score": round(max_score, 4),
            "mean_deepfake_score": round(mean_score, 4),
            "decision_threshold": round(float(eff_threshold), 4),
            "faces": faces_results,
            "annotated_saved_to": annotated_saved_to,
            "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
        }

    def detect_group_photo(
        self,
        image_input: Union[Path, str, Image.Image, np.ndarray],
        threshold_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        API-friendly wrapper for group detection, returning base64-encoded annotated image
        and per-face thumbnail crops for web UI visualization.
        """
        import base64
        import io

        res = self.detect_group(image_input, threshold_override=threshold_override, annotate=True)
        if res.get("status") == "SUCCESS":
            img_bgr, _, _ = self._load_image(image_input)
            if img_bgr is not None:
                annotated = self.annotate_image(img_bgr, res["faces"], show_banner=True)
                # Encode annotated image to JPEG base64
                _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                res["annotated_base64"] = base64.b64encode(buf.tobytes()).decode("utf-8")

                # Generate crop thumbnail previews for each face
                for f in res["faces"]:
                    x, y, w, h = f["expanded_box"]
                    crop_bgr = img_bgr[y:y+h, x:x+w]
                    if crop_bgr.size > 0:
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        pil_c = Image.fromarray(crop_rgb).resize((120, 120), Image.Resampling.LANCZOS)
                        c_buf = io.BytesIO()
                        pil_c.save(c_buf, format="JPEG", quality=85)
                        f["thumbnail_base64"] = base64.b64encode(c_buf.getvalue()).decode("utf-8")
        return res
