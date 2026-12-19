"""
=============================================================================
Phase 5: Video Deepfake Inference & Temporal Aggregation Module
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Accept MP4, AVI, MOV, or MKV video files.
2. Sample frames at uniform temporal intervals between 5% and 95% of duration.
3. Detect facial regions in sampled frames using OpenCV's YuNet detector with 25% margin padding.
4. Preprocess each valid face crop to 224x224 RGB via Lanczos resampling.
5. Extract 158-d FFT Radial Power Spectrum and 768-d ViT CLS spatial embedding (926-d total).
6. Perform inference on each frame using the Phase 4 best checkpoint and training scaler.
7. Aggregate frame-level predictions into a video-level forensic verdict using
   both mean score and majority voting.
8. Handle unreadable files, corrupt frames, and videos with no detected faces gracefully.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from inference.predictor import (
    EXPERIMENTAL_MILD_DISCLAIMER,
    RESEARCH_PROTOTYPE_DISCLAIMER,
    DeepfakePredictor,
)
from preprocessing.video_dataset import ensure_yunet_model

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoDeepfakeDetector:
    """
    End-to-end video deepfake detector with frame-level analysis and temporal aggregation.

    Parameters
    ----------
    predictor : DeepfakePredictor
        Initialized predictor with verified checkpoint and scaler.
    models_dir : Path, optional
        Directory containing face_detection_yunet.onnx.
    num_frames : int
        Number of frames to sample uniformly across video (default: 8).
    min_face_confidence : float
        Face detector confidence threshold (default: 0.75).
    margin_ratio : float
        Bounding box margin padding (default: 0.25).
    threshold : float
        Classification threshold for deepfake verdict (default: 0.50).
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        models_dir: Optional[Path] = None,
        num_frames: int = 8,
        min_face_confidence: float = 0.75,
        margin_ratio: float = 0.25,
        threshold: float = 0.50,
    ) -> None:
        self.predictor = predictor
        self.num_frames = num_frames
        self.min_face_confidence = min_face_confidence
        self.margin_ratio = margin_ratio
        self.threshold = threshold

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(models_dir)
        self.yunet_model_path = ensure_yunet_model(self.models_dir / "face_detection_yunet.onnx")

    def _extract_and_crop_faces(
        self,
        cap: cv2.VideoCapture,
        candidate_indices: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> List[Dict]:
        """
        Sample video frames, detect faces with YuNet, and crop standard 224x224 RGB faces.
        """
        detector = cv2.FaceDetectorYN_create(
            str(self.yunet_model_path),
            "",
            (frame_width, frame_height),
            score_threshold=self.min_face_confidence,
        )

        extracted_frames = []
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for idx in candidate_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            _, faces = detector.detect(frame)

            # Local search +/- 4 frames if face missed on exact index
            if faces is None or len(faces) == 0:
                for offset in (4, -4, 8, -8):
                    adj = int(idx + offset)
                    if 0 <= adj < total_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, adj)
                        ret_adj, frame_adj = cap.read()
                        if ret_adj and frame_adj is not None:
                            _, faces = detector.detect(frame_adj)
                            if faces is not None and len(faces) > 0:
                                frame = frame_adj
                                idx = adj
                                break

            if faces is None or len(faces) == 0:
                continue

            # Select largest face by bounding box area
            best_face = max(faces, key=lambda f: f[2] * f[3])
            conf = float(best_face[-1])
            x, y, w, h = best_face[0:4].astype(int)

            # 25% margin padding
            margin_x = int(w * self.margin_ratio)
            margin_y = int(h * self.margin_ratio)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(frame_width, x + w + margin_x)
            y2 = min(frame_height, y + h + margin_y)

            crop_bgr = frame[y1:y2, x1:x2]
            if crop_bgr.size == 0 or crop_bgr.shape[0] < 24 or crop_bgr.shape[1] < 24:
                continue

            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb).resize((224, 224), Image.Resampling.LANCZOS)

            extracted_frames.append({
                "frame_index": int(idx),
                "timestamp_sec": float(idx / fps),
                "face_confidence": conf,
                "bbox": [int(x), int(y), int(w), int(h)],
                "pil_crop": pil_crop,
            })

        return extracted_frames

    def detect_video(
        self,
        video_path: Union[Path, str],
        num_frames: Optional[int] = None,
        include_thumbnails: bool = False,
    ) -> Dict:
        """
        Analyze video for deepfake manipulation across sampled frames.

        Parameters
        ----------
        video_path : Path or str
            Path to video file (.mp4, .avi, etc.).
        num_frames : int, optional
            Number of candidate frames to sample (defaults to self.num_frames).
        include_thumbnails : bool, optional
            Whether to attach base64 JPEG thumbnail to each frame result.

        Returns
        -------
        dict
            Video-level forensic verdict, mean score, vote ratio, and per-frame analysis.
        """
        video_path = Path(video_path)
        k_frames = num_frames if num_frames is not None else self.num_frames

        # 1. File validation
        if not video_path.exists():
            return {
                "status": "ERROR",
                "error": f"Video file not found: {video_path}",
                "prediction": "INDETERMINATE",
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        if video_path.stat().st_size == 0:
            return {
                "status": "ERROR",
                "error": f"Zero-byte video file: {video_path.name}",
                "prediction": "INDETERMINATE",
                "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
            }

        disclaimer = (
            EXPERIMENTAL_MILD_DISCLAIMER
            if getattr(self.predictor, "model_mode", "legacy") == "mild_70_30"
            else RESEARCH_PROTOTYPE_DISCLAIMER
        )

        # 2. Open video stream
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "status": "ERROR",
                "error": f"OpenCV failed to open video stream: {video_path.name}",
                "prediction": "INDETERMINATE",
                "disclaimer": disclaimer,
            }

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = float(total_frames / fps) if fps > 0 else 0.0

        if total_frames <= 0 or width <= 0 or height <= 0:
            cap.release()
            return {
                "status": "ERROR",
                "error": f"Invalid video dimensions or zero frames ({width}x{height}, {total_frames} frames)",
                "prediction": "INDETERMINATE",
                "disclaimer": disclaimer,
            }

        # 3. Sample frames uniformly between 5% and 95% of duration (deduplicated for short clips)
        start_frame = max(1, int(total_frames * 0.05))
        end_frame = min(total_frames - 2, int(total_frames * 0.95))
        if start_frame >= end_frame:
            candidate_indices = np.array([total_frames // 2], dtype=int)
        else:
            raw_indices = np.linspace(start_frame, end_frame, k_frames, dtype=int)
            candidate_indices = np.unique(raw_indices)

        # 4. Extract face crops from sampled frames
        face_records = self._extract_and_crop_faces(cap, candidate_indices, width, height)
        cap.release()

        # 5. Handle videos where no faces were detected
        if not face_records:
            return {
                "status": "NO_FACE_DETECTED",
                "video_path": str(video_path),
                "prediction": "INDETERMINATE",
                "video_duration_sec": duration_sec,
                "total_video_frames": total_frames,
                "frames_sampled": len(candidate_indices),
                "frames_with_faces": 0,
                "message": (
                    f"No facial regions detected with confidence >= {self.min_face_confidence} "
                    f"across {len(candidate_indices)} sampled frames."
                ),
                "disclaimer": disclaimer,
            }

        # 6. Run Multimodal Inference per Frame
        per_frame_results = []
        scores = []
        predictions = []

        for item in face_records:
            pred_dict = self.predictor.predict_face_crop(item["pil_crop"])
            score = pred_dict["score"]
            pred = pred_dict["prediction"]

            scores.append(score)
            predictions.append(pred)

            frame_entry = {
                "frame_index": item["frame_index"],
                "timestamp_sec": round(item["timestamp_sec"], 2),
                "face_confidence": round(item["face_confidence"], 4),
                "bbox": [int(b) for b in item["bbox"]],
                "raw_logit": round(pred_dict["raw_logit"], 4),
                "score": round(score, 4),
                "prediction": pred,
            }
            if include_thumbnails:
                try:
                    import io
                    import base64
                    buf = io.BytesIO()
                    thumb = item["pil_crop"].resize((112, 112), Image.Resampling.LANCZOS)
                    thumb.save(buf, format="JPEG", quality=80)
                    frame_entry["thumbnail"] = base64.b64encode(buf.getvalue()).decode("utf-8")
                except Exception:
                    frame_entry["thumbnail"] = None

            per_frame_results.append(frame_entry)

        # 7. Temporal Aggregation Logic
        # - Mean probability: average uncalibrated anomaly score across valid face frames
        # - Vote ratio: proportion of analyzed frames classified as DEEPFAKE
        mean_score = float(np.mean(scores))
        vote_count = sum(1 for p in predictions if p == "DEEPFAKE")
        vote_ratio = float(vote_count / len(predictions))
        max_score = float(np.max(scores))

        # Overall verdict: Deepfake if either mean score >= threshold OR majority vote >= 50%
        final_prediction = "DEEPFAKE" if (mean_score >= self.threshold or vote_ratio >= 0.5) else "REAL"

        return {
            "status": "SUCCESS",
            "video_path": str(video_path),
            "video_filename": video_path.name,
            "prediction": final_prediction,
            "mean_score": round(mean_score, 4),
            "vote_ratio": round(vote_ratio, 4),
            "max_score": round(max_score, 4),
            "threshold": float(self.threshold),
            "aggregation_method": "mean_score_and_majority_vote",
            "temporal_statistics": {
                "total_video_frames": total_frames,
                "frames_sampled": len(candidate_indices),
                "frames_with_faces": len(face_records),
                "frames_deepfake": vote_count,
                "frames_real": len(predictions) - vote_count,
                "duration_seconds": round(duration_sec, 2),
                "fps": round(fps, 2),
                "resolution": [width, height],
            },
            "per_frame_results": per_frame_results,
            "is_calibrated": False,
            "disclaimer": disclaimer,
        }
