"""
In-Memory Face Detection, Cropping, and FFT + ViT Feature Extraction for External Videos.

Matches the frozen project preprocessing protocol:
  - Up to 32 uniformly sampled frames per video (deduplicated for short clips)
  - YuNet face detection (`MIN_FACE_CONFIDENCE = 0.80`, `MARGIN_RATIO = 0.25`)
  - Lanczos resize to 224x224 RGB
  - 158-d FFT Radial Power Spectrum + 768-d ViT-B/16 [CLS] = 926-d feature vector
  - Records geometry (bbox_area, bbox_aspect) and per-video detection audit
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

EXT_EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXT_EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS
from independent_pair_evaluation.extract_frames_and_features import (
    FRAMES_PER_VIDEO,
    MARGIN_RATIO,
    MIN_CROP_DIM,
    MIN_FACE_CONFIDENCE,
    TARGET_SIZE,
)
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

logger = logging.getLogger("ExternalFeatureExtraction")


def sample_and_detect_video_faces(
    video_path: Path,
    detector: cv2.FaceDetectorYN,
    num_frames: int = FRAMES_PER_VIDEO,
) -> Tuple[List[Dict], List[Dict], int]:
    """
    Uniformly sample up to `num_frames` unique frames and detect the highest-confidence face.

    Returns
    -------
    (successes, failures, frames_attempted)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [{"video_path": str(video_path), "frame_index": -1, "reason": "video_open_failed"}], 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or frame_width <= 0 or frame_height <= 0:
        cap.release()
        return [], [{"video_path": str(video_path), "frame_index": -1, "reason": "invalid_video_metadata"}], 0

    detector.setInputSize((frame_width, frame_height))
    start_frame = max(0, int(total_frames * 0.05))
    end_frame = max(start_frame, min(total_frames - 1, int(total_frames * 0.95)))
    raw_indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)
    # Deduplicate while preserving order for short clips
    candidate_indices = list(dict.fromkeys(int(i) for i in raw_indices))

    successes: List[Dict] = []
    failures: List[Dict] = []

    for idx_int in candidate_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_int)
        ret, frame = cap.read()
        if not ret or frame is None:
            failures.append({"video_path": str(video_path), "frame_index": idx_int, "reason": "frame_read_failed"})
            continue

        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            failures.append({"video_path": str(video_path), "frame_index": idx_int, "reason": "no_face_detected"})
            continue

        valid_faces = [f for f in faces if float(f[-1]) >= MIN_FACE_CONFIDENCE]
        if not valid_faces:
            max_conf = float(max(f[-1] for f in faces))
            failures.append({
                "video_path": str(video_path),
                "frame_index": idx_int,
                "reason": f"below_conf_threshold(max={max_conf:.4f})",
            })
            continue

        best_face = max(valid_faces, key=lambda f: float(f[-1]))
        x, y, w, h = [int(round(v)) for v in best_face[:4]]
        conf = float(best_face[-1])

        mx = int(w * MARGIN_RATIO)
        my = int(h * MARGIN_RATIO)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(frame_width, x + w + mx)
        y2 = min(frame_height, y + h + my)

        if (x2 - x1) < MIN_CROP_DIM or (y2 - y1) < MIN_CROP_DIM:
            failures.append({"video_path": str(video_path), "frame_index": idx_int, "reason": "crop_too_small"})
            continue

        crop_bgr = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb).resize(TARGET_SIZE, Image.Resampling.LANCZOS)

        successes.append({
            "frame_index": idx_int,
            "pil_crop": pil_crop,
            "face_confidence": conf,
            "bbox_w": float(w),
            "bbox_h": float(h),
            "bbox_area": float(max(w, 1) * max(h, 1)),
            "bbox_aspect": float(w / max(h, 1)),
        })

    cap.release()
    return successes, failures, len(candidate_indices)


def extract_external_dataset_features(
    manifest_df: pd.DataFrame,
    output_dir: Optional[Path] = None,
    num_frames: int = FRAMES_PER_VIDEO,
    force_recompute: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract 926-d FFT+ViT features and geometry for all videos in `manifest_df`.

    Returns
    -------
    (frames_df, X_raw, geom_raw, detection_audit_df)
    """
    out_dir = Path(output_dir) if output_dir else EXT_EVAL_DIR
    feat_dir = out_dir / "features"
    res_dir = out_dir / "results"
    feat_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    cache_npz = feat_dir / "external_features.npz"
    cache_frames = feat_dir / "external_frames.csv"
    cache_audit = res_dir / "detection_audit.csv"

    if not force_recompute and cache_npz.exists() and cache_frames.exists() and cache_audit.exists():
        logger.info("Loading cached external features from %s", cache_npz)
        data = np.load(cache_npz, allow_pickle=False)
        return pd.read_csv(cache_frames), data["X"], data["geom_raw"], pd.read_csv(cache_audit)

    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), MIN_FACE_CONFIDENCE, 0.3, 5000)
    vit = ViTFeatureExtractor(device="cpu")

    frame_rows: List[Dict] = []
    audit_rows: List[Dict] = []
    fft_list: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    for _, row in manifest_df.iterrows():
        vpath = Path(row["video_path"])
        succ, fails, attempted = sample_and_detect_video_faces(vpath, detector, num_frames=num_frames)
        det_rate = (len(succ) / attempted) if attempted > 0 else 0.0
        audit_rows.append({
            "dataset_name": row["dataset_name"],
            "subset_split": row["subset_split"],
            "video_id": row["video_id"],
            "label_int": int(row["label_int"]),
            "perturbation_tag": row["perturbation_tag"],
            "frames_attempted": attempted,
            "frames_detected": len(succ),
            "frames_failed": len(fails),
            "detection_rate": round(det_rate, 4),
            "failure_reasons": ";".join(sorted({f["reason"] for f in fails})) if fails else "",
        })

        for item in succ:
            pil_crop = item["pil_crop"]
            gray = np.asarray(pil_crop.convert("L"), dtype=np.float64) / 255.0
            fft_shifted = compute_2d_fft(gray)
            rps = compute_radial_power_spectrum(fft_shifted, num_bins=FFT_BINS)
            if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
                raise RuntimeError(f"Fourier feature extraction failed: {rps.error}")
            fft_list.append(rps.log_power.astype(np.float32))
            vit_tensors.append(vit.preprocess_image(pil_crop))

            frame_rows.append({
                "dataset_name": row["dataset_name"],
                "subset_split": row["subset_split"],
                "video_id": row["video_id"],
                "pair_or_subject_id": row["pair_or_subject_id"],
                "label_int": int(row["label_int"]),
                "class_label": row["class_label"],
                "manipulation_type": row["manipulation_type"],
                "perturbation_tag": row["perturbation_tag"],
                "frame_index": int(item["frame_index"]),
                "face_confidence": float(item["face_confidence"]),
                "bbox_area": float(item["bbox_area"]),
                "bbox_aspect": float(item["bbox_aspect"]),
            })

    frames_df = pd.DataFrame(frame_rows)
    audit_df = pd.DataFrame(audit_rows)

    if len(frames_df) == 0:
        X_raw = np.zeros((0, 926), dtype=np.float32)
        geom_raw = np.zeros((0, 2), dtype=np.float32)
    else:
        X_fft = np.vstack(fft_list).astype(np.float32)
        vit_embs: List[np.ndarray] = []
        batch_size = 64
        with torch.no_grad():
            for start in range(0, len(vit_tensors), batch_size):
                batch = torch.stack(vit_tensors[start : start + batch_size]).to(vit.device)
                cls_tokens, _ = vit.extract_from_tensor(batch)
                vit_embs.append(cls_tokens.cpu().numpy().astype(np.float32))
        X_vit = np.vstack(vit_embs).astype(np.float32)
        X_raw = np.hstack([X_fft, X_vit]).astype(np.float32)
        if X_raw.shape[1] != 926:
            raise ValueError(f"Expected 926-d FFT+ViT feature vector, got {X_raw.shape[1]}.")
        geom_raw = frames_df[["bbox_area", "bbox_aspect"]].to_numpy(dtype=np.float32)

    np.savez_compressed(cache_npz, X=X_raw, geom_raw=geom_raw)
    frames_df.to_csv(cache_frames, index=False)
    audit_df.to_csv(cache_audit, index=False)
    return frames_df, X_raw, geom_raw, audit_df
