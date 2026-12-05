"""
Isolated 32-Frame Extraction and Dual-Domain Feature Pipeline
for the 5-Fold Leave-One-Pair-Out (LOPO) Independent Evaluation.

Guarantees:
1. Never reads or overwrites dataset/raw/, dataset/processed/, dataset/manifest.*,
   outputs/fourier/, or outputs/vit/.
2. Samples 32 evenly spaced frames per video (5% to 95%) matching video_dataset.py.
3. Disables adjacent-frame substitution: any frame where capture/YuNet>=0.80/size>=30
   fails is logged in extraction_audit.json and omitted rather than replaced.
4. Extracts 158-bin Fourier Radial Power Spectrum and 768-d ViT-B/16 [CLS] features.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fourier.fft_analysis import compute_2d_fft, load_image_as_grayscale
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS, VIT_EMBEDDING_DIM
from preprocessing.video_dataset import ensure_yunet_model, scan_source_videos
from vit.vit_extractor import ViTFeatureExtractor

logger = logging.getLogger("LOPOExtraction")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

FRAMES_PER_VIDEO = 32
MARGIN_RATIO = 0.25
MIN_FACE_CONFIDENCE = 0.80
MIN_CROP_DIM = 30
TARGET_SIZE = (224, 224)


def extract_strict_frames_from_video(
    video_path: Path,
    detector: cv2.FaceDetectorYN,
    num_frames: int = FRAMES_PER_VIDEO,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Extract `num_frames` uniformly spaced frames strictly at their target indices.
    Never substitutes adjacent frames upon failure; returns (successes, failures).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [{"video_path": str(video_path), "frame_index": -1, "reason": "video_open_failed"}]

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detector.setInputSize((frame_width, frame_height))

    start_frame = max(1, int(total_frames * 0.05))
    end_frame = min(total_frames - 2, int(total_frames * 0.95))
    candidate_indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)

    successes: List[Dict] = []
    failures: List[Dict] = []

    for target_idx in candidate_indices:
        idx_int = int(target_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_int)
        ret, frame = cap.read()
        if not ret or frame is None:
            failures.append({
                "video_path": str(video_path),
                "frame_index": idx_int,
                "reason": "frame_read_failed",
            })
            continue

        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            failures.append({
                "video_path": str(video_path),
                "frame_index": idx_int,
                "reason": "no_face_detected",
            })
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

        best_face = max(valid_faces, key=lambda f: float(f[2]) * float(f[3]))
        conf = float(best_face[-1])
        x, y, w, h = best_face[0:4].astype(int)

        margin_x = int(w * MARGIN_RATIO)
        margin_y = int(h * MARGIN_RATIO)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(frame_width, x + w + margin_x)
        y2 = min(frame_height, y + h + margin_y)

        crop_bgr = frame[y1:y2, x1:x2]
        if crop_bgr.size == 0 or crop_bgr.shape[0] < MIN_CROP_DIM or crop_bgr.shape[1] < MIN_CROP_DIM:
            failures.append({
                "video_path": str(video_path),
                "frame_index": idx_int,
                "reason": f"crop_too_small({crop_bgr.shape[1]}x{crop_bgr.shape[0]})",
            })
            continue

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb)
        proc_img = pil_crop.resize(TARGET_SIZE, Image.Resampling.LANCZOS)

        successes.append({
            "frame_index": idx_int,
            "pil_proc": proc_img,
            "face_confidence": conf,
            "bbox": (int(x), int(y), int(w), int(h)),
        })

    cap.release()
    return successes, failures


def run_extraction_and_features() -> Dict:
    """Run strict frame extraction and dual-domain feature extraction into isolated folders."""
    source_dir = PROJECT_ROOT / "dataset" / "source"
    models_dir = PROJECT_ROOT / "models"
    faces_dir = EVAL_DIR / "extracted_faces"
    features_dir = EVAL_DIR / "features"
    manifest_csv = EVAL_DIR / "frame_manifest.csv"
    audit_json = EVAL_DIR / "extraction_audit.json"
    matrix_npz = features_dir / "feature_matrix.npz"

    faces_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    model_path = ensure_yunet_model(models_dir / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN_create(str(model_path), "", (320, 320), score_threshold=MIN_FACE_CONFIDENCE)
    pairs = scan_source_videos(source_dir)

    records: List[Dict] = []
    all_failures: List[Dict] = []
    per_video_summary: List[Dict] = []

    logger.info("Extracting %d strict evenly spaced frames/video across %d FF++ c23 pairs...",
                FRAMES_PER_VIDEO, len(pairs))

    for pair_id in sorted(pairs.keys()):
        pair_data = pairs[pair_id]
        for class_label, manip_type, vids in [
            ("real", "original", pair_data["originals"]),
            ("deepfake", "Deepfakes", pair_data["deepfakes"]),
        ]:
            for vid_path in sorted(vids):
                vid_id = vid_path.stem
                prefix = "ff_real" if class_label == "real" else "ff_df"
                succ, fail = extract_strict_frames_from_video(vid_path, detector, FRAMES_PER_VIDEO)

                per_video_summary.append({
                    "pair_id": pair_id,
                    "source_video_id": vid_id,
                    "class_label": class_label,
                    "requested_frames": FRAMES_PER_VIDEO,
                    "extracted_frames": len(succ),
                    "failed_frames": len(fail),
                })

                for f_item in fail:
                    f_item["pair_id"] = pair_id
                    f_item["source_video_id"] = vid_id
                    f_item["class_label"] = class_label
                    all_failures.append(f_item)

                out_sub = faces_dir / pair_id / class_label
                out_sub.mkdir(parents=True, exist_ok=True)

                for item in succ:
                    frame_idx = item["frame_index"]
                    stem = f"{prefix}_{vid_id}_f{frame_idx:04d}"
                    out_path = out_sub / f"{stem}.png"
                    item["pil_proc"].save(out_path)
                    bx, by, bw, bh = item["bbox"]
                    records.append({
                        "stem": stem,
                        "image_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "class_label": class_label,
                        "true_label": 1 if class_label == "deepfake" else 0,
                        "source_video_id": str(vid_id),
                        "pair_id": str(pair_id),
                        "manipulation_type": manip_type,
                        "frame_index": int(frame_idx),
                        "face_confidence": float(item["face_confidence"]),
                        "bbox_x": int(bx),
                        "bbox_y": int(by),
                        "bbox_w": int(bw),
                        "bbox_h": int(bh),
                    })

    # Write frame_manifest.csv
    fieldnames = list(records[0].keys()) if records else []
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    audit_payload = {
        "frames_per_video_requested": FRAMES_PER_VIDEO,
        "total_videos": len(per_video_summary),
        "total_requested_frames": len(per_video_summary) * FRAMES_PER_VIDEO,
        "total_extracted_frames": len(records),
        "total_failed_frames": len(all_failures),
        "adjacent_offset_substitution_used": False,
        "yunet_score_threshold": MIN_FACE_CONFIDENCE,
        "margin_ratio": MARGIN_RATIO,
        "min_crop_dim": MIN_CROP_DIM,
        "target_size": list(TARGET_SIZE),
        "failures": all_failures,
        "per_video_summary": per_video_summary,
    }
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    logger.info("Extraction complete: %d/%d frames saved (%d failures).",
                len(records), len(per_video_summary) * FRAMES_PER_VIDEO, len(all_failures))

    # Extract 158-d FFT RPS and 768-d ViT-B/16 [CLS] features
    logger.info("Extracting 158-d FFT Radial Power Spectrum and 768-d ViT-B/16 [CLS] features...")
    vit = ViTFeatureExtractor(model_name="vit_b_16", pretrained=True, device="cpu")

    fft_list: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    for r in records:
        img_path = PROJECT_ROOT / r["image_path"]
        gray_arr, err = load_image_as_grayscale(img_path)
        if err or gray_arr is None:
            raise RuntimeError(f"FFT grayscale load failed for {img_path}: {err}")
        fft_shifted = compute_2d_fft(gray_arr)
        rps = compute_radial_power_spectrum(fft_shifted, num_bins=FFT_BINS)
        if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
            raise RuntimeError(f"RPS failed for {img_path}: {rps.error}")
        fft_list.append(rps.log_power.astype(np.float32))
        vit_tensors.append(vit.preprocess_image(img_path))

    fft_arr = np.stack(fft_list, axis=0).astype(np.float32)

    vit_cls_chunks: List[np.ndarray] = []
    batch_size = 32
    for start in range(0, len(vit_tensors), batch_size):
        batch = torch.stack(vit_tensors[start:start + batch_size], dim=0)
        cls_tokens, _ = vit.extract_from_tensor(batch)
        vit_cls_chunks.append(cls_tokens.cpu().numpy().astype(np.float32))
    vit_arr = np.concatenate(vit_cls_chunks, axis=0).astype(np.float32)

    if fft_arr.shape[1] != FFT_BINS or vit_arr.shape[1] != VIT_EMBEDDING_DIM:
        raise RuntimeError(f"Feature shape mismatch: fft={fft_arr.shape}, vit={vit_arr.shape}")

    X = np.concatenate([fft_arr, vit_arr], axis=1).astype(np.float32)
    y = np.array([r["true_label"] for r in records], dtype=np.int64)
    stems = np.array([r["stem"] for r in records])
    pair_ids = np.array([r["pair_id"] for r in records])
    source_video_ids = np.array([r["source_video_id"] for r in records])

    np.savez_compressed(
        matrix_npz,
        X=X,
        y=y,
        stems=stems,
        pair_ids=pair_ids,
        source_video_ids=source_video_ids,
    )

    logger.info("Saved feature matrix %s with shape X=%s, y=%s", matrix_npz.name, X.shape, y.shape)
    return {
        "extraction": audit_payload,
        "feature_matrix_path": str(matrix_npz),
        "feature_shape": list(X.shape),
    }


if __name__ == "__main__":
    run_extraction_and_features()
