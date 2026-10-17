"""
=============================================================================
FaceForensics++ Video Face Extraction & Identity-Safe Split Pipeline
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module implements the authorized FaceForensics++ video processing pipeline:
  1. Inspects downloaded original and Deepfakes manipulated videos (c23 quality).
  2. Verifies pairing between original source videos and manipulated counterparts.
  3. Partitions videos strictly by PAIR IDENTITY before extracting frames,
     ensuring ZERO data leakage across train, val, and test splits.
  4. Extracts representative video frames and detects/crops facial regions
     using OpenCV's high-accuracy YuNet face detector.
  5. Rejects frames without usable faces (score < 0.8).
  6. Standardizes face crops to 224x224 RGB PNGs via Lanczos resampling.
  7. Generates a comprehensive dataset manifest (CSV and JSON).
"""

from __future__ import annotations

import csv
import json
import logging
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)

YUNET_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


@dataclass
class FaceCropRecord:
    """Metadata record for an extracted face frame."""
    stem: str
    image_path: str
    raw_path: str
    class_label: str             # 'real' or 'deepfake'
    source_video_id: str         # e.g., '585' or '585_599'
    pair_id: str                 # e.g., '585_599'
    manipulation_type: str       # 'original' or 'Deepfakes'
    frame_index: int
    split: str                   # 'train', 'val', 'test'
    face_confidence: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int


def ensure_yunet_model(model_path: Path) -> Path:
    """Ensure YuNet ONNX face detection weights exist locally, downloading if necessary."""
    model_path = Path(model_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading YuNet face detector weights to {model_path}...")
        urllib.request.urlretrieve(YUNET_MODEL_URL, str(model_path))
        print("YuNet weights successfully downloaded.")
    return model_path


def scan_source_videos(source_dir: Path) -> Dict[str, Dict[str, List[Path]]]:
    """
    Scan dataset/source/ for original and Deepfakes c23 MP4 videos and group by pair ID.

    Parameters
    ----------
    source_dir : Path
        Root directory containing original_sequences/ and manipulated_sequences/.

    Returns
    -------
    dict
        Dictionary mapping pair_id -> {'originals': [Path, ...], 'deepfakes': [Path, ...]}
    """
    orig_dir = source_dir / "original_sequences" / "youtube" / "c23" / "videos"
    df_dir = source_dir / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"

    if not orig_dir.exists() or not df_dir.exists():
        raise FileNotFoundError(
            f"Source directories not found. Expected:\n  {orig_dir}\n  {df_dir}"
        )

    orig_videos = {p.stem: p for p in sorted(orig_dir.glob("*.mp4"))}
    df_videos = sorted(df_dir.glob("*.mp4"))

    # Group into pairs
    pairs: Dict[str, Dict[str, List[Path]]] = {}

    for df_path in df_videos:
        parts = df_path.stem.split("_")
        if len(parts) != 2:
            continue
        s1, s2 = parts[0], parts[1]
        pair_key = f"{min(s1, s2)}_{max(s1, s2)}"

        if pair_key not in pairs:
            pairs[pair_key] = {"originals": [], "deepfakes": []}

        pairs[pair_key]["deepfakes"].append(df_path)

        # Match original videos
        for s in (s1, s2):
            if s in orig_videos and orig_videos[s] not in pairs[pair_key]["originals"]:
                pairs[pair_key]["originals"].append(orig_videos[s])

    return pairs


def split_video_pairs(
    pairs: Dict[str, Dict[str, List[Path]]],
    train_count: int = 3,
    val_count: int = 1,
    test_count: int = 1,
) -> Dict[str, str]:
    """
    Assign whole video pairs to train, val, and test splits.
    Guarantees that original videos and their manipulated counterparts never cross splits.

    Returns
    -------
    dict
        Mapping pair_id -> split name ('train', 'val', 'test')
    """
    sorted_pair_keys = sorted(pairs.keys())
    total_pairs = len(sorted_pair_keys)

    if total_pairs < (train_count + val_count + test_count):
        raise ValueError(
            f"Not enough pairs ({total_pairs}) for requested split "
            f"({train_count} train, {val_count} val, {test_count} test)."
        )

    split_map: Dict[str, str] = {}
    for i, pair_key in enumerate(sorted_pair_keys):
        if i < train_count:
            split_map[pair_key] = "train"
        elif i < train_count + val_count:
            split_map[pair_key] = "val"
        else:
            split_map[pair_key] = "test"

    return split_map


def extract_faces_from_video(
    video_path: Path,
    detector: cv2.FaceDetectorYN,
    num_frames: int = 8,
    margin_ratio: float = 0.25,
    min_confidence: float = 0.80,
) -> List[Tuple[int, Image.Image, float, Tuple[int, int, int, int]]]:
    """
    Extract faces from a single video across evenly spaced frames.

    Returns
    -------
    list
        List of (frame_idx, cropped_pil_image, confidence, (x, y, w, h))
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector.setInputSize((frame_width, frame_height))

    # Sample uniformly between 5% and 95% of video
    start_frame = max(1, int(total_frames * 0.05))
    end_frame = min(total_frames - 2, int(total_frames * 0.95))
    candidate_indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)

    extracted = []

    for target_idx in candidate_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            # Check adjacent frame +/- 3
            found = False
            for offset in (3, -3, 6, -6):
                adj_idx = int(target_idx + offset)
                if 0 <= adj_idx < total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, adj_idx)
                    ret_adj, frame_adj = cap.read()
                    if ret_adj and frame_adj is not None:
                        _, faces = detector.detect(frame_adj)
                        if faces is not None and len(faces) > 0:
                            frame = frame_adj
                            target_idx = adj_idx
                            found = True
                            break
            if not found or faces is None or len(faces) == 0:
                continue

        # Filter faces by confidence
        valid_faces = [f for f in faces if f[-1] >= min_confidence]
        if not valid_faces:
            continue

        # Choose the largest face by bounding box area
        best_face = max(valid_faces, key=lambda f: f[2] * f[3])
        conf = float(best_face[-1])
        x, y, w, h = best_face[0:4].astype(int)

        # Apply margin padding
        margin_x = int(w * margin_ratio)
        margin_y = int(h * margin_ratio)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(frame_width, x + w + margin_x)
        y2 = min(frame_height, y + h + margin_y)

        face_crop_bgr = frame[y1:y2, x1:x2]
        if face_crop_bgr.size == 0 or face_crop_bgr.shape[0] < 30 or face_crop_bgr.shape[1] < 30:
            continue

        face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(face_crop_rgb)

        extracted.append((int(target_idx), pil_img, conf, (x, y, w, h)))

    cap.release()
    return extracted


def build_face_dataset_pipeline(
    source_dir: Path,
    raw_dir: Path,
    processed_dir: Path,
    models_dir: Path,
    manifest_csv: Path,
    manifest_json: Path,
    frames_per_video: int = 8,
    target_size: Tuple[int, int] = (224, 224),
    train_count: int = 3,
    val_count: int = 1,
    test_count: int = 1,
    verbose: bool = True,
) -> Dict:
    """
    Run the end-to-end FaceForensics++ video face extraction and dataset build.

    Parameters
    ----------
    source_dir : Path
        dataset/source/ directory containing c23 videos.
    raw_dir : Path
        dataset/raw/ directory for archiving unresized crops.
    processed_dir : Path
        dataset/processed/ directory for 224x224 RGB PNGs.
    models_dir : Path
        Directory housing YuNet ONNX weights.
    manifest_csv : Path
        Output path for manifest CSV.
    manifest_json : Path
        Output path for manifest JSON.
    frames_per_video : int
        Number of candidate frames to extract per video.
    target_size : Tuple[int, int]
        Output resolution (224, 224).
    train_count, val_count, test_count : int
        Number of pairs to assign to each split.
    verbose : bool
        Whether to print console progress.

    Returns
    -------
    dict
        Summary dictionary with counts, splits, and manifest stats.
    """
    model_path = ensure_yunet_model(models_dir / "face_detection_yunet.onnx")

    pairs = scan_source_videos(source_dir)
    split_map = split_video_pairs(pairs, train_count, val_count, test_count)

    # Initialize YuNet detector
    detector = cv2.FaceDetectorYN_create(str(model_path), "", (320, 320), score_threshold=0.80)

    records: List[FaceCropRecord] = []
    split_counts: Dict[str, Dict[str, int]] = {
        "train": {"real": 0, "deepfake": 0},
        "val": {"real": 0, "deepfake": 0},
        "test": {"real": 0, "deepfake": 0},
    }

    # Ensure split output folders exist
    for split in ("train", "val", "test"):
        for cls_label in ("real", "deepfake"):
            (processed_dir / split / cls_label).mkdir(parents=True, exist_ok=True)
            (raw_dir / cls_label).mkdir(parents=True, exist_ok=True)

    total_videos = sum(len(p["originals"]) + len(p["deepfakes"]) for p in pairs.values())
    if verbose:
        print(f"\nProcessing {len(pairs)} video pairs ({total_videos} videos total)...")
        print(f"Splits: {train_count} pairs Train | {val_count} pair Val | {test_count} pair Test")

    with tqdm(total=total_videos, desc="Extracting Faces", disable=not verbose) as pbar:
        for pair_id, pair_data in pairs.items():
            split_name = split_map[pair_id]

            # 1. Process original videos (Class: real)
            for orig_vid in pair_data["originals"]:
                vid_id = orig_vid.stem
                crops = extract_faces_from_video(orig_vid, detector, num_frames=frames_per_video)
                for frame_idx, pil_crop, conf, bbox in crops:
                    stem = f"ff_real_{vid_id}_f{frame_idx:04d}"
                    raw_crop_path = raw_dir / "real" / f"{stem}.png"
                    proc_crop_path = processed_dir / split_name / "real" / f"{stem}.png"

                    # Save unresized raw face crop
                    pil_crop.save(raw_crop_path)

                    # Save 224x224 Lanczos resized processed image
                    proc_img = pil_crop.resize(target_size, Image.Resampling.LANCZOS)
                    proc_img.save(proc_crop_path)

                    record = FaceCropRecord(
                        stem=stem,
                        image_path=str(proc_crop_path.relative_to(processed_dir.parent.parent)).replace("\\", "/"),
                        raw_path=str(raw_crop_path.relative_to(processed_dir.parent.parent)).replace("\\", "/"),
                        class_label="real",
                        source_video_id=str(vid_id),
                        pair_id=str(pair_id),
                        manipulation_type="original",
                        frame_index=int(frame_idx),
                        split=str(split_name),
                        face_confidence=float(conf),
                        bbox_x=int(bbox[0]),
                        bbox_y=int(bbox[1]),
                        bbox_w=int(bbox[2]),
                        bbox_h=int(bbox[3]),
                    )
                    records.append(record)
                    split_counts[split_name]["real"] += 1
                pbar.update(1)

            # 2. Process Deepfakes manipulated videos (Class: deepfake)
            for df_vid in pair_data["deepfakes"]:
                vid_id = df_vid.stem
                crops = extract_faces_from_video(df_vid, detector, num_frames=frames_per_video)
                for frame_idx, pil_crop, conf, bbox in crops:
                    stem = f"ff_df_{vid_id}_f{frame_idx:04d}"
                    raw_crop_path = raw_dir / "deepfake" / f"{stem}.png"
                    proc_crop_path = processed_dir / split_name / "deepfake" / f"{stem}.png"

                    pil_crop.save(raw_crop_path)
                    proc_img = pil_crop.resize(target_size, Image.Resampling.LANCZOS)
                    proc_img.save(proc_crop_path)

                    record = FaceCropRecord(
                        stem=stem,
                        image_path=str(proc_crop_path.relative_to(processed_dir.parent.parent)).replace("\\", "/"),
                        raw_path=str(raw_crop_path.relative_to(processed_dir.parent.parent)).replace("\\", "/"),
                        class_label="deepfake",
                        source_video_id=str(vid_id),
                        pair_id=str(pair_id),
                        manipulation_type="Deepfakes",
                        frame_index=int(frame_idx),
                        split=str(split_name),
                        face_confidence=float(conf),
                        bbox_x=int(bbox[0]),
                        bbox_y=int(bbox[1]),
                        bbox_w=int(bbox[2]),
                        bbox_h=int(bbox[3]),
                    )
                    records.append(record)
                    split_counts[split_name]["deepfake"] += 1
                pbar.update(1)

    # Save manifest CSV
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()) if records else [])
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))

    # Save manifest JSON
    manifest_data = {
        "dataset_name": "FaceForensics++ (c23 subset)",
        "num_video_pairs": len(pairs),
        "total_source_videos": total_videos,
        "total_extracted_faces": len(records),
        "split_counts": split_counts,
        "pair_split_assignment": split_map,
        "records": [asdict(r) for r in records],
    }
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=4)

    summary = {
        "total_pairs": len(pairs),
        "total_videos": total_videos,
        "total_faces": len(records),
        "split_counts": split_counts,
        "manifest_csv": str(manifest_csv),
        "manifest_json": str(manifest_json),
    }

    if verbose:
        print("\n" + "=" * 70)
        print("FACE EXTRACTION & DATASET BUILD COMPLETE")
        print(f"Total Video Pairs:        {len(pairs)}")
        print(f"Total Source Videos:      {total_videos} (10 original + 10 Deepfakes)")
        print(f"Total Extracted Faces:    {len(records)}")
        print(f"  Train: {split_counts['train']['real']} Real, {split_counts['train']['deepfake']} Deepfake (Total {split_counts['train']['real'] + split_counts['train']['deepfake']})")
        print(f"  Val:   {split_counts['val']['real']} Real, {split_counts['val']['deepfake']} Deepfake (Total {split_counts['val']['real'] + split_counts['val']['deepfake']})")
        print(f"  Test:  {split_counts['test']['real']} Real, {split_counts['test']['deepfake']} Deepfake (Total {split_counts['test']['real'] + split_counts['test']['deepfake']})")
        print(f"Saved Manifests:          {manifest_csv.name}, {manifest_json.name}")
        print("=" * 70)

    return summary
