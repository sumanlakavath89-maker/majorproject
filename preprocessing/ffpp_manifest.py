"""
Stage 15: Manifest-Driven Multi-Method FaceForensics++ Dataset Pipeline.

Supports:
  - Manipulation methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures
  - Compressions: c23, c40 (configurable)
  - Unified schema: dataset_name, compression, manipulation_type, label_int,
    class_label, video_id, source_id, target_id, pair_id, identity_group, video_path
  - Connected-component identity-disjoint 5-fold splitting
  - Configurable CPU/CUDA ViT + FFT feature extraction and .npz caching

Strictly excludes Celeb-DF from training/tuning manifests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

FFPP_MANIPULATION_METHODS: Tuple[str, ...] = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
FFPP_COMPRESSIONS: Tuple[str, ...] = ("c23", "c40")
CELEB_DF_BLOCKLIST: Tuple[str, ...] = ("celeb-df", "celeb_df", "celeb-real", "celeb-synthesis", "youtube-real")

FRAMES_PER_VIDEO = 32
MIN_FACE_CONFIDENCE = 0.80
MARGIN_RATIO = 0.25
MIN_CROP_DIM = 40
TARGET_SIZE = (224, 224)


def _assert_not_celeb_df(path: Path) -> None:
    low = str(path).lower()
    if any(tok in low for tok in CELEB_DF_BLOCKLIST):
        raise ValueError(f"Celeb-DF paths are strictly excluded from FF++ training/tuning: {path}")


def _canonical_pair_id(source_id: str, target_id: str) -> str:
    return "_".join(sorted((str(source_id), str(target_id))))


def _assign_identity_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Group videos via Union-Find over (source_id, target_id) so no identity spans groups."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, r in df.iterrows():
        s, t = str(r["source_id"]), str(r["target_id"])
        parent.setdefault(s, s)
        parent.setdefault(t, t)
        union(s, t)

    out = df.copy()
    out["identity_group"] = [f"grp_{find(str(s))}" for s in out["source_id"]]
    return out


def scan_ffpp_dataset(
    source_dir: Path,
    methods: Sequence[str] = FFPP_MANIPULATION_METHODS,
    compressions: Sequence[str] = FFPP_COMPRESSIONS,
) -> pd.DataFrame:
    """
    Scan a FaceForensics++ source directory for original + manipulated videos
    across configurable methods and compressions.
    """
    root = Path(source_dir)
    _assert_not_celeb_df(root)
    if not root.exists():
        raise FileNotFoundError(f"FF++ source directory not found: {root}")

    rows: List[Dict] = []
    for comp in compressions:
        orig_dir = root / "original_sequences" / "youtube" / comp / "videos"
        if orig_dir.exists():
            for vpath in sorted(orig_dir.glob("*.mp4")):
                _assert_not_celeb_df(vpath)
                vid = vpath.stem
                rows.append({
                    "dataset_name": "faceforensics_pp",
                    "compression": comp,
                    "manipulation_type": "original",
                    "label_int": 0,
                    "class_label": "real",
                    "video_id": vid,
                    "source_id": vid,
                    "target_id": vid,
                    "pair_id": vid,
                    "video_path": str(vpath.resolve()),
                })

        for method in methods:
            fake_dir = root / "manipulated_sequences" / method / comp / "videos"
            if not fake_dir.exists():
                continue
            for vpath in sorted(fake_dir.glob("*.mp4")):
                _assert_not_celeb_df(vpath)
                vid = vpath.stem
                parts = vid.split("_")
                src_id = parts[0] if len(parts) >= 2 else vid
                tgt_id = parts[1] if len(parts) >= 2 else vid
                rows.append({
                    "dataset_name": "faceforensics_pp",
                    "compression": comp,
                    "manipulation_type": method,
                    "label_int": 1,
                    "class_label": "deepfake",
                    "video_id": vid,
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "pair_id": _canonical_pair_id(src_id, tgt_id),
                    "video_path": str(vpath.resolve()),
                })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = _assign_identity_groups(df)
    return df.sort_values(["compression", "manipulation_type", "video_id"]).reset_index(drop=True)


def build_identity_disjoint_folds(
    manifest_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[int, Dict]:
    """
    Partition identity groups into `n_folds` balanced folds (3 train / 1 val / 1 test),
    guaranteeing zero source_id, target_id, pair_id, or video_id overlap.
    """
    if manifest_df.empty:
        raise ValueError("Cannot build folds from empty manifest.")
    if n_folds < 3:
        raise ValueError(f"Need at least 3 folds for train/val/test, got {n_folds}.")

    groups = (
        manifest_df.groupby("identity_group")
        .agg(n_videos=("video_id", "count"))
        .reset_index()
        .sort_values(["n_videos", "identity_group"], ascending=[False, True])
    )
    if len(groups) < n_folds:
        raise ValueError(f"Only {len(groups)} identity groups available for {n_folds} folds.")

    rng = np.random.default_rng(seed)
    group_names = groups["identity_group"].tolist()
    # Deterministic greedy load-balancing into n_folds buckets
    buckets: List[List[str]] = [[] for _ in range(n_folds)]
    bucket_loads = [0] * n_folds
    for gname, cnt in zip(group_names, groups["n_videos"].tolist()):
        idx = int(np.argmin(bucket_loads))
        buckets[idx].append(gname)
        bucket_loads[idx] += int(cnt)

    # Shuffle bucket order deterministically so fold assignment is randomized by seed
    order = rng.permutation(n_folds).tolist()
    buckets = [buckets[i] for i in order]

    folds: Dict[int, Dict] = {}
    for f_idx in range(n_folds):
        test_b = f_idx
        val_b = (f_idx + 1) % n_folds
        train_bs = [b for b in range(n_folds) if b not in (test_b, val_b)]

        tr_groups = {g for b in train_bs for g in buckets[b]}
        va_groups = set(buckets[val_b])
        te_groups = set(buckets[test_b])

        folds[f_idx + 1] = {
            "fold": f_idx + 1,
            "train_groups": sorted(tr_groups),
            "val_groups": sorted(va_groups),
            "test_groups": sorted(te_groups),
            "train_mask": manifest_df["identity_group"].isin(tr_groups).to_numpy(),
            "val_mask": manifest_df["identity_group"].isin(va_groups).to_numpy(),
            "test_mask": manifest_df["identity_group"].isin(te_groups).to_numpy(),
        }
    return folds


def verify_identity_disjoint_folds(folds: Dict[int, Dict], manifest_df: pd.DataFrame) -> Dict:
    """Verify zero atomic identity, pair_id, and video_id overlap across all folds."""
    audit: Dict[str, Dict] = {}
    for f_num, f_info in folds.items():
        tr = manifest_df[f_info["train_mask"]]
        va = manifest_df[f_info["val_mask"]]
        te = manifest_df[f_info["test_mask"]]

        def _ids(sub: pd.DataFrame) -> Set[str]:
            return set(sub["source_id"].astype(str)) | set(sub["target_id"].astype(str))

        id_ov = sorted((_ids(tr) & _ids(va)) | (_ids(tr) & _ids(te)) | (_ids(va) & _ids(te)))
        pair_ov = sorted(
            (set(tr["pair_id"]) & set(va["pair_id"]))
            | (set(tr["pair_id"]) & set(te["pair_id"]))
            | (set(va["pair_id"]) & set(te["pair_id"]))
        )
        vid_ov = sorted(
            (set(tr["video_id"]) & set(va["video_id"]))
            | (set(tr["video_id"]) & set(te["video_id"]))
            | (set(va["video_id"]) & set(te["video_id"]))
        )
        is_clean = len(id_ov) == 0 and len(pair_ov) == 0 and len(vid_ov) == 0
        if not is_clean:
            raise AssertionError(f"Leakage detected in fold {f_num}: ids={id_ov}, pairs={pair_ov}, vids={vid_ov}")

        audit[f"fold_{f_num}"] = {
            "is_leak_free": True,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_test": int(len(te)),
            "identity_overlap_count": 0,
            "pair_overlap_count": 0,
            "video_overlap_count": 0,
        }
    return {"all_folds_leak_free": True, "n_folds": len(folds), "folds": audit}


def resolve_compute_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device '{device}'. Expected 'auto', 'cpu', or 'cuda'.")
    return device


def extract_ffpp_manifest_features(
    manifest_df: pd.DataFrame,
    output_dir: Path,
    device: str = "auto",
    num_frames: int = FRAMES_PER_VIDEO,
    force_recompute: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Extract and cache 926-d FFT+ViT features and [bbox_area, bbox_aspect] geometry
    for any manifest produced by `scan_ffpp_dataset()`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = out_dir / "ffpp_features.npz"
    cache_csv = out_dir / "ffpp_frames.csv"

    if not force_recompute and cache_npz.exists() and cache_csv.exists():
        data = np.load(cache_npz, allow_pickle=False)
        return pd.read_csv(cache_csv), data["X"], data["geom_raw"]

    resolved_dev = resolve_compute_device(device)
    yunet_path = ensure_yunet_model(Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), MIN_FACE_CONFIDENCE, 0.3, 5000)
    vit = ViTFeatureExtractor(device=resolved_dev)

    frame_rows: List[Dict] = []
    fft_list: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    for _, row in manifest_df.iterrows():
        _assert_not_celeb_df(Path(row["video_path"]))
        cap = cv2.VideoCapture(row["video_path"])
        if not cap.isOpened():
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total_frames <= 0 or fw <= 0 or fh <= 0:
            cap.release()
            continue

        detector.setInputSize((fw, fh))
        start_f = max(0, int(total_frames * 0.05))
        end_f = max(start_f, min(total_frames - 1, int(total_frames * 0.95)))
        indices = list(dict.fromkeys(int(i) for i in np.linspace(start_f, end_f, num_frames, dtype=int)))

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            _, faces = detector.detect(frame)
            if faces is None or len(faces) == 0:
                continue
            valid = [f for f in faces if float(f[-1]) >= MIN_FACE_CONFIDENCE]
            if not valid:
                continue
            best = max(valid, key=lambda f: float(f[-1]))
            x, y, w, h = [int(round(v)) for v in best[:4]]
            mx, my = int(w * MARGIN_RATIO), int(h * MARGIN_RATIO)
            x1, y1 = max(0, x - mx), max(0, y - my)
            x2, y2 = min(fw, x + w + mx), min(fh, y + h + my)
            if (x2 - x1) < MIN_CROP_DIM or (y2 - y1) < MIN_CROP_DIM:
                continue

            crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb).resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            gray = np.asarray(pil_crop.convert("L"), dtype=np.float64) / 255.0
            rps = compute_radial_power_spectrum(compute_2d_fft(gray), num_bins=FFT_BINS)
            if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
                continue

            fft_list.append(rps.log_power.astype(np.float32))
            vit_tensors.append(vit.preprocess_image(pil_crop))
            frame_rows.append({
                "compression": row["compression"],
                "manipulation_type": row["manipulation_type"],
                "label_int": int(row["label_int"]),
                "video_id": row["video_id"],
                "source_id": row["source_id"],
                "target_id": row["target_id"],
                "pair_id": row["pair_id"],
                "identity_group": row["identity_group"],
                "frame_index": idx,
                "bbox_area": float(max(w, 1) * max(h, 1)),
                "bbox_aspect": float(w / max(h, 1)),
            })
        cap.release()

    frames_df = pd.DataFrame(frame_rows)
    if len(frames_df) == 0:
        X_raw = np.zeros((0, 926), dtype=np.float32)
        geom_raw = np.zeros((0, 2), dtype=np.float32)
    else:
        X_fft = np.vstack(fft_list).astype(np.float32)
        vit_embs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(vit_tensors), 64):
                batch = torch.stack(vit_tensors[start : start + 64]).to(vit.device)
                cls_tokens, _ = vit.extract_from_tensor(batch)
                vit_embs.append(cls_tokens.cpu().numpy().astype(np.float32))
        X_vit = np.vstack(vit_embs).astype(np.float32)
        X_raw = np.hstack([X_fft, X_vit]).astype(np.float32)
        geom_raw = frames_df[["bbox_area", "bbox_aspect"]].to_numpy(dtype=np.float32)

    np.savez_compressed(cache_npz, X=X_raw, geom_raw=geom_raw)
    frames_df.to_csv(cache_csv, index=False)
    return frames_df, X_raw, geom_raw
