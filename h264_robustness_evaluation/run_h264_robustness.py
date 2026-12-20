"""
Stage 30 — Genuine H.264 Compression Robustness Evaluation.

Evaluates five frozen 5-fold LOPO models across five video conditions:
  1. original_c23              : Original FaceForensics++ c23 videos (20 videos)
  2. ffpp_c40                  : Official FaceForensics++ c40 videos (20 videos)
  3. h264_crf40                : Local c23 re-encoded with libx264 CRF 40
  4. lowres_240p_h264          : Aspect-preserving 240p + libx264 CRF 23
  5. combined_240p_h264_crf40  : Aspect-preserving 240p + libx264 CRF 40

Strict Guarantees:
- Zero retraining and zero validation/test threshold tuning (fixed threshold = 0.50).
- Held-out test pairs evaluated exclusively with matching fold_k frozen checkpoints & scalers.
- Preserves 926-d FFT+ViT contract and log_bbox_area for vit_scale_residual.
- Saves all outputs exclusively under DeepfakeDetection/h264_robustness_evaluation/.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import trim_mean
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

H264_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = H264_DIR.parent
DATASET_SRC = PROJECT_ROOT / "dataset" / "source"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
IMP_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
DEB_DIR = PROJECT_ROOT / "vit_debiasing_fusion_experiment"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from degradation_aware_evaluation.run_degradation_aware_lopo import prepare_balanced_matrix
from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS
from independent_pair_evaluation.extract_frames_and_features import (
    FRAMES_PER_VIDEO,
    extract_strict_frames_from_video,
)
from independent_pair_evaluation.fold_config import APPROVED_FOLDS
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

# Ensure __main__.FeatureTransformPipeline resolves even if imported as module
if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "FeatureTransformPipeline"):
    setattr(sys.modules["__main__"], "FeatureTransformPipeline", FeatureTransformPipeline)

FIXED_THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 2000
SEED = 42

VIDEO_CONDITIONS = [
    "original_c23",
    "ffpp_c40",
    "h264_crf40",
    "lowres_240p_h264",
    "combined_240p_h264_crf40",
]
MODELS = [
    "mild_70_30",
    "full_60_40",
    "improved_ln_fusion",
    "fft_dom_vit25",
    "vit_scale_residual",
]
AGG_METHODS = ["mean", "median", "trimmed_mean"]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("H264Robustness")


def build_source_video_table() -> pd.DataFrame:
    """Build exact 20-video manifest for the 5 baseline FF++ pairs."""
    rows: List[Dict] = []
    for fs in APPROVED_FOLDS:
        a, b = fs.test_pair.split("_")
        specs = [
            (a, "real", 0, DATASET_SRC / "original_sequences" / "youtube" / "c23" / "videos" / f"{a}.mp4",
             H264_DIR / "videos" / "ffpp_c40" / "original_sequences" / "youtube" / "c40" / "videos" / f"{a}.mp4"),
            (b, "real", 0, DATASET_SRC / "original_sequences" / "youtube" / "c23" / "videos" / f"{b}.mp4",
             H264_DIR / "videos" / "ffpp_c40" / "original_sequences" / "youtube" / "c40" / "videos" / f"{b}.mp4"),
            (f"{a}_{b}", "deepfake", 1, DATASET_SRC / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{a}_{b}.mp4",
             H264_DIR / "videos" / "ffpp_c40" / "manipulated_sequences" / "Deepfakes" / "c40" / "videos" / f"{a}_{b}.mp4"),
            (f"{b}_{a}", "deepfake", 1, DATASET_SRC / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{b}_{a}.mp4",
             H264_DIR / "videos" / "ffpp_c40" / "manipulated_sequences" / "Deepfakes" / "c40" / "videos" / f"{b}_{a}.mp4"),
        ]
        for vid_id, cls_lbl, true_lbl, c23_path, c40_path in specs:
            if not c23_path.exists():
                raise FileNotFoundError(f"Missing c23 source video: {c23_path}")
            if not c40_path.exists():
                raise FileNotFoundError(f"Missing ffpp_c40 video: {c40_path}")
            rows.append({
                "fold": fs.fold,
                "pair_id": fs.test_pair,
                "source_video_id": vid_id,
                "class_label": cls_lbl,
                "true_label": true_lbl,
                "c23_path": str(c23_path),
                "c40_path": str(c40_path),
            })
    return pd.DataFrame(rows)


def infer_frozen_model_on_frames(
    model_name: str,
    fold: int,
    X_raw: np.ndarray,
    geom_log_raw: np.ndarray,
) -> np.ndarray:
    """Run exact frozen inference for a given model & fold without retraining."""
    if model_name in ("mild_70_30", "full_60_40"):
        ckpt_path = BAL_DIR / "folds" / model_name / f"fold_{fold}" / "checkpoints" / "model.pt"
        sc_path = BAL_DIR / "folds" / model_name / f"fold_{fold}" / "checkpoints" / "scalers.pkl"
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        X_in = prepare_balanced_matrix(X_raw, sc["sc_fft"], sc["sc_vit"])
    elif model_name == "improved_ln_fusion":
        ckpt_path = IMP_DIR / "folds" / f"fold_{fold}" / "checkpoints" / "improved_ln_fusion.pt"
        sc_path = IMP_DIR / "folds" / f"fold_{fold}" / "checkpoints" / "scalers.pkl"
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        X_in = prepare_balanced_matrix(X_raw, sc["sc_norm_fft"], sc["sc_norm_vit"])
    elif model_name in ("fft_dom_vit25", "vit_scale_residual"):
        ckpt_path = DEB_DIR / "folds" / model_name / f"fold_{fold}" / "model.pt"
        pipe_path = DEB_DIR / "folds" / model_name / f"fold_{fold}" / "pipeline.pkl"
        with open(pipe_path, "rb") as f:
            pipe = pickle.load(f)
        X_in = pipe.transform(X_raw, geom_log_raw)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.35)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_in)).squeeze(-1)).numpy()
    return probs


def verify_contracts() -> str:
    """Verify fixed threshold, FFmpeg libx264, 20+20 videos, and all 25 checkpoints."""
    assert FIXED_THRESHOLD == 0.50, f"Threshold must be 0.50, got {FIXED_THRESHOLD}"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc = subprocess.run([ffmpeg_exe, "-encoders"], capture_output=True, text=True, check=True)
    if "libx264" not in enc.stdout:
        raise RuntimeError("libx264 not available in bundled ffmpeg")

    src_df = build_source_video_table()
    assert len(src_df) == 20, f"Expected 20 videos, got {len(src_df)}"

    dummy_X = np.random.default_rng(SEED).normal(size=(2, 926)).astype(np.float32)
    dummy_geom = np.array([[np.log(40000.0), 0.75, 0.95], [np.log(25000.0), 0.72, 0.92]], dtype=np.float32)
    for m in MODELS:
        for fs in APPROVED_FOLDS:
            p = infer_frozen_model_on_frames(m, fs.fold, dummy_X, dummy_geom)
            if p.shape != (2,) or not np.isfinite(p).all():
                raise RuntimeError(f"Contract check failed for {m} fold {fs.fold}")

    logger.info("Pre-flight verification PASSED: 20 c23 + 20 ffpp_c40 videos, libx264 ready, 25/25 frozen checkpoints verified, fixed threshold=0.50.")
    return ffmpeg_exe


def probe_video_stream(ffmpeg_exe: str, video_path: Path) -> Dict:
    """Inspect codec, resolution, fps, frame count, bitrate, and byte size."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    proc = subprocess.run([ffmpeg_exe, "-i", str(video_path)], capture_output=True, text=True)
    stderr = proc.stderr
    m_codec = re.search(r"Video:\s*([a-zA-Z0-9_]+)", stderr)
    codec = m_codec.group(1) if m_codec else "unknown"
    size_bytes = int(video_path.stat().st_size)
    dur_s = n_frames / max(fps, 1e-6)
    bitrate_kbps = (size_bytes * 8.0 / 1000.0) / max(dur_s, 1e-6)
    return {
        "codec": codec,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "n_frames": n_frames,
        "size_bytes": size_bytes,
        "bitrate_kbps": round(bitrate_kbps, 2),
    }


def prepare_all_condition_videos(src_df: pd.DataFrame, ffmpeg_exe: str) -> pd.DataFrame:
    """Generate local libx264 conditions and audit all 5x20=100 video streams."""
    audit_rows: List[Dict] = []

    for _, r in src_df.iterrows():
        vid_id = r["source_video_id"]
        c23_path = Path(r["c23_path"])
        c40_path = Path(r["c40_path"])

        cond_targets = {
            "original_c23": (c23_path, None),
            "ffpp_c40": (c40_path, None),
            "h264_crf40": (
                H264_DIR / "videos" / "h264_crf40" / f"{vid_id}.mp4",
                ["-c:v", "libx264", "-crf", "40", "-pix_fmt", "yuv420p", "-preset", "medium", "-an"],
            ),
            "lowres_240p_h264": (
                H264_DIR / "videos" / "lowres_240p_h264" / f"{vid_id}.mp4",
                ["-vf", "scale=-2:240", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-preset", "medium", "-an"],
            ),
            "combined_240p_h264_crf40": (
                H264_DIR / "videos" / "combined_240p_h264_crf40" / f"{vid_id}.mp4",
                ["-vf", "scale=-2:240", "-c:v", "libx264", "-crf", "40", "-pix_fmt", "yuv420p", "-preset", "medium", "-an"],
            ),
        }

        for cond, (out_path, ff_args) in cond_targets.items():
            if ff_args is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if not out_path.exists() or out_path.stat().st_size == 0:
                    tmp_path = out_path.with_suffix(".mp4.tmp")
                    if tmp_path.exists():
                        tmp_path.unlink()
                    cmd = [ffmpeg_exe, "-y", "-i", str(c23_path), *ff_args, "-f", "mp4", str(tmp_path)]
                    subprocess.run(cmd, capture_output=True, text=True, check=True)
                    tmp_path.replace(out_path)

            meta = probe_video_stream(ffmpeg_exe, out_path)
            if "h264" not in meta["codec"].lower():
                raise RuntimeError(f"Expected H.264 stream for {cond}/{vid_id}, got {meta['codec']}")
            audit_rows.append({
                "condition": cond,
                "fold": int(r["fold"]),
                "pair_id": r["pair_id"],
                "source_video_id": vid_id,
                "class_label": r["class_label"],
                "true_label": int(r["true_label"]),
                "video_path": str(out_path),
                **meta,
            })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(H264_DIR / "h264_video_audit.csv", index=False)
    logger.info("Prepared and audited %d video streams across %d conditions.", len(audit_df), len(VIDEO_CONDITIONS))
    return audit_df


def extract_condition_features(
    cond: str,
    cond_videos: pd.DataFrame,
    detector: cv2.FaceDetectorYN,
    vit: ViTFeatureExtractor,
) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
    """Extract 926D FFT+ViT features and geometry for one condition."""
    feat_dir = H264_DIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    cache_csv = feat_dir / f"{cond}_frames.csv"
    cache_npz = feat_dir / f"{cond}_features.npz"

    if cache_csv.exists() and cache_npz.exists():
        fdf = pd.read_csv(cache_csv)
        with np.load(cache_npz, allow_pickle=False) as d:
            X = d["X"].astype(np.float32)
        cov_rows = []
        for _, vr in cond_videos.iterrows():
            sub = fdf[fdf["source_video_id"].astype(str) == str(vr["source_video_id"])]
            cov_rows.append({
                "condition": cond,
                "pair_id": vr["pair_id"],
                "source_video_id": vr["source_video_id"],
                "class_label": vr["class_label"],
                "target_frames": FRAMES_PER_VIDEO,
                "detected_frames": int(len(sub)),
                "failed_frames": int(FRAMES_PER_VIDEO - len(sub)),
            })
        return fdf, X, cov_rows

    frame_rows: List[Dict] = []
    fft_feats: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []
    cov_rows: List[Dict] = []

    for _, vr in cond_videos.iterrows():
        succ, fails = extract_strict_frames_from_video(Path(vr["video_path"]), detector, num_frames=FRAMES_PER_VIDEO)
        cov_rows.append({
            "condition": cond,
            "pair_id": vr["pair_id"],
            "source_video_id": vr["source_video_id"],
            "class_label": vr["class_label"],
            "target_frames": FRAMES_PER_VIDEO,
            "detected_frames": int(len(succ)),
            "failed_frames": int(len(fails)),
        })
        for item in succ:
            pil_img: Image.Image = item["pil_proc"]
            gray_arr = np.asarray(pil_img.convert("L"), dtype=np.float64) / 255.0
            rps = compute_radial_power_spectrum(compute_2d_fft(gray_arr), num_bins=FFT_BINS)
            if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
                raise RuntimeError(f"FFT failed on {cond}/{vr['source_video_id']}: {rps.error}")
            fft_feats.append(rps.log_power.astype(np.float32))
            vit_tensors.append(vit.preprocess_image(pil_img))
            frame_rows.append({
                "condition": cond,
                "fold": int(vr["fold"]),
                "pair_id": vr["pair_id"],
                "source_video_id": str(vr["source_video_id"]),
                "class_label": vr["class_label"],
                "true_label": int(vr["true_label"]),
                "frame_index": int(item["frame_index"]),
                "face_confidence": float(item["face_confidence"]),
                "bbox_w": int(item["bbox"][2]),
                "bbox_h": int(item["bbox"][3]),
            })

    fft_arr = np.stack(fft_feats, axis=0).astype(np.float32)
    vit_chunks: List[np.ndarray] = []
    for start in range(0, len(vit_tensors), 32):
        batch = torch.stack(vit_tensors[start:start + 32], dim=0)
        cls_tokens, _ = vit.extract_from_tensor(batch)
        vit_chunks.append(cls_tokens.cpu().numpy().astype(np.float32))
    vit_arr = np.concatenate(vit_chunks, axis=0).astype(np.float32)
    X = np.concatenate([fft_arr, vit_arr], axis=1).astype(np.float32)

    if X.shape[1] != 926 or not np.isfinite(X).all():
        raise RuntimeError(f"Invalid feature matrix for {cond}: {X.shape}")

    fdf = pd.DataFrame(frame_rows)
    fdf.to_csv(cache_csv, index=False)
    np.savez_compressed(cache_npz, X=X)
    logger.info("Extracted %s: %d frames, X=%s", cond, len(fdf), X.shape)
    return fdf, X, cov_rows


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics strictly at FIXED_THRESHOLD = 0.50."""
    y_pred = (y_prob >= FIXED_THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    return {
        "n_samples": int(len(y_true)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": ap,
        "fpr": float(fpr),
        "fnr": float(fnr),
        "brier": brier,
    }


def _fast_boot_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Fast metrics at FIXED_THRESHOLD=0.50 for bootstrap replicates."""
    y_pred = y_prob >= FIXED_THRESHOLD
    pos = y_true == 1
    neg = ~pos
    tp = float(np.sum(y_pred & pos))
    fn = float(np.sum((~y_pred) & pos))
    fp = float(np.sum(y_pred & neg))
    tn = float(np.sum((~y_pred) & neg))
    n = float(len(y_true))
    acc = (tp + tn) / max(n, 1.0)
    tpr = tp / max(tp + fn, 1.0)
    tnr = tn / max(tn + fp, 1.0)
    bal = 0.5 * (tpr + tnr)
    fpr = fp / max(fp + tn, 1.0)
    fnr = fn / max(fn + tp, 1.0)
    if np.any(pos) and np.any(neg):
        auc = float(roc_auc_score(y_true, y_prob))
        ap = float(average_precision_score(y_true, y_prob))
    else:
        auc = float("nan")
        ap = float("nan")
    return acc, bal, auc, ap, fpr, fnr


def bootstrap_ci_95(
    df: pd.DataFrame,
    prob_col: str,
    label_col: str,
    cluster_col: str | None = None,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = SEED,
) -> Dict[str, Tuple[float, float]]:
    """Compute 2,000-replicate bootstrap 95% CIs (stratified or pair-clustered)."""
    rng = np.random.default_rng(seed)
    metrics_keys = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "fpr", "fnr"]
    boots = np.empty((n_boot, len(metrics_keys)), dtype=float)

    if cluster_col is None:
        idx0 = np.where(df[label_col].to_numpy() == 0)[0]
        idx1 = np.where(df[label_col].to_numpy() == 1)[0]
        y_all = df[label_col].to_numpy()
        p_all = df[prob_col].to_numpy()
        for b in range(n_boot):
            s0 = rng.choice(idx0, size=len(idx0), replace=True)
            s1 = rng.choice(idx1, size=len(idx1), replace=True)
            sel = np.concatenate([s0, s1])
            boots[b] = _fast_boot_metrics(y_all[sel], p_all[sel])
    else:
        groups = [
            (g[label_col].to_numpy(), g[prob_col].to_numpy())
            for _, g in df.groupby(cluster_col)
        ]
        n_g = len(groups)
        for b in range(n_boot):
            idxs = rng.integers(0, n_g, size=n_g)
            yb = np.concatenate([groups[i][0] for i in idxs])
            pb = np.concatenate([groups[i][1] for i in idxs])
            boots[b] = _fast_boot_metrics(yb, pb)

    cis: Dict[str, Tuple[float, float]] = {}
    for j, k in enumerate(metrics_keys):
        arr = boots[:, j]
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            cis[k] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
        else:
            cis[k] = (float("nan"), float("nan"))
    return cis


def main() -> None:
    ffmpeg_exe = verify_contracts()
    src_df = build_source_video_table()
    audit_df = prepare_all_condition_videos(src_df, ffmpeg_exe)

    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), score_threshold=0.6, nms_threshold=0.3, top_k=5000)
    vit = ViTFeatureExtractor(device="cpu")

    all_cov: List[Dict] = []
    frame_pred_rows: List[pd.DataFrame] = []
    video_pred_rows: List[Dict] = []

    for cond in VIDEO_CONDITIONS:
        cond_videos = audit_df[audit_df["condition"] == cond].copy()
        fdf, X, cov_rows = extract_condition_features(cond, cond_videos, detector, vit)
        all_cov.extend(cov_rows)

        geom_log = np.column_stack([
            np.log(np.maximum(fdf["bbox_w"].to_numpy() * fdf["bbox_h"].to_numpy(), 1.0)),
            (fdf["bbox_w"] / np.maximum(fdf["bbox_h"], 1.0)).to_numpy(),
            fdf["face_confidence"].to_numpy(),
        ]).astype(np.float32)

        cond_frame_df = fdf.copy()
        for m in MODELS:
            probs_all = np.zeros(len(fdf), dtype=float)
            for fs in APPROVED_FOLDS:
                te_mask = (fdf["pair_id"] == fs.test_pair).to_numpy()
                if te_mask.any():
                    probs_all[te_mask] = infer_frozen_model_on_frames(m, fs.fold, X[te_mask], geom_log[te_mask])
            cond_frame_df[f"{m}_prob"] = probs_all

            for vid_id, grp in cond_frame_df.groupby("source_video_id"):
                pv = grp[f"{m}_prob"].to_numpy()
                video_pred_rows.append({
                    "condition": cond,
                    "model": m,
                    "fold": int(grp["fold"].iloc[0]),
                    "pair_id": grp["pair_id"].iloc[0],
                    "source_video_id": str(vid_id),
                    "class_label": grp["class_label"].iloc[0],
                    "true_label": int(grp["true_label"].iloc[0]),
                    "n_detected_frames": int(len(pv)),
                    "prob_mean": float(np.mean(pv)),
                    "prob_median": float(np.median(pv)),
                    "prob_trimmed_mean": float(trim_mean(pv, 0.10)),
                })

        frame_pred_rows.append(cond_frame_df)

    cov_df = pd.DataFrame(all_cov)
    cov_df.to_csv(H264_DIR / "h264_detection_coverage.csv", index=False)

    all_frames_df = pd.concat(frame_pred_rows, ignore_index=True)
    all_frames_df.to_csv(H264_DIR / "h264_frame_predictions.csv", index=False)

    all_videos_df = pd.DataFrame(video_pred_rows)
    all_videos_df.to_csv(H264_DIR / "h264_video_predictions.csv", index=False)

    # Compute frame-level metrics + pair-clustered bootstrap 95% CIs
    frame_metric_rows: List[Dict] = []
    for cond in VIDEO_CONDITIONS:
        sub = all_frames_df[all_frames_df["condition"] == cond]
        y_f = sub["true_label"].to_numpy()
        for m in MODELS:
            met = compute_metrics(y_f, sub[f"{m}_prob"].to_numpy())
            ci_pair = bootstrap_ci_95(sub, f"{m}_prob", "true_label", cluster_col="pair_id")
            frame_metric_rows.append({
                "condition": cond,
                "model": m,
                **met,
                "bal_acc_ci95_low": ci_pair["balanced_accuracy"][0],
                "bal_acc_ci95_high": ci_pair["balanced_accuracy"][1],
                "roc_auc_ci95_low": ci_pair["roc_auc"][0],
                "roc_auc_ci95_high": ci_pair["roc_auc"][1],
            })
    frame_metrics_df = pd.DataFrame(frame_metric_rows)
    frame_metrics_df.to_csv(H264_DIR / "h264_frame_metrics.csv", index=False)

    # Compute video-level metrics (mean, median, trimmed_mean) + stratified & pair-clustered 95% CIs
    video_metric_rows: List[Dict] = []
    for cond in VIDEO_CONDITIONS:
        for m in MODELS:
            sub = all_videos_df[(all_videos_df["condition"] == cond) & (all_videos_df["model"] == m)]
            y_v = sub["true_label"].to_numpy()
            for agg in AGG_METHODS:
                col = f"prob_{agg}"
                met = compute_metrics(y_v, sub[col].to_numpy())
                ci_strat = bootstrap_ci_95(sub, col, "true_label", cluster_col=None)
                ci_pair = bootstrap_ci_95(sub, col, "true_label", cluster_col="pair_id")
                video_metric_rows.append({
                    "condition": cond,
                    "model": m,
                    "aggregation": agg,
                    **met,
                    "strat_bal_acc_ci95_low": ci_strat["balanced_accuracy"][0],
                    "strat_bal_acc_ci95_high": ci_strat["balanced_accuracy"][1],
                    "strat_auc_ci95_low": ci_strat["roc_auc"][0],
                    "strat_auc_ci95_high": ci_strat["roc_auc"][1],
                    "pair_bal_acc_ci95_low": ci_pair["balanced_accuracy"][0],
                    "pair_bal_acc_ci95_high": ci_pair["balanced_accuracy"][1],
                    "pair_auc_ci95_low": ci_pair["roc_auc"][0],
                    "pair_auc_ci95_high": ci_pair["roc_auc"][1],
                })
    video_metrics_df = pd.DataFrame(video_metric_rows)
    video_metrics_df.to_csv(H264_DIR / "h264_video_metrics.csv", index=False)

    # Plot condition robustness (Video Mean Aggregation, Fixed 0.50)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(VIDEO_CONDITIONS))
    for m in MODELS:
        sub = video_metrics_df[(video_metrics_df["model"] == m) & (video_metrics_df["aggregation"] == "mean")].set_index("condition").loc[VIDEO_CONDITIONS]
        axes[0].plot(x, sub["roc_auc"], marker="o", label=m)
        axes[1].plot(x, sub["balanced_accuracy"], marker="o", label=m)
    for ax, title, yl in [(axes[0], "Video-Level ROC-AUC (Mean Agg)", "ROC-AUC"), (axes[1], "Video-Level Balanced Accuracy (Fixed 0.50)", "Balanced Accuracy")]:
        ax.set_xticks(x)
        ax.set_xticklabels(VIDEO_CONDITIONS, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.35, 1.02)
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Stage 30: Genuine H.264 Compression Robustness (V=20 Videos, Fixed 0.50)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(H264_DIR / "h264_condition_robustness.png", dpi=150)
    plt.close(fig)

    logger.info("Stage 30 H.264 robustness evaluation complete. Outputs saved to %s", H264_DIR)


if __name__ == "__main__":
    main()
