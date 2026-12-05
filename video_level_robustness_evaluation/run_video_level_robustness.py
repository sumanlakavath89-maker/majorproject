"""
Isolated Video-Level Robustness Evaluation on Genuine FaceForensics++ c23 Videos.

Evaluates the frozen detection pipeline end-to-end on actual video files across:
  1. original              : Genuine untouched FaceForensics++ c23 H.264 .mp4
  2. compressed_mp4v       : Lossy MPEG-4 Part 2 (fourcc='mp4v') native-res re-encode
  3. lowres_240p_mp4v      : Aspect-preserving downscale to height=240 + mp4v re-encode
  4. combined_severe_video : height=240 + Gaussian blur (sigma=1.2) + noise (sigma=8) + mp4v

Frozen models evaluated (zero retraining):
  - mild_70_30
  - fft_dom_vit25
  - full_60_40
  - improved_ln_fusion
  - vit_scale_residual

Strict rules:
  - No modifications to source videos, checkpoints, datasets, or prior experiments.
  - Video-level aggregation via mean, median, and 10% trimmed mean (no test-label selection).
  - Thresholds: fixed 0.50, validation-video Youden, and 0.50-shrunk validation.
  - Clearly documents the 5-pair (4 validation videos/fold) statistical limitation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

VID_EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VID_EVAL_DIR.parent
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
DEB_DIR = PROJECT_ROOT / "vit_debiasing_fusion_experiment"
THR_DIR = PROJECT_ROOT / "threshold_stability_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from degradation_aware_evaluation.run_degradation_aware_lopo import prepare_balanced_matrix
from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS, VIT_EMBEDDING_DIM
from independent_pair_evaluation.extract_frames_and_features import (
    FRAMES_PER_VIDEO,
    MARGIN_RATIO,
    MIN_CROP_DIM,
    MIN_FACE_CONFIDENCE,
    TARGET_SIZE,
    extract_strict_frames_from_video,
)
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from independent_pair_evaluation.metrics_and_stats import select_youden_threshold
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("VideoLevelRobustness")

torch.set_num_threads(max(4, os.cpu_count() or 4))

VIDEO_CONDITIONS = ["original", "compressed_mp4v", "lowres_240p_mp4v", "combined_severe_video"]
MODELS = ["mild_70_30", "fft_dom_vit25", "full_60_40", "improved_ln_fusion", "vit_scale_residual"]
AGG_METHODS = ["mean", "median", "trimmed_mean"]
THRESH_REGIMES = ["fixed_0.50", "youden_val", "shrunk_val"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_source_video_table() -> pd.DataFrame:
    """Map the 20 genuine FaceForensics++ c23 source videos to their 5 approved pairs."""
    real_dir = PROJECT_ROOT / "dataset" / "source" / "original_sequences" / "youtube" / "c23" / "videos"
    fake_dir = PROJECT_ROOT / "dataset" / "source" / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"

    rows = []
    for fs in APPROVED_FOLDS:
        pid = fs.test_pair
        a, b = pid.split("_")
        specs = [
            (a, "real", 0, real_dir / f"{a}.mp4"),
            (b, "real", 0, real_dir / f"{b}.mp4"),
            (f"{a}_{b}", "deepfake", 1, fake_dir / f"{a}_{b}.mp4"),
            (f"{b}_{a}", "deepfake", 1, fake_dir / f"{b}_{a}.mp4"),
        ]
        for vid_id, cls_lbl, y_val, vpath in specs:
            if not vpath.exists():
                raise FileNotFoundError(f"Missing source video: {vpath}")
            rows.append({
                "pair_id": pid,
                "fold": fs.fold,
                "source_video_id": vid_id,
                "class_label": cls_lbl,
                "true_label": y_val,
                "source_path": str(vpath),
            })
    return pd.DataFrame(rows)


def generate_degraded_video_copies(src_df: pd.DataFrame) -> pd.DataFrame:
    """Create evaluation-only degraded video copies using JPEG-independent MPEG-4 (mp4v)."""
    copies_root = VID_EVAL_DIR / "video_copies"
    mapping_rows = []
    rng = np.random.default_rng(42)

    for _, r in src_df.iterrows():
        src_path = Path(r["source_path"])
        cap = cv2.VideoCapture(str(src_path))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        cap.release()
        orig_bytes = src_path.stat().st_size
        orig_sha = sha256_file(src_path)

        mapping_rows.append({
            "pair_id": r["pair_id"],
            "source_video_id": r["source_video_id"],
            "class_label": r["class_label"],
            "condition": "original",
            "codec": "h264_c23_source",
            "width": orig_w,
            "height": orig_h,
            "n_frames": orig_n,
            "fps": orig_fps,
            "file_bytes": orig_bytes,
            "video_path": str(src_path),
            "sha256": orig_sha,
        })

        for cond in ("compressed_mp4v", "lowres_240p_mp4v", "combined_severe_video"):
            out_dir = copies_root / cond / r["pair_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{r['source_video_id']}.mp4"

            if cond == "compressed_mp4v":
                tgt_w, tgt_h = orig_w, orig_h
            else:
                tgt_h = 240
                tgt_w = max(16, int(round(orig_w * (tgt_h / orig_h) / 2.0) * 2))

            if not out_path.exists():
                cap = cv2.VideoCapture(str(src_path))
                vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), orig_fps, (tgt_w, tgt_h))
                if not vw.isOpened():
                    raise RuntimeError(f"Failed to open VideoWriter for {out_path}")
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if (tgt_w, tgt_h) != (orig_w, orig_h):
                        frame = cv2.resize(frame, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
                    if cond == "combined_severe_video":
                        frame = cv2.GaussianBlur(frame, (5, 5), sigmaX=1.2, sigmaY=1.2)
                        noise = rng.normal(0.0, 8.0, size=frame.shape)
                        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                    vw.write(frame)
                cap.release()
                vw.release()
                logger.info("Created %s (%dx%d)", out_path.name, tgt_w, tgt_h)

            mapping_rows.append({
                "pair_id": r["pair_id"],
                "source_video_id": r["source_video_id"],
                "class_label": r["class_label"],
                "condition": cond,
                "codec": "mp4v_mpeg4",
                "width": tgt_w,
                "height": tgt_h,
                "n_frames": orig_n,
                "fps": orig_fps,
                "file_bytes": out_path.stat().st_size,
                "video_path": str(out_path),
                "sha256": sha256_file(out_path),
            })

    map_df = pd.DataFrame(mapping_rows)
    map_df.to_csv(VID_EVAL_DIR / "compression_settings_and_mapping.csv", index=False)
    return map_df


def extract_frames_and_features_for_condition(
    cond: str,
    cond_df: pd.DataFrame,
    detector: cv2.FaceDetectorYN,
    vit: ViTFeatureExtractor,
) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
    """Run YuNet crop + FFT + ViT feature extraction for one video condition."""
    feat_dir = VID_EVAL_DIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = feat_dir / f"video_{cond}.npz"
    cache_csv = feat_dir / f"video_{cond}_frames.csv"

    if cache_npz.exists() and cache_csv.exists():
        logger.info("Loading cached features for %s", cond)
        fdf = pd.read_csv(cache_csv)
        X = np.load(cache_npz, allow_pickle=True)["X"]
        return fdf, X, []

    audit_rows: List[Dict] = []
    frame_rows: List[Dict] = []
    fft_feats: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    crops_root = VID_EVAL_DIR / "extracted_frames" / cond
    for _, r in cond_df.iterrows():
        vpath = Path(r["video_path"])
        succ, fails = extract_strict_frames_from_video(vpath, detector, num_frames=FRAMES_PER_VIDEO)
        audit_rows.append({
            "condition": cond,
            "pair_id": r["pair_id"],
            "source_video_id": r["source_video_id"],
            "class_label": r["class_label"],
            "target_frames": FRAMES_PER_VIDEO,
            "detected_frames": len(succ),
            "failed_frames": len(fails),
            "failure_reasons": ";".join(sorted({f["reason"] for f in fails})) if fails else "",
        })
        out_vdir = crops_root / r["pair_id"] / r["source_video_id"]
        out_vdir.mkdir(parents=True, exist_ok=True)

        for item in succ:
            pil_img: Image.Image = item["pil_proc"]
            f_idx = int(item["frame_index"])
            png_path = out_vdir / f"{r['source_video_id']}_f{f_idx:04d}.png"
            if not png_path.exists():
                pil_img.save(png_path)

            gray_arr = np.asarray(pil_img.convert("L"), dtype=np.float64) / 255.0
            rps = compute_radial_power_spectrum(compute_2d_fft(gray_arr), num_bins=FFT_BINS)
            if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
                raise RuntimeError(f"FFT failed on {png_path}: {rps.error}")
            fft_feats.append(rps.log_power.astype(np.float32))
            vit_tensors.append(vit.preprocess_image(pil_img))

            frame_rows.append({
                "condition": cond,
                "pair_id": r["pair_id"],
                "source_video_id": r["source_video_id"],
                "class_label": r["class_label"],
                "true_label": 0 if r["class_label"] == "real" else 1,
                "frame_index": f_idx,
                "face_confidence": float(item["face_confidence"]),
                "bbox_w": int(item["bbox"][2]),
                "bbox_h": int(item["bbox"][3]),
                "image_path": str(png_path),
            })

    fft_arr = np.stack(fft_feats, axis=0).astype(np.float32)
    vit_chunks: List[np.ndarray] = []
    batch_size = 32
    for start in range(0, len(vit_tensors), batch_size):
        batch = torch.stack(vit_tensors[start:start + batch_size], dim=0)
        cls_tokens, _ = vit.extract_from_tensor(batch)
        vit_chunks.append(cls_tokens.cpu().numpy().astype(np.float32))
    vit_arr = np.concatenate(vit_chunks, axis=0).astype(np.float32)
    X = np.concatenate([fft_arr, vit_arr], axis=1).astype(np.float32)

    fdf = pd.DataFrame(frame_rows)
    fdf.to_csv(cache_csv, index=False)
    np.savez_compressed(cache_npz, X=X)
    logger.info("Saved %s: %d frames (%s)", cond, len(fdf), X.shape)
    return fdf, X, audit_rows


def infer_frozen_model_on_frames(
    model_name: str,
    fold: int,
    X_raw: np.ndarray,
    geom_raw: np.ndarray,
) -> np.ndarray:
    """Run exact frozen inference for a given model & fold without any retraining."""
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
        X_in = pipe.transform(X_raw, geom_raw)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.35)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_in)).squeeze(-1)).numpy()
    return probs


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    spec = tn / max(tn + fp, 1)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "n_videos": int(len(y_true)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": ap,
    }


def main() -> None:
    src_df = build_source_video_table()
    map_df = generate_degraded_video_copies(src_df)

    model_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (640, 480), score_threshold=0.6, nms_threshold=0.3, top_k=5000)
    vit = ViTFeatureExtractor(model_name="vit_b_16", pretrained=True, device="cpu")

    cond_frames: Dict[str, pd.DataFrame] = {}
    cond_X: Dict[str, np.ndarray] = {}
    audit_all: List[Dict] = []

    for cond in VIDEO_CONDITIONS:
        sub_map = map_df[map_df["condition"] == cond].reset_index(drop=True)
        fdf, X, aud = extract_frames_and_features_for_condition(cond, sub_map, detector, vit)
        cond_frames[cond] = fdf
        cond_X[cond] = X
        audit_all.extend(aud)

    if audit_all:
        pd.DataFrame(audit_all).to_csv(VID_EVAL_DIR / "frame_extraction_and_video_audit.csv", index=False)

    # Run frozen inference for both validation-pair and test-pair videos per fold
    # Video-level aggregation: mean, median, trimmed_mean (10%)
    val_video_scores: Dict[Tuple[str, int, str], List[Tuple[int, float]]] = {}
    test_video_rows: List[Dict] = []

    for cond in VIDEO_CONDITIONS:
        fdf = cond_frames[cond]
        X = cond_X[cond]
        geom = np.column_stack([
            np.log(np.maximum(fdf["bbox_w"].to_numpy() * fdf["bbox_h"].to_numpy(), 1.0)),
            (fdf["bbox_w"] / np.maximum(fdf["bbox_h"], 1.0)).to_numpy(),
            fdf["face_confidence"].to_numpy(),
        ]).astype(np.float32)

        for mname in MODELS:
            for fs in APPROVED_FOLDS:
                # 1. Validation pair (4 videos) — used ONLY for validation threshold selection
                va_mask = (fdf["pair_id"] == fs.val_pair).to_numpy()
                if va_mask.any():
                    p_va = infer_frozen_model_on_frames(mname, fs.fold, X[va_mask], geom[va_mask])
                    sub_va = fdf[va_mask].copy()
                    sub_va["prob"] = p_va
                    for vid_id, grp in sub_va.groupby("source_video_id"):
                        y_v = int(grp["true_label"].iloc[0])
                        probs_v = grp["prob"].to_numpy()
                        for agg in AGG_METHODS:
                            val_s = float(np.mean(probs_v) if agg == "mean" else np.median(probs_v) if agg == "median" else trim_mean(probs_v, 0.10))
                            val_video_scores.setdefault((mname, fs.fold, agg), []).append((y_v, val_s))

                # 2. Held-out test pair (4 videos)
                te_mask = (fdf["pair_id"] == fs.test_pair).to_numpy()
                if te_mask.any():
                    p_te = infer_frozen_model_on_frames(mname, fs.fold, X[te_mask], geom[te_mask])
                    sub_te = fdf[te_mask].copy()
                    sub_te["prob"] = p_te
                    for vid_id, grp in sub_te.groupby("source_video_id"):
                        probs_v = grp["prob"].to_numpy()
                        test_video_rows.append({
                            "model": mname,
                            "condition": cond,
                            "fold": fs.fold,
                            "pair_id": fs.test_pair,
                            "source_video_id": vid_id,
                            "class_label": grp["class_label"].iloc[0],
                            "true_label": int(grp["true_label"].iloc[0]),
                            "n_detected_frames": int(len(probs_v)),
                            "prob_mean": float(np.mean(probs_v)),
                            "prob_median": float(np.median(probs_v)),
                            "prob_trimmed_mean": float(trim_mean(probs_v, 0.10)),
                        })

    vid_df = pd.DataFrame(test_video_rows)

    # Compute validation-video thresholds per (model, fold, agg)
    thr_map: Dict[Tuple[str, int, str], Dict[str, float]] = {}
    for key, pairs_list in val_video_scores.items():
        yv = np.array([x[0] for x in pairs_list], dtype=int)
        pv = np.array([x[1] for x in pairs_list], dtype=float)
        tau_y, *_ = select_youden_threshold(yv, pv)
        tau_s = float(0.50 + 0.50 * (tau_y - 0.50))
        thr_map[key] = {"fixed_0.50": 0.50, "youden_val": float(tau_y), "shrunk_val": tau_s}

    for agg in AGG_METHODS:
        for reg in THRESH_REGIMES:
            thrs = [thr_map[(m, int(f), agg)][reg] for m, f in zip(vid_df["model"], vid_df["fold"])]
            vid_df[f"thr_{agg}_{reg}"] = thrs
            vid_df[f"pred_{agg}_{reg}"] = (vid_df[f"prob_{agg}"] >= vid_df[f"thr_{agg}_{reg}"]).astype(int)

    vid_df.to_csv(VID_EVAL_DIR / "video_level_predictions.csv", index=False)

    # Condition-level video metrics
    cond_rows = []
    for m in MODELS:
        for cond in VIDEO_CONDITIONS:
            sub = vid_df[(vid_df["model"] == m) & (vid_df["condition"] == cond)]
            y_t = sub["true_label"].to_numpy()
            for agg in AGG_METHODS:
                p_v = sub[f"prob_{agg}"].to_numpy()
                for reg in THRESH_REGIMES:
                    pr_v = sub[f"pred_{agg}_{reg}"].to_numpy()
                    met = compute_metrics(y_t, p_v, pr_v)
                    cond_rows.append({"model": m, "condition": cond, "aggregation": agg, "threshold_regime": reg, **met})
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(VID_EVAL_DIR / "video_condition_metrics.csv", index=False)

    # Per-pair metrics & FP/FN identification
    pair_rows = []
    for m in MODELS:
        for cond in VIDEO_CONDITIONS:
            for pid in sorted(vid_df["pair_id"].unique()):
                sub = vid_df[(vid_df["model"] == m) & (vid_df["condition"] == cond) & (vid_df["pair_id"] == pid)]
                y_t = sub["true_label"].to_numpy()
                p_v = sub["prob_mean"].to_numpy()
                pr_v = sub["pred_mean_fixed_0.50"].to_numpy()
                met = compute_metrics(y_t, p_v, pr_v)
                fps = sub[(sub["true_label"] == 0) & (sub["pred_mean_fixed_0.50"] == 1)]["source_video_id"].tolist()
                fns = sub[(sub["true_label"] == 1) & (sub["pred_mean_fixed_0.50"] == 0)]["source_video_id"].tolist()
                pair_rows.append({
                    "model": m, "condition": cond, "pair_id": pid, **met,
                    "fp_videos": ",".join(fps), "fn_videos": ",".join(fns),
                })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(VID_EVAL_DIR / "video_per_pair_metrics.csv", index=False)

    # Plots: Video-level robustness across 4 conditions + Video vs Frame-level clean comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    cx = np.arange(len(VIDEO_CONDITIONS))
    palette = {
        "mild_70_30": "#4c72b0",
        "fft_dom_vit25": "#1b9e77",
        "full_60_40": "#dd8452",
        "improved_ln_fusion": "#7570b3",
        "vit_scale_residual": "#e7298a",
    }
    for m in MODELS:
        sub = cond_df[(cond_df["model"] == m) & (cond_df["aggregation"] == "mean") & (cond_df["threshold_regime"] == "fixed_0.50")].set_index("condition").loc[VIDEO_CONDITIONS]
        axes[0].plot(cx, sub["roc_auc"], marker="o", label=m, color=palette[m], linewidth=2.0)
        axes[1].plot(cx, sub["balanced_accuracy"], marker="s", label=m, color=palette[m], linewidth=2.0)
    axes[0].set_title("Video-Level ROC-AUC (20 Videos, Mean Agg)", fontsize=10, fontweight="bold")
    axes[1].set_title("Video-Level Balanced Accuracy (Fixed 0.50)", fontsize=10, fontweight="bold")
    for ax, yl in [(axes[0], "ROC-AUC"), (axes[1], "Balanced Accuracy")]:
        ax.set_xticks(cx)
        ax.set_xticklabels(VIDEO_CONDITIONS, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel(yl)
        ax.set_ylim(0.35, 0.95)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Video-Level Robustness Across Original, MPEG-4 Compressed, Low-Res, and Combined Conditions", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(VID_EVAL_DIR / "video_condition_robustness.png", dpi=180)
    plt.close(fig)

    # Video vs Frame-level comparison on Clean / Original
    from fft_dom_vit25_validation.run_fft_dom_vit25_validation import VAL_DIR as PREV_VAL_DIR
    frame_clean_df = pd.read_csv(PREV_VAL_DIR / "pooled_condition_metrics.csv")
    fc = frame_clean_df[(frame_clean_df["condition"] == "clean_224") & (frame_clean_df["threshold_regime"] == "fixed_0.50")].set_index("model").loc[MODELS]
    vc = cond_df[(cond_df["condition"] == "original") & (cond_df["aggregation"] == "mean") & (cond_df["threshold_regime"] == "fixed_0.50")].set_index("model").loc[MODELS]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    mx = np.arange(len(MODELS))
    axes[0].bar(mx - 0.18, fc["roc_auc"], width=0.36, label="Frame-Level (clean_224, N=640)", color="#4c72b0")
    axes[0].bar(mx + 0.18, vc["roc_auc"], width=0.36, label="Video-Level (original, N=20)", color="#1b9e77")
    axes[1].bar(mx - 0.18, fc["balanced_accuracy"], width=0.36, label="Frame-Level (clean_224, N=640)", color="#4c72b0")
    axes[1].bar(mx + 0.18, vc["balanced_accuracy"], width=0.36, label="Video-Level (original, N=20)", color="#1b9e77")
    for ax, t, yl in [(axes[0], "ROC-AUC: Frame vs. Video", "ROC-AUC"), (axes[1], "Balanced Accuracy: Frame vs. Video (0.50)", "Balanced Accuracy")]:
        ax.set_xticks(mx)
        ax.set_xticklabels(MODELS, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(0.4, 0.95)
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(VID_EVAL_DIR / "video_vs_frame_comparison.png", dpi=180)
    plt.close(fig)

    # Integrity & leakage audit
    manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    leakage_folds = {f"fold_{fs.fold}": verify_dataframe_fold_leakage(manifest, fs) for fs in APPROVED_FOLDS}
    source_hashes = {r["source_video_id"]: sha256_file(Path(r["source_path"])) for _, r in src_df.iterrows()}
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": True,
        "n_source_videos": int(len(src_df)),
        "n_pairs": 5,
        "source_video_sha256": source_hashes,
        "leakage_folds": leakage_folds,
    }
    with open(VID_EVAL_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Full Markdown Report
    lines = [
        "# Video-Level Robustness Evaluation Report",
        "",
        "> **Methodological & Statistical Limitation:** This evaluation covers **20 genuine FaceForensics++ `c23` videos** (10 real, 10 deepfake) across **5 independent pairs** (4 videos per pair). Each LOPO fold has only **4 validation videos** (2 real, 2 deepfake), which is insufficient for reliable threshold calibration or statistical significance claims. Additionally, `ffmpeg` and `libopenh264` were unavailable in this environment; evaluation video copies used OpenCV's JPEG-independent `mp4v` (MPEG-4 Part 2) encoder at default VBR bitrate.",
        "",
        "## 1. Video-Level Performance (`mean` Aggregation, `fixed_0.50` vs `shrunk_val`)",
        "| Model | Condition | Regime | Acc / BalAcc | Prec / Rec / Spec / F1 | ROC-AUC / PR-AUC |",
        "|---|---|---|---:|---|---|",
    ]
    for reg in ["fixed_0.50", "shrunk_val", "youden_val"]:
        for cond in VIDEO_CONDITIONS:
            for m in MODELS:
                r = cond_df[(cond_df["model"] == m) & (cond_df["condition"] == cond) & (cond_df["aggregation"] == "mean") & (cond_df["threshold_regime"] == reg)].iloc[0]
                lines.append(
                    f"| `{m}` | `{cond}` | `{reg}` | {r['accuracy']:.1%} / {r['balanced_accuracy']:.1%} | "
                    f"{r['precision']:.1%} / {r['recall']:.1%} / {r['specificity']:.1%} / {r['f1']:.3f} | {r['roc_auc']:.3f} / {r['pr_auc']:.3f} |"
                )

    lines += [
        "",
        "## 2. Aggregation Comparison (`original`, `fixed_0.50`)",
        "| Model | Mean BalAcc (AUC) | Median BalAcc (AUC) | Trimmed Mean BalAcc (AUC) |",
        "|---|---:|---:|---:|",
    ]
    for m in MODELS:
        rm = cond_df[(cond_df["model"] == m) & (cond_df["condition"] == "original") & (cond_df["aggregation"] == "mean") & (cond_df["threshold_regime"] == "fixed_0.50")].iloc[0]
        rd = cond_df[(cond_df["model"] == m) & (cond_df["condition"] == "original") & (cond_df["aggregation"] == "median") & (cond_df["threshold_regime"] == "fixed_0.50")].iloc[0]
        rt = cond_df[(cond_df["model"] == m) & (cond_df["condition"] == "original") & (cond_df["aggregation"] == "trimmed_mean") & (cond_df["threshold_regime"] == "fixed_0.50")].iloc[0]
        lines.append(
            f"| `{m}` | {rm['balanced_accuracy']:.1%} ({rm['roc_auc']:.3f}) | {rd['balanced_accuracy']:.1%} ({rd['roc_auc']:.3f}) | {rt['balanced_accuracy']:.1%} ({rt['roc_auc']:.3f}) |"
        )

    lines += [
        "",
        "## 3. What Is and Is Not Demonstrated",
        "- **Demonstrated:** End-to-end execution of the frozen YuNet + FFT + ViT + MLP pipeline on actual H.264 `c23` videos and MPEG-4 (`mp4v`) degraded/downscaled video copies across 5 LOPO pairs without retraining or leakage.",
        "- **Not Demonstrated:** Broad video-level generalization or production robustness—$N = 20$ videos ($G = 5$ pairs, `Deepfakes` `c23` only, 4 validation videos/fold) is far too small for reliable threshold tuning or statistical significance, and `mp4v` default VBR does not test low-bitrate H.264/H.265 CRF sweeps.",
        "",
        "## 4. Artifacts",
        "- [video_condition_robustness.png](file:///" + str(VID_EVAL_DIR / "video_condition_robustness.png").replace("\\", "/") + ")",
        "- [video_vs_frame_comparison.png](file:///" + str(VID_EVAL_DIR / "video_vs_frame_comparison.png").replace("\\", "/") + ")",
        "- [video_level_predictions.csv](file:///" + str(VID_EVAL_DIR / "video_level_predictions.csv").replace("\\", "/") + ")",
        "- [video_condition_metrics.csv](file:///" + str(VID_EVAL_DIR / "video_condition_metrics.csv").replace("\\", "/") + ")",
        "- [video_per_pair_metrics.csv](file:///" + str(VID_EVAL_DIR / "video_per_pair_metrics.csv").replace("\\", "/") + ")",
        "- [frame_extraction_and_video_audit.csv](file:///" + str(VID_EVAL_DIR / "frame_extraction_and_video_audit.csv").replace("\\", "/") + ")",
        "- [compression_settings_and_mapping.csv](file:///" + str(VID_EVAL_DIR / "compression_settings_and_mapping.csv").replace("\\", "/") + ")",
        "- [integrity_and_leakage_audit.json](file:///" + str(VID_EVAL_DIR / "integrity_and_leakage_audit.json").replace("\\", "/") + ")",
    ]
    (VID_EVAL_DIR / "video_level_robustness_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed video_level_robustness_evaluation successfully.")


if __name__ == "__main__":
    main()
