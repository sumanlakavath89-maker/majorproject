"""
Stage 33D — Frozen Model Group Image Evaluation.

Evaluates all six frozen model families (legacy, improved_ln_fusion, mild_70_30,
full_60_40, fft_dom_vit25, vit_scale_residual) on the verified Stage 33C
leak-free group image dataset at fixed threshold = 0.50.

Strict Guarantees:
- Zero retraining, zero threshold tuning, zero modifications to checkpoints/scalers/Stage 33C files.
- Uses GroupPhotoDeepfakeDetector's exact YuNet detection (0.60, fallback 0.45) and 224x224 LANCZOS crop contract.
- Evaluates synthetic base (50), synthetic degraded (60), clean natural controls (6),
  crowded natural exploratory (6), and zero-face controls (5) separately.
- Computes 2,000-replicate identity-clustered 95% confidence intervals.
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RESULTS_DIR = Path(__file__).resolve().parent
GROUP_EVAL_DIR = RESULTS_DIR.parent
PROJECT_ROOT = GROUP_EVAL_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from degradation_aware_evaluation.run_degradation_aware_lopo import prepare_balanced_matrix
from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS
from fusion.model import MultimodalFusionClassifier
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from inference.group_photo_inference import FALLBACK_THRESHOLD, MIN_FACE_DIM
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "FeatureTransformPipeline"):
    setattr(sys.modules["__main__"], "FeatureTransformPipeline", FeatureTransformPipeline)

FIXED_THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 2000
SEED = 42

MODELS = [
    "legacy",
    "improved_ln_fusion",
    "mild_70_30",
    "full_60_40",
    "fft_dom_vit25",
    "vit_scale_residual",
]
CLEAN_NATURAL_IDS = {"nat_group_02", "nat_group_04", "nat_group_05", "nat_group_06", "nat_group_08", "nat_group_10"}
CROWDED_NATURAL_IDS = {"nat_group_01", "nat_group_03", "nat_group_07", "nat_group_09", "nat_group_11", "nat_group_12"}

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage33D")


def compute_iou_xywh(a: List[int], b: List[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = max(0, aw) * max(0, ah) + max(0, bw) * max(0, bh) - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections_to_gt(det_boxes: List[List[int]], gt_faces: List[Dict], iou_thresh: float = 0.50) -> Tuple[Dict[int, int], int, int]:
    """Greedy IoU matching. Returns (det_idx -> gt_idx, unmatched_det_fp, unmatched_gt_fn)."""
    pairs = []
    for di, db in enumerate(det_boxes):
        for gi, gf in enumerate(gt_faces):
            iou = compute_iou_xywh(db, gf["bbox_xywh"])
            if iou >= iou_thresh:
                pairs.append((iou, di, gi))
    pairs.sort(reverse=True)
    used_d, used_g = set(), set()
    matches: Dict[int, int] = {}
    for _, di, gi in pairs:
        if di not in used_d and gi not in used_g:
            used_d.add(di)
            used_g.add(gi)
            matches[di] = gi
    return matches, len(det_boxes) - len(used_d), len(gt_faces) - len(used_g)


def detect_and_extract_all(manifest: List[Dict]) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run YuNet + 224x224 LANCZOS + 926D FFT/ViT extraction once across all 127 images."""
    feat_cache = RESULTS_DIR / "group_detected_features.npz"
    face_csv = RESULTS_DIR / "group_detected_faces.csv"
    scene_det_csv = RESULTS_DIR / "group_scene_detection_audit.csv"
    if feat_cache.exists() and face_csv.exists() and scene_det_csv.exists():
        with np.load(feat_cache, allow_pickle=False) as d:
            return pd.read_csv(scene_det_csv), pd.read_csv(face_csv), d["X"].astype(np.float32)

    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    vit = ViTFeatureExtractor(device="cpu")

    scene_rows: List[Dict] = []
    face_rows: List[Dict] = []
    fft_list: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    for entry in manifest:
        img_bgr = cv2.imread(entry["image_path"])
        if img_bgr is None:
            raise RuntimeError(f"Unreadable image: {entry['image_path']}")
        ih, iw = img_bgr.shape[:2]

        detector = cv2.FaceDetectorYN_create(str(yunet_path), "", (iw, ih), score_threshold=0.60)
        _, raw_faces = detector.detect(img_bgr)
        used_fallback = False
        if raw_faces is None or len(raw_faces) == 0:
            detector.setScoreThreshold(FALLBACK_THRESHOLD)
            _, raw_faces = detector.detect(img_bgr)
            used_fallback = raw_faces is not None and len(raw_faces) > 0

        det_records = []
        if raw_faces is not None:
            for f in raw_faces:
                x, y, w, h = f[0:4].astype(int)
                x = max(0, x)
                y = max(0, y)
                w = min(int(w), iw - x)
                h = min(int(h), ih - y)
                if w > 0 and h > 0:
                    det_records.append({"bbox": [x, y, w, h], "conf": float(f[-1])})
        det_records.sort(key=lambda r: r["bbox"][2] * r["bbox"][3], reverse=True)

        # Crop each detected face (25% margin, min 20px)
        kept_dets = []
        skipped_small = 0
        for dr in det_records:
            x, y, w, h = dr["bbox"]
            mx, my = int(w * 0.25), int(h * 0.25)
            x1, y1 = max(0, x - mx), max(0, y - my)
            x2, y2 = min(iw, x + w + mx), min(ih, y + h + my)
            crop_bgr = img_bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0 or crop_bgr.shape[0] < MIN_FACE_DIM or crop_bgr.shape[1] < MIN_FACE_DIM:
                skipped_small += 1
                continue
            pil_crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).resize((224, 224), Image.Resampling.LANCZOS)
            gray_arr = np.asarray(pil_crop.convert("L"), dtype=np.float64) / 255.0
            rps = compute_radial_power_spectrum(compute_2d_fft(gray_arr), num_bins=FFT_BINS)
            if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
                raise RuntimeError(f"FFT failed on {entry['image_id']}")
            fft_list.append(rps.log_power.astype(np.float32))
            vit_tensors.append(vit.preprocess_image(pil_crop))
            kept_dets.append(dr)

        matches, fp_det, fn_det = match_detections_to_gt([d["bbox"] for d in kept_dets], entry["faces"])

        cohort = entry["category"]
        if cohort == "natural_real_control":
            cohort = "natural_clean" if entry["image_id"] in CLEAN_NATURAL_IDS else "natural_crowded_exploratory"

        scene_rows.append({
            "image_id": entry["image_id"],
            "cohort": cohort,
            "scene_type": entry["scene_type"],
            "density_tier": entry["density_tier"],
            "degradation": entry["degradation"],
            "n_faces_gt": entry["n_faces_gt"],
            "n_faces_detected_raw": len(det_records),
            "n_faces_analyzed": len(kept_dets),
            "n_faces_skipped_small": skipped_small,
            "used_fallback_045": used_fallback,
            "matched_tp_det": len(matches),
            "false_alarm_fp_det": fp_det,
            "missed_fn_det": fn_det,
        })

        for di, dr in enumerate(kept_dets):
            gi = matches.get(di)
            gt = entry["faces"][gi] if gi is not None else None
            bx, by, bw, bh = dr["bbox"]
            face_rows.append({
                "image_id": entry["image_id"],
                "cohort": cohort,
                "scene_type": entry["scene_type"],
                "density_tier": entry["density_tier"],
                "degradation": entry["degradation"],
                "det_index": di,
                "det_conf": dr["conf"],
                "bbox_area": float(bw * bh),
                "bbox_aspect": float(bw / max(bh, 1)),
                "matched_gt": gi is not None,
                "gt_label": gt["label"] if gt else "UNMATCHED",
                "true_label": (1 if gt["label"] == "DEEPFAKE" else 0) if gt else -1,
                "identity_group": gt["identity_group"] if gt else f"unmatched_{entry['image_id']}",
                "source_video_id": gt["source_video_id"] if gt else "UNMATCHED",
            })

    fft_arr = np.stack(fft_list, axis=0).astype(np.float32)
    vit_chunks = []
    for s in range(0, len(vit_tensors), 32):
        cls_tok, _ = vit.extract_from_tensor(torch.stack(vit_tensors[s:s + 32], dim=0))
        vit_chunks.append(cls_tok.cpu().numpy().astype(np.float32))
    X = np.concatenate([fft_arr, np.concatenate(vit_chunks, axis=0)], axis=1).astype(np.float32)
    assert X.shape[1] == 926 and np.isfinite(X).all()

    s_df = pd.DataFrame(scene_rows)
    f_df = pd.DataFrame(face_rows)
    s_df.to_csv(scene_det_csv, index=False)
    f_df.to_csv(face_csv, index=False)
    np.savez_compressed(feat_cache, X=X)
    logger.info("Extracted %d analyzed faces across %d images (X=%s).", len(f_df), len(s_df), X.shape)
    return s_df, f_df, X


def predict_frozen_model(model_name: str, X_raw: np.ndarray, geom_log: np.ndarray) -> np.ndarray:
    """Run frozen inference (single checkpoint for legacy; 5-fold ensemble for 5-fold models)."""
    if model_name == "legacy":
        ckpt = torch.load(PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        with open(PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        X_in = scaler.transform(X_raw).astype(np.float32)
        model = MultimodalFusionClassifier(
            in_features=ckpt.get("in_features", 926),
            hidden_dims=tuple(ckpt.get("hidden_dims", (256, 64))),
            dropout=ckpt.get("dropout", 0.3),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.from_numpy(X_in)).squeeze(-1)).numpy()

    fold_probs = []
    for fold in range(1, 6):
        if model_name in ("mild_70_30", "full_60_40"):
            base = PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / model_name / f"fold_{fold}" / "checkpoints"
            ckpt_p, sc_p = base / "model.pt", base / "scalers.pkl"
            with open(sc_p, "rb") as f:
                sc = pickle.load(f)
            X_in = prepare_balanced_matrix(X_raw, sc["sc_fft"], sc["sc_vit"])
        elif model_name == "improved_ln_fusion":
            base = PROJECT_ROOT / "improved_lopo_evaluation" / "folds" / f"fold_{fold}" / "checkpoints"
            ckpt_p, sc_p = base / "improved_ln_fusion.pt", base / "scalers.pkl"
            with open(sc_p, "rb") as f:
                sc = pickle.load(f)
            X_in = prepare_balanced_matrix(X_raw, sc["sc_norm_fft"], sc["sc_norm_vit"])
        elif model_name in ("fft_dom_vit25", "vit_scale_residual"):
            base = PROJECT_ROOT / "vit_debiasing_fusion_experiment" / "folds" / model_name / f"fold_{fold}"
            ckpt_p, pipe_p = base / "model.pt", base / "pipeline.pkl"
            with open(pipe_p, "rb") as f:
                pipe = pickle.load(f)
            X_in = pipe.transform(X_raw, geom_log)
        else:
            raise ValueError(model_name)

        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.35)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        with torch.no_grad():
            fold_probs.append(torch.sigmoid(model(torch.from_numpy(X_in)).squeeze(-1)).numpy())
    return np.mean(np.stack(fold_probs, axis=0), axis=0)


def fast_roc_pr(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-y_prob, kind="mergesort")
    y_s, p_s = y_true[order], y_prob[order]
    tps = np.cumsum(y_s == 1)
    fps = np.cumsum(y_s == 0)
    distinct = np.r_[np.where(np.diff(p_s))[0], len(y_s) - 1]
    tps_d, fps_d = tps[distinct], fps[distinct]
    prec = tps_d / (tps_d + fps_d)
    rec = tps_d / n_pos
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    tpr = np.r_[0.0, tps_d / n_pos]
    fpr = np.r_[0.0, fps_d / n_neg]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return auc, ap


def face_metrics_with_cluster_ci(df: pd.DataFrame, prob_col: str) -> Dict:
    y = df["true_label"].to_numpy()
    p = df[prob_col].to_numpy()
    pred = (p >= FIXED_THRESHOLD).astype(int)
    pos = y == 1
    tp = int(np.sum((pred == 1) & pos))
    fn = int(np.sum((pred == 0) & pos))
    fp = int(np.sum((pred == 1) & (~pos)))
    tn = int(np.sum((pred == 0) & (~pos)))
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    auc, ap = fast_roc_pr(y, p)

    # 2,000-replicate bootstrap clustered by identity_group
    rng = np.random.default_rng(SEED)
    clusters = [(g["true_label"].to_numpy(), g[prob_col].to_numpy()) for _, g in df.groupby("identity_group")]
    n_c = len(clusters)
    b_bal, b_auc, b_fpr = [], [], []
    if n_c >= 2:
        for _ in range(BOOTSTRAP_REPLICATES):
            idxs = rng.integers(0, n_c, size=n_c)
            yb = np.concatenate([clusters[i][0] for i in idxs])
            pb = np.concatenate([clusters[i][1] for i in idxs])
            prb = pb >= FIXED_THRESHOLD
            pb_pos = yb == 1
            tpb = float(np.sum(prb & pb_pos))
            fnb = float(np.sum((~prb) & pb_pos))
            fpb = float(np.sum(prb & (~pb_pos)))
            tnb = float(np.sum((~prb) & (~pb_pos)))
            b_bal.append(0.5 * (tpb / max(tpb + fnb, 1.0) + tnb / max(tnb + fpb, 1.0)))
            b_fpr.append(fpb / max(fpb + tnb, 1.0))
            ab, _ = fast_roc_pr(yb, pb)
            if np.isfinite(ab):
                b_auc.append(ab)

    def _ci(arr):
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) else (float("nan"), float("nan"))

    bal_ci = _ci(b_bal)
    auc_ci = _ci(b_auc)
    fpr_ci = _ci(b_fpr)
    return {
        "n_faces": int(len(y)),
        "n_identity_clusters": int(n_c),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": ap,
        "fpr": float(fpr),
        "fnr": float(fnr),
        "bal_acc_ci95_low": bal_ci[0],
        "bal_acc_ci95_high": bal_ci[1],
        "roc_auc_ci95_low": auc_ci[0],
        "roc_auc_ci95_high": auc_ci[1],
        "fpr_ci95_low": fpr_ci[0],
        "fpr_ci95_high": fpr_ci[1],
    }


def main() -> None:
    manifest = json.load(open(GROUP_EVAL_DIR / "group_gt_manifest.json", encoding="utf-8"))
    scene_det_df, face_df, X = detect_and_extract_all(manifest)

    geom_log = np.column_stack([
        np.log(np.maximum(face_df["bbox_area"].to_numpy(), 1.0)),
        face_df["bbox_aspect"].to_numpy(),
        face_df["det_conf"].to_numpy(),
    ]).astype(np.float32)

    for m in MODELS:
        face_df[f"{m}_prob"] = predict_frozen_model(m, X, geom_log)

    # Detection metrics by cohort / tier / degradation
    det_rows = []
    for label_k, grp_df in [
        ("cohort:synthetic_base", scene_det_df[scene_det_df["cohort"] == "synthetic_base"]),
        ("cohort:synthetic_degraded", scene_det_df[scene_det_df["cohort"] == "synthetic_degraded"]),
        ("cohort:natural_clean", scene_det_df[scene_det_df["cohort"] == "natural_clean"]),
        ("cohort:natural_crowded_exploratory", scene_det_df[scene_det_df["cohort"] == "natural_crowded_exploratory"]),
        ("cohort:zero_face_control", scene_det_df[scene_det_df["cohort"] == "zero_face_control"]),
        *[("base_tier:" + t, scene_det_df[(scene_det_df["cohort"] == "synthetic_base") & (scene_det_df["density_tier"] == t)]) for t in ["2-5", "6-10", "10+"]],
        *[("deg:" + d, scene_det_df[(scene_det_df["cohort"] == "synthetic_degraded") & (scene_det_df["degradation"] == d)]) for d in ["small_face", "blur", "occlusion", "jpeg_q75", "jpeg_q50", "jpeg_q30"]],
    ]:
        gt_f = int(grp_df["n_faces_gt"].sum())
        an_f = int(grp_df["n_faces_analyzed"].sum())
        tp_d = int(grp_df["matched_tp_det"].sum())
        fp_d = int(grp_df["false_alarm_fp_det"].sum())
        fn_d = int(grp_df["missed_fn_det"].sum())
        det_rows.append({
            "slice": label_k,
            "n_images": int(len(grp_df)),
            "gt_faces": gt_f,
            "analyzed_faces": an_f,
            "matched_tp_det": tp_d,
            "false_alarm_fp_det": fp_d,
            "missed_fn_det": fn_d,
            "det_precision": tp_d / max(an_f, 1),
            "det_recall": tp_d / max(gt_f, 1),
            "missed_face_rate": fn_d / max(gt_f, 1),
        })
    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(RESULTS_DIR / "stage33d_detection_metrics.csv", index=False)

    # Matched face-level metrics on synthetic_base, synthetic_degraded, tiers, and degradations
    matched_syn = face_df[(face_df["matched_gt"]) & (face_df["cohort"].isin(["synthetic_base", "synthetic_degraded"]))].copy()
    face_slices = [
        ("synthetic_base", matched_syn[matched_syn["cohort"] == "synthetic_base"]),
        ("synthetic_degraded", matched_syn[matched_syn["cohort"] == "synthetic_degraded"]),
        *[("base_tier:" + t, matched_syn[(matched_syn["cohort"] == "synthetic_base") & (matched_syn["density_tier"] == t)]) for t in ["2-5", "6-10", "10+"]],
        *[("deg:" + d, matched_syn[(matched_syn["cohort"] == "synthetic_degraded") & (matched_syn["degradation"] == d)]) for d in ["small_face", "blur", "occlusion", "jpeg_q75", "jpeg_q50", "jpeg_q30"]],
    ]
    f_metric_rows = []
    for sname, sdf in face_slices:
        if len(sdf) == 0:
            continue
        for m in MODELS:
            f_metric_rows.append({"slice": sname, "model": m, **face_metrics_with_cluster_ci(sdf, f"{m}_prob")})
    f_metrics_df = pd.DataFrame(f_metric_rows)
    f_metrics_df.to_csv(RESULTS_DIR / "stage33d_face_metrics.csv", index=False)

    # Scene-level metrics
    scene_eval_rows = []
    for _, sr in scene_det_df.iterrows():
        img_id = sr["image_id"]
        sub_f = face_df[face_df["image_id"] == img_id]
        row_out = {k: sr[k] for k in ["image_id", "cohort", "scene_type", "density_tier", "degradation", "n_faces_analyzed"]}
        for m in MODELS:
            if len(sub_f) == 0:
                row_out[f"{m}_verdict"] = "INDETERMINATE"
            else:
                row_out[f"{m}_verdict"] = "DEEPFAKE" if (sub_f[f"{m}_prob"] >= FIXED_THRESHOLD).any() else "REAL"
        scene_eval_rows.append(row_out)
    scene_eval_df = pd.DataFrame(scene_eval_rows)
    scene_eval_df.to_csv(RESULTS_DIR / "stage33d_scene_predictions.csv", index=False)

    scene_summary_rows = []
    for cohort_k in ["synthetic_base", "synthetic_degraded", "natural_clean", "natural_crowded_exploratory", "zero_face_control"]:
        sub = scene_eval_df[scene_eval_df["cohort"] == cohort_k]
        for m in MODELS:
            v = sub[f"{m}_verdict"]
            if cohort_k == "zero_face_control":
                scene_summary_rows.append({
                    "cohort": cohort_k, "model": m, "n_scenes": len(sub),
                    "indeterminate_rate": float((v == "INDETERMINATE").mean()),
                    "false_alarm_rate": float((v != "INDETERMINATE").mean()),
                })
                continue
            all_r = sub[sub["scene_type"].isin(["synthetic_all_real", "natural_all_real"])]
            all_f = sub[sub["scene_type"] == "synthetic_all_fake"]
            mix = sub[sub["scene_type"] == "synthetic_mixed"]
            gt_scene = np.where(sub["scene_type"].isin(["synthetic_all_real", "natural_all_real"]), "REAL", "DEEPFAKE")
            acc = float((v.to_numpy() == gt_scene).mean())
            scene_summary_rows.append({
                "cohort": cohort_k, "model": m, "n_scenes": len(sub),
                "scene_accuracy": acc,
                "all_real_fpr": float((all_r[f"{m}_verdict"] == "DEEPFAKE").mean()) if len(all_r) else float("nan"),
                "all_fake_fnr": float((all_f[f"{m}_verdict"] == "REAL").mean()) if len(all_f) else float("nan"),
                "mixed_scene_acc": float((mix[f"{m}_verdict"] == "DEEPFAKE").mean()) if len(mix) else float("nan"),
                "indeterminate_count": int((v == "INDETERMINATE").sum()),
            })
    scene_sum_df = pd.DataFrame(scene_summary_rows)
    scene_sum_df.to_csv(RESULTS_DIR / "stage33d_scene_metrics.csv", index=False)

    # Natural clean & crowded face-level FPR
    nat_rows = []
    for nat_cohort in ["natural_clean", "natural_crowded_exploratory"]:
        sub = face_df[face_df["cohort"] == nat_cohort]
        for m in MODELS:
            p = sub[f"{m}_prob"].to_numpy()
            nat_rows.append({
                "cohort": nat_cohort,
                "model": m,
                "n_analyzed_faces": int(len(sub)),
                "face_fpr": float((p >= FIXED_THRESHOLD).mean()),
                "mean_prob": float(p.mean()),
                "max_prob": float(p.max()),
            })
    pd.DataFrame(nat_rows).to_csv(RESULTS_DIR / "stage33d_natural_face_fpr.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sb = f_metrics_df[f_metrics_df["slice"] == "synthetic_base"].set_index("model").loc[MODELS]
    sd = f_metrics_df[f_metrics_df["slice"] == "synthetic_degraded"].set_index("model").loc[MODELS]
    x = np.arange(len(MODELS))
    w = 0.35
    axes[0].bar(x - w/2, sb["balanced_accuracy"], w, label="Synthetic Base (50)")
    axes[0].bar(x + w/2, sd["balanced_accuracy"], w, label="Synthetic Degraded (60)")
    axes[0].set_title("Per-Face Balanced Accuracy (Fixed 0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("_", "\n") for m in MODELS], fontsize=8)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w/2, sb["roc_auc"], w, label="Synthetic Base (50)")
    axes[1].bar(x + w/2, sd["roc_auc"], w, label="Synthetic Degraded (60)")
    axes[1].set_title("Per-Face ROC-AUC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace("_", "\n") for m in MODELS], fontsize=8)
    axes[1].set_ylim(0.4, 1.0)
    fig.suptitle("Stage 33D: Frozen Model Group Image Evaluation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage33d_model_comparison.png", dpi=150)
    plt.close(fig)

    logger.info("Stage 33D complete. Results saved to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
