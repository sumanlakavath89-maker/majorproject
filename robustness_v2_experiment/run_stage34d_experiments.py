"""
Stage 34D — Robustness V2 Controlled Training, Calibration & Locked Evaluation.

Trains E0_27grp, E1_blur, E2_small_scale, E3_combined, E4_25_75, E4_vit_only
across 5 identity-disjoint folds (27 groups, 3,456 clean frames), fits E5
validation-only scalar temperature scaling, and evaluates all models + B0
(mild_70_30) on:
  1. 27-group 5-fold OOF (N=3,456)
  2. Locked Stage 33C group test set (synthetic_base, synthetic_degraded, natural_clean)
  3. Locked Celeb-DF v2 external test set (518 videos)
  4. E6 LOW_QUALITY abstention & coverage diagnostic

All outputs saved exclusively under DeepfakeDetection/robustness_v2_experiment/results/.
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
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

V2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = V2_DIR.parent
RES_DIR = V2_DIR / "results"
CKPT_ROOT = RES_DIR / "checkpoints"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
    set_seed,
)

SEED = 42
FIXED_THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 2000

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage34D")


def build_feature_matrix(
    X_raw: np.ndarray,
    sc_fft: StandardScaler | None,
    sc_vit: StandardScaler | None,
    mode: str = "50_50",
    fit: bool = False,
) -> Tuple[np.ndarray, StandardScaler | None, StandardScaler]:
    """Build normalized feature matrix with train-only StandardScalers."""
    Xf_n, Xv_n = normalize_sample_modalities(X_raw)
    if fit:
        sc_vit = StandardScaler().fit(Xv_n)
        if mode != "vit_only":
            sc_fft = StandardScaler().fit(Xf_n)

    Xv_s = sc_vit.transform(Xv_n)
    if mode == "vit_only":
        return (Xv_s / np.sqrt(768.0)).astype(np.float32), None, sc_vit

    Xf_s = sc_fft.transform(Xf_n)
    if mode == "50_50":
        w_f, w_v = 1.0 / np.sqrt(158.0), 1.0 / np.sqrt(768.0)
    elif mode == "25_75":
        w_f, w_v = np.sqrt(0.5) / np.sqrt(158.0), np.sqrt(1.5) / np.sqrt(768.0)
    else:
        raise ValueError(mode)
    X_out = np.concatenate([Xf_s * w_f, Xv_s * w_v], axis=1).astype(np.float32)
    return X_out, sc_fft, sc_vit


def train_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    in_features: int,
    seed: int = SEED,
) -> Tuple[BalancedLayerNormFusionMLP, int]:
    set_seed(seed)
    model = BalancedLayerNormFusionMLP(in_features=in_features, hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()),
        batch_size=64,
        shuffle=True,
    )

    best_loss = float("inf")
    best_ep = 1
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience = 0

    X_va_t = torch.from_numpy(X_va).float()
    y_va_t = torch.from_numpy(y_va).float()

    for ep in range(1, 41):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t).squeeze(-1)
            va_loss = float(crit(va_logits, y_va_t).item())

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


def fit_temperature_val_only(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by NLL minimization strictly on validation logits."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    z = torch.from_numpy(logits_val).float()
    y = torch.from_numpy(y_val).float()
    crit = nn.BCEWithLogitsLoss()

    def _closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.2, 5.0)
        loss = crit(z / temp, y)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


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


def eval_with_cluster_ci(y: np.ndarray, p: np.ndarray, clusters: np.ndarray | None = None) -> Dict:
    pred = (p >= FIXED_THRESHOLD).astype(int)
    pos = y == 1
    tp = int(np.sum((pred == 1) & pos))
    fn = int(np.sum((pred == 0) & pos))
    fp = int(np.sum((pred == 1) & (~pos)))
    tn = int(np.sum((pred == 0) & (~pos)))
    auc, ap = fast_roc_pr(y, p)
    res = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": auc,
        "pr_auc": ap,
        "fpr": fp / max(fp + tn, 1),
        "fnr": fn / max(fn + tp, 1),
        "brier": float(brier_score_loss(y, np.clip(p, 0.0, 1.0))),
    }
    if clusters is not None:
        rng = np.random.default_rng(SEED)
        uniq = np.unique(clusters)
        grp_data = [(y[clusters == c], p[clusters == c]) for c in uniq]
        n_c = len(grp_data)
        b_bal, b_auc = [], []
        for _ in range(BOOTSTRAP_REPLICATES):
            idxs = rng.integers(0, n_c, size=n_c)
            yb = np.concatenate([grp_data[i][0] for i in idxs])
            pb = np.concatenate([grp_data[i][1] for i in idxs])
            prb = pb >= FIXED_THRESHOLD
            ppos = yb == 1
            tpb = float(np.sum(prb & ppos)); fnb = float(np.sum((~prb) & ppos))
            fpb = float(np.sum(prb & (~ppos))); tnb = float(np.sum((~prb) & (~ppos)))
            b_bal.append(0.5 * (tpb / max(tpb + fnb, 1.0) + tnb / max(tnb + fpb, 1.0)))
            ab, _ = fast_roc_pr(yb, pb)
            if np.isfinite(ab):
                b_auc.append(ab)
        res["bal_ci95_low"] = float(np.percentile(b_bal, 2.5))
        res["bal_ci95_high"] = float(np.percentile(b_bal, 97.5))
        res["auc_ci95_low"] = float(np.percentile(b_auc, 2.5))
        res["auc_ci95_high"] = float(np.percentile(b_auc, 97.5))
    return res


def compute_laplacian_blur_and_dim(manifest: List[Dict], face_df: pd.DataFrame) -> np.ndarray:
    """Compute min_dim and Laplacian variance per detected face for E6 quality gating."""
    path_map = {e["image_path"]: e for e in manifest}
    id_to_path = {e["image_id"]: e["image_path"] for e in manifest}
    is_low_q = np.zeros(len(face_df), dtype=bool)
    # Match using bbox_area & aspect -> simpler: re-read each image once and compute on bbox
    # Note: group_detected_faces.csv does not store [x,y,w,h], only bbox_area & aspect;
    # so we detect once or approximate min_dim = sqrt(bbox_area * bbox_aspect).
    # Wait: for Laplacian variance on natural_clean & synthetic_degraded, let's compute exact YuNet boxes per image!
    from preprocessing.video_dataset import ensure_yunet_model
    from inference.group_photo_inference import FALLBACK_THRESHOLD, MIN_FACE_DIM
    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")

    img_cache: Dict[str, List[bool]] = {}
    for img_id, grp in face_df.groupby("image_id", sort=False):
        img_bgr = cv2.imread(id_to_path[img_id])
        ih, iw = img_bgr.shape[:2]
        det = cv2.FaceDetectorYN_create(str(yunet_path), "", (iw, ih), score_threshold=0.60)
        _, raw_faces = det.detect(img_bgr)
        if raw_faces is None or len(raw_faces) == 0:
            det.setScoreThreshold(FALLBACK_THRESHOLD)
            _, raw_faces = det.detect(img_bgr)
        recs = []
        if raw_faces is not None:
            for f in raw_faces:
                x, y, w, h = f[0:4].astype(int)
                x, y = max(0, x), max(0, y)
                w, h = min(int(w), iw - x), min(int(h), ih - y)
                if w > 0 and h > 0:
                    recs.append((x, y, w, h))
        recs.sort(key=lambda r: r[2] * r[3], reverse=True)
        flags = []
        for x, y, w, h in recs:
            mx, my = int(w * 0.25), int(h * 0.25)
            x1, y1 = max(0, x - mx), max(0, y - my)
            x2, y2 = min(iw, x + w + mx), min(ih, y + h + my)
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < MIN_FACE_DIM or crop.shape[1] < MIN_FACE_DIM:
                continue
            lap = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            flags.append((min(w, h) < 32) or (lap < 50.0))
        img_cache[img_id] = flags

    for img_id, grp in face_df.groupby("image_id", sort=False):
        flags = img_cache[img_id]
        if len(flags) == len(grp):
            is_low_q[grp.index.to_numpy()] = flags
    return is_low_q


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(V2_DIR / "features" / "clean_27group_frames.csv")
    y_all = df["label_int"].to_numpy(dtype=np.int64)
    folds_json = json.load(open(V2_DIR / "folds_27group.json", encoding="utf-8"))

    with np.load(V2_DIR / "features" / "clean_27group_features.npz", allow_pickle=False) as d:
        X_clean = d["X"].astype(np.float32)
    with np.load(V2_DIR / "features" / "aug_e1_blur.npz", allow_pickle=False) as d:
        X_e1 = d["X"].astype(np.float32)
    with np.load(V2_DIR / "features" / "aug_e2_small_scale.npz", allow_pickle=False) as d:
        X_e2 = d["X"].astype(np.float32)
    with np.load(V2_DIR / "features" / "aug_e3_combined.npz", allow_pickle=False) as d:
        X_e3 = d["X"].astype(np.float32)

    experiments = [
        ("E0_27grp", None, "50_50"),
        ("E1_blur", X_e1, "50_50"),
        ("E2_small_scale", X_e2, "50_50"),
        ("E3_combined", X_e3, "50_50"),
        ("E4_25_75", X_e3, "25_75"),
        ("E4_vit_only", X_e3, "vit_only"),
    ]

    # Load locked Stage 33C test cache & Celeb-DF v2 cache
    s33_df = pd.read_csv(PROJECT_ROOT / "group_image_evaluation/stage33d_results/group_detected_faces.csv")
    with np.load(PROJECT_ROOT / "group_image_evaluation/stage33d_results/group_detected_features.npz", allow_pickle=False) as d:
        X_s33 = d["X"].astype(np.float32)

    celeb_df = pd.read_csv(PROJECT_ROOT / "external_dataset_evaluation/features/external_frames.csv")
    with np.load(PROJECT_ROOT / "external_dataset_evaluation/features/external_features.npz", allow_pickle=False) as d:
        X_celeb = d["X"].astype(np.float32)

    oof_rows = []
    s33_probs_map: Dict[str, np.ndarray] = {}
    celeb_probs_map: Dict[str, np.ndarray] = {}
    temp_map: Dict[str, List[float]] = {}

    for exp_name, X_aug_src, mod_mode in experiments:
        logger.info("=== Training %s (mode=%s) ===", exp_name, mod_mode)
        exp_ckpt_dir = CKPT_ROOT / exp_name
        exp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        oof_prob = np.zeros(len(df), dtype=float)
        oof_logit = np.zeros(len(df), dtype=float)
        oof_prob_cal = np.zeros(len(df), dtype=float)
        s33_fold_logits = []
        celeb_fold_logits = []
        s33_fold_cal_probs = []
        celeb_fold_cal_probs = []
        temps = []

        rng_split = np.random.default_rng(SEED)
        for k_str, f_info in sorted(folds_json.items(), key=lambda x: int(x[0])):
            fnum = int(k_str)
            tr_mask = df["identity_group"].isin(f_info["train_groups"]).to_numpy()
            va_mask = df["identity_group"].isin(f_info["val_groups"]).to_numpy()
            te_mask = df["identity_group"].isin(f_info["test_groups"]).to_numpy()

            # Build train raw features: 100% clean for E0, 70% clean / 30% aug for E1-E4
            if X_aug_src is None:
                X_tr_raw = X_clean[tr_mask]
            else:
                tr_idx = np.where(tr_mask)[0]
                is_deg = rng_split.random(len(tr_idx)) < 0.30
                X_tr_raw = np.where(is_deg[:, None], X_aug_src[tr_idx], X_clean[tr_idx])

            X_tr_in, sc_f, sc_v = build_feature_matrix(X_tr_raw, None, None, mode=mod_mode, fit=True)
            X_va_in, _, _ = build_feature_matrix(X_clean[va_mask], sc_f, sc_v, mode=mod_mode, fit=False)
            X_te_in, _, _ = build_feature_matrix(X_clean[te_mask], sc_f, sc_v, mode=mod_mode, fit=False)

            model, best_ep = train_mlp_fold(X_tr_in, y_all[tr_mask], X_va_in, y_all[va_mask], X_tr_in.shape[1], seed=SEED + fnum)

            torch.save({"model_state_dict": model.state_dict(), "in_features": X_tr_in.shape[1], "best_ep": best_ep}, exp_ckpt_dir / f"fold_{fnum}.pt")
            with open(exp_ckpt_dir / f"scalers_fold_{fnum}.pkl", "wb") as sf:
                pickle.dump({"sc_fft": sc_f, "sc_vit": sc_v, "mode": mod_mode}, sf)

            with torch.no_grad():
                va_logits = model(torch.from_numpy(X_va_in)).squeeze(-1).numpy()
                te_logits = model(torch.from_numpy(X_te_in)).squeeze(-1).numpy()
            temp = fit_temperature_val_only(va_logits, y_all[va_mask])
            temps.append(temp)

            oof_logit[te_mask] = te_logits
            oof_prob[te_mask] = 1.0 / (1.0 + np.exp(-te_logits))
            oof_prob_cal[te_mask] = 1.0 / (1.0 + np.exp(-(te_logits / temp)))

            # Locked Stage 33C & Celeb-DF
            X_s33_in, _, _ = build_feature_matrix(X_s33, sc_f, sc_v, mode=mod_mode, fit=False)
            X_cel_in, _, _ = build_feature_matrix(X_celeb, sc_f, sc_v, mode=mod_mode, fit=False)
            with torch.no_grad():
                ls33 = model(torch.from_numpy(X_s33_in)).squeeze(-1).numpy()
                lcel = model(torch.from_numpy(X_cel_in)).squeeze(-1).numpy()
            s33_fold_logits.append(1.0 / (1.0 + np.exp(-ls33)))
            celeb_fold_logits.append(1.0 / (1.0 + np.exp(-lcel)))
            s33_fold_cal_probs.append(1.0 / (1.0 + np.exp(-(ls33 / temp))))
            celeb_fold_cal_probs.append(1.0 / (1.0 + np.exp(-(lcel / temp))))

        temp_map[exp_name] = temps
        s33_probs_map[exp_name] = np.mean(np.stack(s33_fold_logits, axis=0), axis=0)
        celeb_probs_map[exp_name] = np.mean(np.stack(celeb_fold_logits, axis=0), axis=0)
        if exp_name in ("E3_combined", "E4_vit_only"):
            cal_name = f"E5_{exp_name}_temp_cal"
            s33_probs_map[cal_name] = np.mean(np.stack(s33_fold_cal_probs, axis=0), axis=0)
            celeb_probs_map[cal_name] = np.mean(np.stack(celeb_fold_cal_probs, axis=0), axis=0)
            oof_rows.append({"model": cal_name, **eval_with_cluster_ci(y_all, oof_prob_cal, df["identity_group"].to_numpy())})

        oof_rows.append({"model": exp_name, **eval_with_cluster_ci(y_all, oof_prob, df["identity_group"].to_numpy())})

    pd.DataFrame(oof_rows).to_csv(RES_DIR / "stage34d_27group_oof_metrics.csv", index=False)

    # Evaluate on Locked Stage 33C cohorts
    s33_rows = []
    sb_mask = (s33_df["cohort"] == "synthetic_base") & (s33_df["matched_gt"])
    sd_mask = (s33_df["cohort"] == "synthetic_degraded") & (s33_df["matched_gt"])
    blur_mask = sd_mask & (s33_df["degradation"] == "blur")
    small_mask = sd_mask & (s33_df["degradation"] == "small_face")
    nc_mask = s33_df["cohort"] == "natural_clean"

    for mname, probs in s33_probs_map.items():
        for sname, mask, use_clust in [
            ("synthetic_base", sb_mask, True),
            ("synthetic_degraded", sd_mask, True),
            ("deg_blur", blur_mask, False),
            ("deg_small_face", small_mask, False),
        ]:
            sub = s33_df[mask]
            clust = sub["identity_group"].to_numpy() if use_clust else None
            s33_rows.append({"slice": sname, "model": mname, **eval_with_cluster_ci(sub["true_label"].to_numpy(), probs[mask], clust)})

        # natural_clean face FPR + scene FPR (any_1)
        p_nc = probs[nc_mask]
        nc_sub = s33_df[nc_mask].copy()
        nc_sub["prob"] = p_nc
        nc_scene_fpr = float((nc_sub.groupby("image_id")["prob"].max() >= FIXED_THRESHOLD).mean())
        # synthetic_base scene metrics (any_1)
        sb_all = s33_df[s33_df["cohort"] == "synthetic_base"].copy()
        sb_all["prob"] = probs[s33_df["cohort"] == "synthetic_base"]
        sb_sc = sb_all.groupby("image_id").agg(scene_type=("scene_type", "first"), max_p=("prob", "max"))
        gt_sc = np.where(sb_sc["scene_type"] == "synthetic_all_real", "REAL", "DEEPFAKE")
        pr_sc = np.where(sb_sc["max_p"] >= FIXED_THRESHOLD, "DEEPFAKE", "REAL")
        all_r = sb_sc["scene_type"] == "synthetic_all_real"
        mix_m = sb_sc["scene_type"] == "synthetic_mixed"
        s33_rows.append({
            "slice": "natural_clean_and_scene",
            "model": mname,
            "n": int(len(p_nc)),
            "fpr": float((p_nc >= FIXED_THRESHOLD).mean()),
            "nat_scene_fpr": nc_scene_fpr,
            "sb_scene_acc": float((pr_sc == gt_sc).mean()),
            "sb_all_real_fpr": float((pr_sc[all_r] == "DEEPFAKE").mean()),
            "sb_mixed_acc": float((pr_sc[mix_m] == "DEEPFAKE").mean()),
        })
    s33_res_df = pd.DataFrame(s33_rows)
    s33_res_df.to_csv(RES_DIR / "stage34d_stage33c_metrics.csv", index=False)

    # Evaluate on Locked Celeb-DF v2 (518 videos, mean aggregation, fixed 0.50)
    cel_rows = []
    for mname, probs in celeb_probs_map.items():
        tmp = pd.DataFrame({"video_id": celeb_df["video_id"], "true_label": celeb_df["label_int"].astype(int), "prob": probs})
        vg = tmp.groupby("video_id", as_index=False).agg(true_label=("true_label", "first"), prob=("prob", "mean"))
        cel_rows.append({"model": mname, **eval_with_cluster_ci(vg["true_label"].to_numpy(), vg["prob"].to_numpy(), None)})
    cel_df = pd.DataFrame(cel_rows)
    cel_df.to_csv(RES_DIR / "stage34d_celebdf_metrics.csv", index=False)

    # E6 LOW_QUALITY abstention diagnostic on synthetic_degraded & natural_clean
    manifest33 = json.load(open(PROJECT_ROOT / "group_image_evaluation/group_gt_manifest.json", encoding="utf-8"))
    low_q_mask = compute_laplacian_blur_and_dim(manifest33, s33_df)
    e6_rows = []
    for mname in ["E3_combined", "E5_E3_combined_temp_cal", "E4_vit_only", "E5_E4_vit_only_temp_cal"]:
        probs = s33_probs_map[mname]
        for cname, mask in [("synthetic_degraded", sd_mask.to_numpy()), ("natural_clean", nc_mask.to_numpy())]:
            sub_idx = np.where(mask)[0]
            kept = sub_idx[~low_q_mask[sub_idx]]
            n_tot = len(sub_idx)
            n_kept = len(kept)
            if n_kept > 0:
                yk = s33_df.iloc[kept]["true_label"].to_numpy()
                pk = probs[kept]
                pred_k = (pk >= FIXED_THRESHOLD).astype(int)
                sel_fpr = float((pred_k[yk == 0] == 1).mean()) if (yk == 0).any() else float("nan")
                sel_bal = float(balanced_accuracy_score(yk, pred_k)) if len(np.unique(yk)) == 2 else float("nan")
            else:
                sel_fpr, sel_bal = float("nan"), float("nan")
            e6_rows.append({
                "cohort": cname,
                "model": mname,
                "total_faces": n_tot,
                "abstained_low_q": n_tot - n_kept,
                "coverage": n_kept / max(n_tot, 1),
                "selective_bal_acc": sel_bal,
                "selective_fpr": sel_fpr,
            })
    pd.DataFrame(e6_rows).to_csv(RES_DIR / "stage34d_e6_abstention.csv", index=False)

    with open(RES_DIR / "stage34d_temperatures.json", "w", encoding="utf-8") as tf:
        json.dump(temp_map, tf, indent=2)

    # Plot summary
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sb_p = s33_res_df[s33_res_df["slice"] == "synthetic_base"]
    sd_p = s33_res_df[s33_res_df["slice"] == "synthetic_degraded"]
    m_list = sb_p["model"].tolist()
    x = np.arange(len(m_list))
    axes[0].bar(x - 0.18, sb_p["roc_auc"], 0.36, label="Stage 33C Base")
    axes[0].bar(x + 0.18, sd_p["roc_auc"], 0.36, label="Stage 33C Degraded")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("_", "\n") for m in m_list], fontsize=7)
    axes[0].set_ylim(0.5, 0.95)
    axes[0].set_title("Stage 33C Per-Face ROC-AUC")
    axes[0].legend(fontsize=8)

    blur_p = s33_res_df[s33_res_df["slice"] == "deg_blur"]
    nat_p = s33_res_df[s33_res_df["slice"] == "natural_clean_and_scene"]
    axes[1].bar(x - 0.18, blur_p["fpr"], 0.36, label="Blur Real FPR")
    axes[1].bar(x + 0.18, nat_p["fpr"], 0.36, label="Natural Clean Face FPR")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace("_", "\n") for m in m_list], fontsize=7)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("False-Positive Rates (Fixed 0.50)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Stage 34D: Robustness V2 Ablations on Locked Stage 33C", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "stage34d_ablation_comparison.png", dpi=150)
    plt.close(fig)

    logger.info("Stage 34D complete. Results saved to %s", RES_DIR)


if __name__ == "__main__":
    main()
