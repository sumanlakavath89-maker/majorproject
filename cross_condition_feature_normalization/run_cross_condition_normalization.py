"""
Cross-Condition FFT & ViT Feature Normalization Experiment.

Investigates whether FFT and ViT feature normalization reduces degradation-induced
probability shifts across `original`, `compressed_mp4v`, `lowres_240p_mp4v`, and
`combined_severe_video` while preserving REAL/FAKE discrimination.

Methodological integrity:
  - Evaluates feature stability (cosine similarity & L2 shift) directly for all
    FFT and ViT normalizations (fit strictly on training-fold data).
  - Because distribution-altering normalizations are incompatible with frozen
    checkpoint weights, fusion models for new normalizations are trained in an
    isolated 5-fold LOPO loop on the exact `mild_70_30` training pool and compared
    against frozen `mild_70_30` and `fft_dom_vit25` baselines.
  - Zero test-label usage for normalization, selection, or thresholding.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

NORM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = NORM_DIR.parent
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
DEG_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
VID_DIR = PROJECT_ROOT / "video_level_robustness_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clean_degradation_balanced_evaluation.run_balanced_lopo import build_ratio_training_pool
from degradation_aware_evaluation.run_degradation_aware_lopo import EVAL_CONDITIONS
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
)
from video_level_robustness_evaluation.run_video_level_robustness import VIDEO_CONDITIONS

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CrossCondNorm")

SEED = 42
DEGRADED_IMG_CONDS = [c for c in EVAL_CONDITIONS if c != "clean_224"]

NEW_NORM_CONFIGS = [
    "fft_znorm_vit_l2std",
    "fft_znorm_vit25",
    "fft_robust_vit_robust",
    "fft_binvar_vit_l2std",
    "fft_l2std_vit_whiten",
    "fft_znorm_vit_whiten25",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def per_image_znorm(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    return ((x - mu) / sd).astype(np.float32)


class NormPipeline:
    """Training-fold-only FFT + ViT normalization pipeline."""

    def __init__(self, cfg_name: str):
        self.cfg_name = cfg_name
        self.fft_scaler = None
        self.vit_scaler = None
        self.fft_bin_std = None
        self.vit_pca = None

    def fit(self, X_pool: np.ndarray) -> None:
        fft_raw = X_pool[:, :158].astype(np.float32)
        fft_l2, vit_l2 = normalize_sample_modalities(X_pool)

        if self.cfg_name in ("fft_znorm_vit_l2std", "fft_znorm_vit25"):
            self.fft_scaler = StandardScaler().fit(per_image_znorm(fft_raw))
            self.vit_scaler = StandardScaler().fit(vit_l2)
        elif self.cfg_name == "fft_robust_vit_robust":
            self.fft_scaler = RobustScaler().fit(fft_l2)
            self.vit_scaler = RobustScaler().fit(vit_l2)
        elif self.cfg_name == "fft_binvar_vit_l2std":
            # Variance-only bin normalization without mean centering
            self.fft_bin_std = np.maximum(fft_l2.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
            self.vit_scaler = StandardScaler().fit(vit_l2)
        elif self.cfg_name == "fft_l2std_vit_whiten":
            self.fft_scaler = StandardScaler().fit(fft_l2)
            self.vit_pca = PCA(n_components=128, whiten=True, random_state=SEED).fit(vit_l2)
        elif self.cfg_name == "fft_znorm_vit_whiten25":
            self.fft_scaler = StandardScaler().fit(per_image_znorm(fft_raw))
            self.vit_pca = PCA(n_components=128, whiten=True, random_state=SEED).fit(vit_l2)
        else:
            raise ValueError(f"Unknown config: {self.cfg_name}")

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        fft_raw = X_raw[:, :158].astype(np.float32)
        fft_l2, vit_l2 = normalize_sample_modalities(X_raw)

        if self.cfg_name == "fft_znorm_vit_l2std":
            f_out = self.fft_scaler.transform(per_image_znorm(fft_raw))
            v_out = self.vit_scaler.transform(vit_l2)
        elif self.cfg_name == "fft_znorm_vit25":
            f_out = self.fft_scaler.transform(per_image_znorm(fft_raw))
            v_out = self.vit_scaler.transform(vit_l2) * 0.25
        elif self.cfg_name == "fft_robust_vit_robust":
            f_out = np.clip(self.fft_scaler.transform(fft_l2), -10.0, 10.0)
            v_out = np.clip(self.vit_scaler.transform(vit_l2), -10.0, 10.0)
        elif self.cfg_name == "fft_binvar_vit_l2std":
            f_out = fft_l2 / self.fft_bin_std
            v_out = self.vit_scaler.transform(vit_l2)
        elif self.cfg_name == "fft_l2std_vit_whiten":
            f_out = self.fft_scaler.transform(fft_l2)
            v_out = self.vit_pca.transform(vit_l2)
        elif self.cfg_name == "fft_znorm_vit_whiten25":
            f_out = self.fft_scaler.transform(per_image_znorm(fft_raw))
            v_out = self.vit_pca.transform(vit_l2) * 0.25
        else:
            raise ValueError(self.cfg_name)

        return np.concatenate([f_out, v_out], axis=1).astype(np.float32)


def train_fold_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_vc: np.ndarray,
    X_vd_list: List[np.ndarray],
    y_va: np.ndarray,
    ckpt_path: Path,
) -> BalancedLayerNormFusionMLP:
    set_seed(SEED)
    in_dim = int(X_tr.shape[1])
    model = BalancedLayerNormFusionMLP(in_features=in_dim, hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    crit = nn.BCEWithLogitsLoss()

    dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()),
        batch_size=32,
        shuffle=True,
    )
    t_vc = torch.from_numpy(X_vc).float()
    t_vd = [torch.from_numpy(v).float() for v in X_vd_list]
    t_yv = torch.from_numpy(y_va).float()

    best_loss = float("inf")
    best_state = None
    no_imp = 0

    for _ in range(1, 51):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = crit(model(bx).squeeze(-1), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vc_l = float(crit(model(t_vc).squeeze(-1), t_yv).item())
            vd_l = float(np.mean([crit(model(tv).squeeze(-1), t_yv).item() for tv in t_vd]))
            bal_l = 0.5 * vc_l + 0.5 * vd_l
        sched.step(bal_l)

        if bal_l < best_loss:
            best_loss = bal_l
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12:
            break

    torch.save({"model_state_dict": best_state, "in_features": in_dim, "hidden_dims": (128, 32)}, ckpt_path)
    model.load_state_dict(best_state)
    model.eval()
    return model


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.50).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    spec = tn / max(tn + fp, 1)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "real_fpr": float(fp / max(fp + tn, 1)),
        "fake_fnr": float(fn / max(fn + tp, 1)),
        "roc_auc": auc,
        "pr_auc": ap,
    }


def evaluate_feature_stability(
    vid_X: Dict[str, np.ndarray],
    vid_dfs: Dict[str, pd.DataFrame],
    img_clean: np.ndarray,
    img_manifest: pd.DataFrame,
    mild_views: List[np.ndarray],
) -> pd.DataFrame:
    """Measure OOF cosine similarity & L2 shift vs original across all FFT & ViT normalizations."""
    y_img = img_manifest["true_label"].to_numpy().astype(np.int64)
    y_vid = vid_dfs["original"]["true_label"].to_numpy().astype(np.int64)
    pair_vid = vid_dfs["original"]["pair_id"].to_numpy()

    fft_methods = ["existing_l2_std", "per_image_znorm", "train_std_raw", "train_robust_l2", "bin_var_l2"]
    vit_methods = ["existing_l2_std", "l2_only", "train_robust_l2", "train_pca_whiten128"]

    # Build OOF transformed matrices for each method (strictly train-fold fitted!)
    fft_oof = {m: {c: np.zeros((len(y_vid), 158), dtype=np.float32) for c in VIDEO_CONDITIONS} for m in fft_methods}
    vit_oof = {m: {c: np.zeros((len(y_vid), 128 if "whiten" in m else 768), dtype=np.float32) for c in VIDEO_CONDITIONS} for m in vit_methods}

    for fs in APPROVED_FOLDS:
        tr_m = img_manifest["pair_id"].isin(fs.train_pairs).to_numpy()
        te_v = pair_vid == fs.test_pair
        X_pool, _, _ = build_ratio_training_pool(img_clean[tr_m], [mild_views[0][tr_m], mild_views[1][tr_m]], y_img[tr_m], (7, 3))
        f_pool_l2, v_pool_l2 = normalize_sample_modalities(X_pool)
        f_pool_raw = X_pool[:, :158]

        sc_f_l2 = StandardScaler().fit(f_pool_l2)
        sc_f_raw = StandardScaler().fit(f_pool_raw)
        rb_f_l2 = RobustScaler().fit(f_pool_l2)
        bvar_f = np.maximum(f_pool_l2.std(axis=0, keepdims=True), 1e-6)

        sc_v_l2 = StandardScaler().fit(v_pool_l2)
        rb_v_l2 = RobustScaler().fit(v_pool_l2)
        pca_v = PCA(n_components=128, whiten=True, random_state=SEED).fit(v_pool_l2)

        for cond in VIDEO_CONDITIONS:
            Xc = vid_X[cond][te_v]
            fc_raw = Xc[:, :158]
            fc_l2, vc_l2 = normalize_sample_modalities(Xc)
            fft_oof["existing_l2_std"][cond][te_v] = sc_f_l2.transform(fc_l2)
            fft_oof["per_image_znorm"][cond][te_v] = per_image_znorm(fc_raw)
            fft_oof["train_std_raw"][cond][te_v] = sc_f_raw.transform(fc_raw)
            fft_oof["train_robust_l2"][cond][te_v] = np.clip(rb_f_l2.transform(fc_l2), -10, 10)
            fft_oof["bin_var_l2"][cond][te_v] = fc_l2 / bvar_f

            vit_oof["existing_l2_std"][cond][te_v] = sc_v_l2.transform(vc_l2)
            vit_oof["l2_only"][cond][te_v] = vc_l2
            vit_oof["train_robust_l2"][cond][te_v] = np.clip(rb_v_l2.transform(vc_l2), -10, 10)
            vit_oof["train_pca_whiten128"][cond][te_v] = pca_v.transform(vc_l2)

    rows = []
    for mod, store, methods in [("FFT", fft_oof, fft_methods), ("ViT", vit_oof, vit_methods)]:
        for m in methods:
            orig_l2 = l2_rows(store[m]["original"])
            for cond in VIDEO_CONDITIONS[1:]:
                cur_l2 = l2_rows(store[m][cond])
                cos = np.sum(orig_l2 * cur_l2, axis=1)
                l2d = np.linalg.norm(store[m][cond] - store[m]["original"], axis=1)
                for cname, cm in [("real", y_vid == 0), ("deepfake", y_vid == 1)]:
                    rows.append({
                        "modality": mod,
                        "normalization": m,
                        "condition": cond,
                        "class_label": cname,
                        "mean_cosine_sim": float(np.mean(cos[cm])),
                        "mean_l2_shift": float(np.mean(l2d[cm])),
                    })
    df_stab = pd.DataFrame(rows)
    df_stab.to_csv(NORM_DIR / "feature_stability_comparison.csv", index=False)
    return df_stab


def main() -> None:
    img_manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    for fs in APPROVED_FOLDS:
        verify_dataframe_fold_leakage(img_manifest, fs)

    eval_cache = {
        c: np.load(DEG_DIR / "features" / f"eval_{c}.npz", allow_pickle=True)["X"]
        for c in EVAL_CONDITIONS
    }
    img_clean = eval_cache["clean_224"]
    mild_views = [
        np.load(BAL_DIR / "features" / "train_mild_0.npz", allow_pickle=True)["X"],
        np.load(BAL_DIR / "features" / "train_mild_1.npz", allow_pickle=True)["X"],
    ]

    # Load and align video features across 4 video conditions
    vid_dfs: Dict[str, pd.DataFrame] = {}
    vid_X: Dict[str, np.ndarray] = {}
    for cond in VIDEO_CONDITIONS:
        df = pd.read_csv(VID_DIR / "features" / f"video_{cond}_frames.csv")
        X = np.load(VID_DIR / "features" / f"video_{cond}.npz", allow_pickle=True)["X"]
        df["_r"] = np.arange(len(df))
        df = df.sort_values(["pair_id", "source_video_id", "frame_index"]).reset_index(drop=True)
        X = X[df["_r"].to_numpy()]
        vid_dfs[cond] = df.drop(columns=["_r"])
        vid_X[cond] = X

    ref_keys = list(zip(vid_dfs["original"]["source_video_id"], vid_dfs["original"]["frame_index"]))
    for cond in VIDEO_CONDITIONS[1:]:
        assert list(zip(vid_dfs[cond]["source_video_id"], vid_dfs[cond]["frame_index"])) == ref_keys

    # 1. Feature Stability
    logger.info("Evaluating feature stability across FFT & ViT normalizations...")
    stab_df = evaluate_feature_stability(vid_X, vid_dfs, img_clean, img_manifest, mild_views)

    # 2. Isolated 5-fold LOPO training & evaluation on the 4 video conditions
    y_img = img_manifest["true_label"].to_numpy().astype(np.int64)
    df_v_ref = vid_dfs["original"]
    frame_preds_rows = []
    video_preds_rows = []

    for cfg in NEW_NORM_CONFIGS:
        logger.info("=== Training & Evaluating %s ===", cfg)
        oof_vid_probs = {c: np.zeros(len(df_v_ref), dtype=np.float64) for c in VIDEO_CONDITIONS}

        for fs in APPROVED_FOLDS:
            tr_m = img_manifest["pair_id"].isin(fs.train_pairs).to_numpy()
            va_m = (img_manifest["pair_id"] == fs.val_pair).to_numpy()
            te_v = (df_v_ref["pair_id"] == fs.test_pair).to_numpy()

            X_pool, y_pool, _ = build_ratio_training_pool(
                img_clean[tr_m], [mild_views[0][tr_m], mild_views[1][tr_m]], y_img[tr_m], (7, 3)
            )
            pipe = NormPipeline(cfg)
            pipe.fit(X_pool)

            fold_dir = NORM_DIR / "folds" / cfg / f"fold_{fs.fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            model = train_fold_mlp(
                pipe.transform(X_pool),
                y_pool,
                pipe.transform(img_clean[va_m]),
                [pipe.transform(eval_cache[c][va_m]) for c in DEGRADED_IMG_CONDS],
                y_img[va_m],
                fold_dir / "model.pt",
            )
            with open(fold_dir / "pipeline.pkl", "wb") as f:
                pickle.dump(pipe, f)

            with torch.no_grad():
                for cond in VIDEO_CONDITIONS:
                    Xv_in = pipe.transform(vid_X[cond][te_v])
                    oof_vid_probs[cond][te_v] = torch.sigmoid(model(torch.from_numpy(Xv_in)).squeeze(-1)).numpy()

        for cond in VIDEO_CONDITIONS:
            sub = df_v_ref[["pair_id", "source_video_id", "class_label", "true_label", "frame_index"]].copy()
            sub["model"] = cfg
            sub["condition"] = cond
            sub["prob"] = oof_vid_probs[cond]
            frame_preds_rows.append(sub)

            for (pid, vid_id, cls_l, y_v), g in sub.groupby(["pair_id", "source_video_id", "class_label", "true_label"]):
                video_preds_rows.append({
                    "model": cfg,
                    "condition": cond,
                    "pair_id": pid,
                    "source_video_id": vid_id,
                    "class_label": cls_l,
                    "true_label": int(y_v),
                    "prob_mean": float(g["prob"].mean()),
                })

    new_frames_df = pd.concat(frame_preds_rows, ignore_index=True)
    new_videos_df = pd.DataFrame(video_preds_rows)

    # Load frozen baselines (`mild_70_30`, `fft_dom_vit25`) from existing video artifacts
    frz_vid = pd.read_csv(VID_DIR / "video_level_predictions.csv")
    frz_vid = frz_vid[frz_vid["model"].isin(["mild_70_30", "fft_dom_vit25"])][
        ["model", "condition", "pair_id", "source_video_id", "class_label", "true_label", "prob_mean"]
    ].copy()
    all_videos_df = pd.concat([frz_vid, new_videos_df], ignore_index=True)

    frz_frm = pd.read_csv(PROJECT_ROOT / "video_failure_calibration_audit" / "frame_level_probabilities.csv")
    frz_frm = frz_frm[frz_frm["model"].isin(["mild_70_30", "fft_dom_vit25"])][
        ["pair_id", "source_video_id", "class_label", "true_label", "frame_index", "model", "condition", "prob"]
    ].copy()
    all_frames_df = pd.concat([frz_frm, new_frames_df], ignore_index=True)

    all_models = ["mild_70_30", "fft_dom_vit25"] + NEW_NORM_CONFIGS

    # Compute Video-level & Frame-level condition metrics + REAL probability shift
    vid_met_rows = []
    frm_met_rows = []
    pair_met_rows = []

    for m in all_models:
        base_real = all_videos_df[(all_videos_df["model"] == m) & (all_videos_df["condition"] == "original") & (all_videos_df["true_label"] == 0)]["prob_mean"].mean()
        for cond in VIDEO_CONDITIONS:
            sv = all_videos_df[(all_videos_df["model"] == m) & (all_videos_df["condition"] == cond)]
            mv = compute_metrics(sv["true_label"].to_numpy(), sv["prob_mean"].to_numpy())
            real_mean_p = float(sv[sv["true_label"] == 0]["prob_mean"].mean())
            vid_met_rows.append({
                "model": m, "condition": cond, "mean_real_prob": real_mean_p,
                "delta_real_prob_vs_orig": float(real_mean_p - base_real), **mv,
            })

            sf = all_frames_df[(all_frames_df["model"] == m) & (all_frames_df["condition"] == cond)]
            mf = compute_metrics(sf["true_label"].to_numpy(), sf["prob"].to_numpy())
            frm_met_rows.append({"model": m, "condition": cond, **mf})

            for pid in sorted(df_v_ref["pair_id"].unique()):
                sp = sv[sv["pair_id"] == pid]
                mp = compute_metrics(sp["true_label"].to_numpy(), sp["prob_mean"].to_numpy())
                pair_met_rows.append({"model": m, "condition": cond, "pair_id": pid, **mp})

    vid_met_df = pd.DataFrame(vid_met_rows)
    frm_met_df = pd.DataFrame(frm_met_rows)
    pair_met_df = pd.DataFrame(pair_met_rows)
    vid_met_df.to_csv(NORM_DIR / "normalization_comparison_video_metrics.csv", index=False)
    frm_met_df.to_csv(NORM_DIR / "normalization_comparison_frame_metrics.csv", index=False)
    pair_met_df.to_csv(NORM_DIR / "per_pair_normalization_metrics.csv", index=False)

    # Plots
    # Plot 1: Feature Stability (FFT & ViT cosine sim)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    cx = [0, 1, 2]
    for mod, ax, title in [("FFT", axes[0], "FFT Normalization Stability (REAL)"), ("ViT", axes[1], "ViT Normalization Stability (REAL)")]:
        sub = stab_df[(stab_df["modality"] == mod) & (stab_df["class_label"] == "real")]
        for norm_n in sub["normalization"].unique():
            sn = sub[sub["normalization"] == norm_n].set_index("condition").loc[VIDEO_CONDITIONS[1:]]
            ax.plot(cx, sn["mean_cosine_sim"], marker="o", label=norm_n, linewidth=2)
        ax.set_xticks(cx); ax.set_xticklabels(VIDEO_CONDITIONS[1:], fontsize=8)
        ax.set_ylabel("Mean Cosine Similarity to Original")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(NORM_DIR / "feature_stability_plots.png", dpi=180)
    plt.close(fig)

    # Plot 2: REAL-video probability shift vs Video Balanced Accuracy (lowres & combined)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    mx = np.arange(len(all_models))
    for k, cond in enumerate(["original", "lowres_240p_mp4v", "combined_severe_video"]):
        sm = vid_met_df[vid_met_df["condition"] == cond].set_index("model").loc[all_models]
        axes[0].bar(mx + (k - 1) * 0.25, sm["delta_real_prob_vs_orig"], width=0.25, label=cond)
        axes[1].bar(mx + (k - 1) * 0.25, sm["balanced_accuracy"], width=0.25, label=cond)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    for ax, t, yl in [
        (axes[0], "REAL-Video ΔP(FAKE) vs. Original (Lower = Less Shift)", "ΔP(FAKE) on REAL Videos"),
        (axes[1], "Video-Level Balanced Accuracy (tau=0.50)", "Balanced Accuracy"),
    ]:
        ax.set_xticks(mx); ax.set_xticklabels(all_models, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel(yl); ax.set_title(t, fontsize=10, fontweight="bold"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(NORM_DIR / "probability_calibration_and_tradeoffs.png", dpi=180)
    plt.close(fig)

    # Integrity audit
    src_files = [
        BASE_DIR / "frame_manifest.csv",
        DEG_DIR / "features" / "eval_clean_224.npz",
        BAL_DIR / "features" / "train_mild_0.npz",
        BAL_DIR / "folds" / "mild_70_30" / "fold_1" / "checkpoints" / "model.pt",
        VID_DIR / "features" / "video_original.npz",
    ]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": True,
        "n_videos": 20,
        "n_pairs": 5,
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in src_files},
    }
    with open(NORM_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Markdown Report
    lines = [
        "# Cross-Condition Feature Normalization Report",
        "",
        "> **Methodological & Sample-Size Disclosure:** Because per-image FFT z-normalization, `RobustScaler`, bin-variance normalization, and ViT PCA whitening alter the input feature distribution, they are mathematically incompatible with frozen `mild_70_30` and `fft_dom_vit25` weights. Accordingly, each new normalization config was trained in isolation on the exact `mild_70_30` 5-fold LOPO training pool (`train-fold` scalers/PCA only) and compared against the untouched frozen baselines. With only **$G = 5$ pairs ($N = 20$ videos, `Deepfakes` `c23` only)**, all results are exploratory.",
        "",
        "## 1. Video-Level Performance & REAL-Video Probability Shift (`tau = 0.50`)",
        "| Model | Condition | BalAcc | Prec / Rec / Spec | REAL FPR / FAKE FNR | ΔP_real vs Orig | Video ROC / PR AUC | Frame ROC-AUC |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for cond in VIDEO_CONDITIONS:
        for m in all_models:
            rv = vid_met_df[(vid_met_df["model"] == m) & (vid_met_df["condition"] == cond)].iloc[0]
            rf = frm_met_df[(frm_met_df["model"] == m) & (frm_met_df["condition"] == cond)].iloc[0]
            lines.append(
                f"| `{m}` | `{cond}` | {rv['balanced_accuracy']:.1%} | {rv['precision']:.1%} / {rv['recall']:.1%} / {rv['specificity']:.1%} | "
                f"{rv['real_fpr']:.1%} / {rv['fake_fnr']:.1%} | {rv['delta_real_prob_vs_orig']:+.3f} | "
                f"{rv['roc_auc']:.3f} / {rv['pr_auc']:.3f} | {rf['roc_auc']:.3f} |"
            )

    lines += [
        "",
        "## 2. Artifacts",
        "- [feature_stability_plots.png](file:///" + str(NORM_DIR / "feature_stability_plots.png").replace("\\", "/") + ")",
        "- [probability_calibration_and_tradeoffs.png](file:///" + str(NORM_DIR / "probability_calibration_and_tradeoffs.png").replace("\\", "/") + ")",
        "- [feature_stability_comparison.csv](file:///" + str(NORM_DIR / "feature_stability_comparison.csv").replace("\\", "/") + ")",
        "- [normalization_comparison_video_metrics.csv](file:///" + str(NORM_DIR / "normalization_comparison_video_metrics.csv").replace("\\", "/") + ")",
        "- [normalization_comparison_frame_metrics.csv](file:///" + str(NORM_DIR / "normalization_comparison_frame_metrics.csv").replace("\\", "/") + ")",
        "- [per_pair_normalization_metrics.csv](file:///" + str(NORM_DIR / "per_pair_normalization_metrics.csv").replace("\\", "/") + ")",
        "- [integrity_and_leakage_audit.json](file:///" + str(NORM_DIR / "integrity_and_leakage_audit.json").replace("\\", "/") + ")",
    ]
    (NORM_DIR / "cross_condition_normalization_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed cross_condition_feature_normalization successfully.")


if __name__ == "__main__":
    main()
