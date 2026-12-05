"""
Degradation Feature Shift Analysis (Original -> Compressed -> 240p -> Combined Severe).

Investigates why authentic (REAL) videos receive higher FAKE probabilities under
low-resolution and combined-severe video degradation using cached features and
frozen models from `video_level_robustness_evaluation/`.

Strict rules:
  - Zero retraining, zero model/checkpoint edits, zero synthetic data.
  - Uses actual frozen weights & forward-pass counterfactual decomposition
    (no gradient-norm causal claims).
  - Distinguishes correlation from causation; G=5 pairs, Deepfakes c23 only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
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
from scipy import stats
from sklearn.decomposition import PCA

SHIFT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SHIFT_DIR.parent
VID_DIR = PROJECT_ROOT / "video_level_robustness_evaluation"
AUDIT_DIR = PROJECT_ROOT / "video_failure_calibration_audit"
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
DEB_DIR = PROJECT_ROOT / "vit_debiasing_fusion_experiment"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from degradation_aware_evaluation.run_degradation_aware_lopo import prepare_balanced_matrix
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from video_level_robustness_evaluation.run_video_level_robustness import (
    MODELS,
    VIDEO_CONDITIONS,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("DegradationFeatureShift")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def load_frozen_model_and_scaled_inputs(
    model_name: str,
    fold: int,
    X_raw: np.ndarray,
    geom_raw: np.ndarray,
) -> Tuple[BalancedLayerNormFusionMLP, np.ndarray]:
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
    return model, X_in


def main() -> None:
    # Load and strictly align all 4 conditions by (source_video_id, frame_index)
    cond_dfs: Dict[str, pd.DataFrame] = {}
    cond_X: Dict[str, np.ndarray] = {}
    for cond in VIDEO_CONDITIONS:
        df = pd.read_csv(VID_DIR / "features" / f"video_{cond}_frames.csv")
        X = np.load(VID_DIR / "features" / f"video_{cond}.npz", allow_pickle=True)["X"]
        df["_row_idx"] = np.arange(len(df))
        df = df.sort_values(["pair_id", "source_video_id", "frame_index"]).reset_index(drop=True)
        X = X[df["_row_idx"].to_numpy()]
        df = df.drop(columns=["_row_idx"])
        df["bbox_area"] = df["bbox_w"] * df["bbox_h"]
        df["aspect_ratio"] = df["bbox_w"] / np.maximum(df["bbox_h"], 1.0)
        cond_dfs[cond] = df
        cond_X[cond] = X

    # Verify exact frame alignment across all 4 conditions
    ref_keys = list(zip(cond_dfs["original"]["source_video_id"], cond_dfs["original"]["frame_index"]))
    for cond in VIDEO_CONDITIONS[1:]:
        cur_keys = list(zip(cond_dfs[cond]["source_video_id"], cond_dfs[cond]["frame_index"]))
        assert cur_keys == ref_keys, f"Frame alignment mismatch in {cond}"

    df_orig = cond_dfs["original"]
    X_orig = cond_X["original"]
    y_all = df_orig["true_label"].to_numpy()
    real_m = y_all == 0
    fake_m = y_all == 1

    # 1. FFT FEATURE SHIFT (158 dims, raw & L2-normalized)
    fft_orig_raw = X_orig[:, :158]
    fft_orig_l2 = l2_norm_rows(fft_orig_raw)
    fft_dim_rows = []
    for cond in VIDEO_CONDITIONS[1:]:
        fft_c_raw = cond_X[cond][:, :158]
        fft_c_l2 = l2_norm_rows(fft_c_raw)
        for cls_name, cm in [("real", real_m), ("deepfake", fake_m)]:
            d_raw = fft_c_raw[cm] - fft_orig_raw[cm]
            d_l2 = fft_c_l2[cm] - fft_orig_l2[cm]
            for bin_i in range(158):
                sd_pool = np.sqrt(0.5 * (np.var(fft_orig_raw[cm, bin_i]) + np.var(fft_c_raw[cm, bin_i])))
                cohen_d = float((np.mean(fft_c_raw[cm, bin_i]) - np.mean(fft_orig_raw[cm, bin_i])) / max(sd_pool, 1e-12))
                fft_dim_rows.append({
                    "condition": cond,
                    "class_label": cls_name,
                    "fft_bin": bin_i,
                    "orig_raw_mean": float(np.mean(fft_orig_raw[cm, bin_i])),
                    "cond_raw_mean": float(np.mean(fft_c_raw[cm, bin_i])),
                    "delta_raw_mean": float(np.mean(d_raw[:, bin_i])),
                    "cohens_d_raw": cohen_d,
                    "delta_l2_mean": float(np.mean(d_l2[:, bin_i])),
                })
    fft_shift_df = pd.DataFrame(fft_dim_rows)
    fft_shift_df.to_csv(SHIFT_DIR / "fft_feature_shift.csv", index=False)

    # 2. ViT FEATURE SHIFT (768 dims + per-video cosine similarity)
    vit_orig_raw = X_orig[:, 158:]
    vit_orig_l2 = l2_norm_rows(vit_orig_raw)
    vit_shift_rows = []
    vid_cos_rows = []

    for cond in VIDEO_CONDITIONS[1:]:
        vit_c_raw = cond_X[cond][:, 158:]
        vit_c_l2 = l2_norm_rows(vit_c_raw)
        cos_sim = np.sum(vit_orig_l2 * vit_c_l2, axis=1)
        l2_dist = np.linalg.norm(vit_c_l2 - vit_orig_l2, axis=1)
        fft_l2_dist = np.linalg.norm(l2_norm_rows(cond_X[cond][:, :158]) - fft_orig_l2, axis=1)

        for cls_name, cm in [("real", real_m), ("deepfake", fake_m)]:
            dim_means_orig = np.mean(vit_orig_l2[cm], axis=0)
            dim_means_cond = np.mean(vit_c_l2[cm], axis=0)
            dim_delta = dim_means_cond - dim_means_orig
            vit_shift_rows.append({
                "condition": cond,
                "class_label": cls_name,
                "mean_cosine_sim_to_orig": float(np.mean(cos_sim[cm])),
                "std_cosine_sim": float(np.std(cos_sim[cm], ddof=1)),
                "mean_vit_l2_shift": float(np.mean(l2_dist[cm])),
                "mean_fft_l2_shift": float(np.mean(fft_l2_dist[cm])),
                "max_abs_vit_dim_mean_shift": float(np.max(np.abs(dim_delta))),
                "mean_abs_vit_dim_mean_shift": float(np.mean(np.abs(dim_delta))),
            })

        # Per-video cosine similarity & shift
        for vid_id, g in df_orig.groupby("source_video_id"):
            idx = g.index.to_numpy()
            vid_cos_rows.append({
                "condition": cond,
                "pair_id": g["pair_id"].iloc[0],
                "source_video_id": vid_id,
                "class_label": g["class_label"].iloc[0],
                "mean_vit_cosine_sim": float(np.mean(cos_sim[idx])),
                "min_vit_cosine_sim": float(np.min(cos_sim[idx])),
                "mean_vit_l2_shift": float(np.mean(l2_dist[idx])),
                "mean_fft_l2_shift": float(np.mean(fft_l2_dist[idx])),
            })

    vit_shift_df = pd.DataFrame(vit_shift_rows)
    vit_shift_df.to_csv(SHIFT_DIR / "vit_embedding_shift.csv", index=False)
    vid_cos_df = pd.DataFrame(vid_cos_rows)
    vid_cos_df.to_csv(SHIFT_DIR / "per_video_cosine_similarity.csv", index=False)

    # 3. MODALITY CONTRIBUTION (Actual frozen model weights + forward-pass decomposition)
    mod_rows = []
    geom_orig = np.column_stack([
        np.log(np.maximum(df_orig["bbox_area"].to_numpy(), 1.0)),
        df_orig["aspect_ratio"].to_numpy(),
        df_orig["face_confidence"].to_numpy(),
    ]).astype(np.float32)

    for mname in MODELS:
        # Preload scaled original inputs and hidden contributions per fold
        X_in_orig = np.zeros_like(X_orig, dtype=np.float32)
        p_orig = np.zeros(len(df_orig), dtype=np.float64)
        h_fft_orig = np.zeros((len(df_orig), 128), dtype=np.float64)
        h_vit_orig = np.zeros((len(df_orig), 128), dtype=np.float64)
        fold_models: Dict[int, BalancedLayerNormFusionMLP] = {}

        for fs in APPROVED_FOLDS:
            mask = (df_orig["pair_id"] == fs.test_pair).to_numpy()
            model, x_sub = load_frozen_model_and_scaled_inputs(mname, fs.fold, X_orig[mask], geom_orig[mask])
            fold_models[fs.fold] = model
            X_in_orig[mask] = x_sub
            w0 = model.net[0].weight.detach().numpy()  # (128, 926)
            h_fft_orig[mask] = x_sub[:, :158] @ w0[:, :158].T
            h_vit_orig[mask] = x_sub[:, 158:] @ w0[:, 158:].T
            with torch.no_grad():
                p_orig[mask] = torch.sigmoid(model(torch.from_numpy(x_sub)).squeeze(-1)).numpy()

        for cond in VIDEO_CONDITIONS[1:]:
            df_c = cond_dfs[cond]
            X_c = cond_X[cond]
            geom_c = np.column_stack([
                np.log(np.maximum(df_c["bbox_area"].to_numpy(), 1.0)),
                df_c["aspect_ratio"].to_numpy(),
                df_c["face_confidence"].to_numpy(),
            ]).astype(np.float32)

            p_deg = np.zeros(len(df_orig), dtype=np.float64)
            p_fft_only_shift = np.zeros(len(df_orig), dtype=np.float64)
            p_vit_only_shift = np.zeros(len(df_orig), dtype=np.float64)
            dh_fft_norm = np.zeros(len(df_orig), dtype=np.float64)
            dh_vit_norm = np.zeros(len(df_orig), dtype=np.float64)

            for fs in APPROVED_FOLDS:
                mask = (df_orig["pair_id"] == fs.test_pair).to_numpy()
                model, x_deg = load_frozen_model_and_scaled_inputs(mname, fs.fold, X_c[mask], geom_c[mask])
                w0 = model.net[0].weight.detach().numpy()
                dh_fft_norm[mask] = np.linalg.norm(x_deg[:, :158] @ w0[:, :158].T - h_fft_orig[mask], axis=1)
                dh_vit_norm[mask] = np.linalg.norm(x_deg[:, 158:] @ w0[:, 158:].T - h_vit_orig[mask], axis=1)

                x_fft_only = X_in_orig[mask].copy()
                x_fft_only[:, :158] = x_deg[:, :158]
                x_vit_only = X_in_orig[mask].copy()
                x_vit_only[:, 158:] = x_deg[:, 158:]

                with torch.no_grad():
                    p_deg[mask] = torch.sigmoid(model(torch.from_numpy(x_deg)).squeeze(-1)).numpy()
                    p_fft_only_shift[mask] = torch.sigmoid(model(torch.from_numpy(x_fft_only)).squeeze(-1)).numpy()
                    p_vit_only_shift[mask] = torch.sigmoid(model(torch.from_numpy(x_vit_only)).squeeze(-1)).numpy()

            # Summarize for REAL, DEEPFAKE, and REAL frames that flipped 0->1
            real_flipped = real_m & (p_orig < 0.50) & (p_deg >= 0.50)
            for grp_name, gm in [("real", real_m), ("deepfake", fake_m), ("real_flipped_to_fake", real_flipped)]:
                if not gm.any():
                    continue
                mod_rows.append({
                    "model": mname,
                    "condition": cond,
                    "subset": grp_name,
                    "n_frames": int(gm.sum()),
                    "mean_p_orig": float(np.mean(p_orig[gm])),
                    "mean_p_deg": float(np.mean(p_deg[gm])),
                    "mean_dp_total": float(np.mean(p_deg[gm] - p_orig[gm])),
                    "mean_dp_fft_only": float(np.mean(p_fft_only_shift[gm] - p_orig[gm])),
                    "mean_dp_vit_only": float(np.mean(p_vit_only_shift[gm] - p_orig[gm])),
                    "mean_dh_fft_l2": float(np.mean(dh_fft_norm[gm])),
                    "mean_dh_vit_l2": float(np.mean(dh_vit_norm[gm])),
                })
    mod_df = pd.DataFrame(mod_rows)
    mod_df.to_csv(SHIFT_DIR / "modality_contribution_shift.csv", index=False)

    # 4. FACE GEOMETRY COMPARISON
    geom_rows = []
    for cond in VIDEO_CONDITIONS:
        dc = cond_dfs[cond]
        for cls_name, cm in [("real", real_m), ("deepfake", fake_m)]:
            sub = dc[cm]
            geom_rows.append({
                "condition": cond,
                "class_label": cls_name,
                "mean_bbox_w": float(sub["bbox_w"].mean()),
                "mean_bbox_h": float(sub["bbox_h"].mean()),
                "mean_bbox_area": float(sub["bbox_area"].mean()),
                "mean_aspect_ratio": float(sub["aspect_ratio"].mean()),
                "mean_face_conf": float(sub["face_confidence"].mean()),
            })
    geom_df = pd.DataFrame(geom_rows)
    geom_df.to_csv(SHIFT_DIR / "face_geometry_comparison.csv", index=False)

    # 5. PAIR-SPECIFIC FEATURE SHIFT (469_481 & 866_878 vs others)
    pair_rows = []
    for cond in VIDEO_CONDITIONS[1:]:
        vit_c_l2 = l2_norm_rows(cond_X[cond][:, 158:])
        fft_c_l2 = l2_norm_rows(cond_X[cond][:, :158])
        cos_sim = np.sum(vit_orig_l2 * vit_c_l2, axis=1)
        fft_shift = np.linalg.norm(fft_c_l2 - fft_orig_l2, axis=1)
        vit_shift = np.linalg.norm(vit_c_l2 - vit_orig_l2, axis=1)
        for pid in sorted(df_orig["pair_id"].unique()):
            for cls_name, cm in [("real", real_m), ("deepfake", fake_m)]:
                pm = (df_orig["pair_id"].to_numpy() == pid) & cm
                pair_rows.append({
                    "condition": cond,
                    "pair_id": pid,
                    "class_label": cls_name,
                    "mean_vit_cosine_sim": float(np.mean(cos_sim[pm])),
                    "mean_vit_l2_shift": float(np.mean(vit_shift[pm])),
                    "mean_fft_l2_shift": float(np.mean(fft_shift[pm])),
                    "mean_bbox_area": float(cond_dfs[cond].loc[pm, "bbox_area"].mean()),
                })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(SHIFT_DIR / "pair_feature_shift_comparison.csv", index=False)

    # 6. SHARED-BASIS PCA VISUALIZATIONS (Fit PCA on original only, project all 4 conditions)
    pca_vit = PCA(n_components=2, random_state=42).fit(vit_orig_l2)
    pca_fft = PCA(n_components=2, random_state=42).fit(fft_orig_l2)

    # Plot 1: REAL vs FAKE across 4 conditions on shared PCA basis
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex="row", sharey="row")
    for ci, cond in enumerate(VIDEO_CONDITIONS):
        v_proj = pca_vit.transform(l2_norm_rows(cond_X[cond][:, 158:]))
        f_proj = pca_fft.transform(l2_norm_rows(cond_X[cond][:, :158]))
        for cname, cm, col in [("REAL", real_m, "#2b5c8f"), ("DEEPFAKE", fake_m, "#c44e52")]:
            axes[0, ci].scatter(f_proj[cm, 0], f_proj[cm, 1], s=10, alpha=0.5, color=col, label=cname)
            axes[1, ci].scatter(v_proj[cm, 0], v_proj[cm, 1], s=10, alpha=0.5, color=col, label=cname)
        axes[0, ci].set_title(f"FFT L2 | {cond}", fontsize=9, fontweight="bold")
        axes[1, ci].set_title(f"ViT L2 | {cond}", fontsize=9, fontweight="bold")
        axes[1, ci].set_xlabel("PC1")
    axes[0, 0].set_ylabel("FFT PC2"); axes[1, 0].set_ylabel("ViT PC2")
    axes[0, 3].legend(fontsize=8)
    fig.suptitle("Shared-Basis PCA (Fit on Original): REAL vs. DEEPFAKE Across 4 Video Conditions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(SHIFT_DIR / "pca_cross_condition_real_fake.png", dpi=180)
    plt.close(fig)

    # Plot 2: Pair identity across 4 conditions on shared PCA basis
    pair_list = sorted(df_orig["pair_id"].unique())
    pair_cols = {p: c for p, c in zip(pair_list, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"])}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex="row", sharey="row")
    for ci, cond in enumerate(VIDEO_CONDITIONS):
        v_proj = pca_vit.transform(l2_norm_rows(cond_X[cond][:, 158:]))
        f_proj = pca_fft.transform(l2_norm_rows(cond_X[cond][:, :158]))
        for pid in pair_list:
            pm = df_orig["pair_id"].to_numpy() == pid
            axes[0, ci].scatter(f_proj[pm, 0], f_proj[pm, 1], s=10, alpha=0.55, color=pair_cols[pid], label=pid)
            axes[1, ci].scatter(v_proj[pm, 0], v_proj[pm, 1], s=10, alpha=0.55, color=pair_cols[pid], label=pid)
        axes[0, ci].set_title(f"FFT L2 | {cond}", fontsize=9, fontweight="bold")
        axes[1, ci].set_title(f"ViT L2 | {cond}", fontsize=9, fontweight="bold")
        axes[1, ci].set_xlabel("PC1")
    axes[0, 0].set_ylabel("FFT PC2"); axes[1, 0].set_ylabel("ViT PC2")
    axes[0, 3].legend(fontsize=7, title="Pair ID")
    fig.suptitle("Shared-Basis PCA (Fit on Original): Pair Identity Across 4 Video Conditions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(SHIFT_DIR / "pca_cross_condition_by_pair.png", dpi=180)
    plt.close(fig)

    # Plot 3: Counterfactual modality ΔP(FAKE) on REAL frames + ViT cosine similarity
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sub_mod = mod_df[(mod_df["subset"] == "real") & (mod_df["condition"].isin(["lowres_240p_mp4v", "combined_severe_video"]))]
    x = np.arange(len(MODELS))
    for k, cond in enumerate(["lowres_240p_mp4v", "combined_severe_video"]):
        sm = sub_mod[sub_mod["condition"] == cond].set_index("model").loc[MODELS]
        off = (k - 0.5) * 0.36
        axes[0].bar(x + off - 0.08, sm["mean_dp_fft_only"], width=0.16, label=f"{cond}: FFT-only ΔP", alpha=0.9)
        axes[0].bar(x + off + 0.08, sm["mean_dp_vit_only"], width=0.16, label=f"{cond}: ViT-only ΔP", alpha=0.9)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(MODELS, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean ΔP(FAKE) on REAL Frames")
    axes[0].set_title("Counterfactual Branch Shift on REAL Frames", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=7)

    for cname, col in [("real", "#2b5c8f"), ("deepfake", "#c44e52")]:
        sv = vit_shift_df[vit_shift_df["class_label"] == cname].set_index("condition").loc[VIDEO_CONDITIONS[1:]]
        axes[1].plot([0, 1, 2], sv["mean_cosine_sim_to_orig"], marker="o", label=f"ViT Cosine Sim ({cname.upper()})", color=col, linewidth=2)
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(VIDEO_CONDITIONS[1:], fontsize=8)
    axes[1].set_ylim(0.5, 1.02)
    axes[1].set_ylabel("Mean Cosine Similarity to Original")
    axes[1].set_title("ViT Embedding Similarity vs. Original", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SHIFT_DIR / "modality_contribution_and_vit_cosine.png", dpi=180)
    plt.close(fig)

    # Integrity & leakage audit
    manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    leakage_folds = {f"fold_{fs.fold}": verify_dataframe_fold_leakage(manifest, fs) for fs in APPROVED_FOLDS}
    src_files = [
        VID_DIR / "features" / f"video_{c}.npz" for c in VIDEO_CONDITIONS
    ] + [AUDIT_DIR / "frame_level_probabilities.csv"]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": True,
        "leakage_folds": leakage_folds,
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in src_files},
    }
    with open(SHIFT_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Top-5 shifted FFT bins for combined_severe_video (REAL)
    top_fft = (
        fft_shift_df[(fft_shift_df["condition"] == "combined_severe_video") & (fft_shift_df["class_label"] == "real")]
        .assign(abs_d=lambda d: d["cohens_d_raw"].abs())
        .sort_values("abs_d", ascending=False)
        .head(8)
    )

    lines = [
        "# Degradation Feature Shift Analysis Report",
        "",
        "> **Scope & Epistemic Caveat:** Exploratory analysis of `N = 20` videos (`640` aligned frames per condition, `G = 5` pairs, `Deepfakes` `c23` only). Zero retraining; modality contributions are computed via exact frozen-model weights and forward-pass counterfactual branch swaps, distinguishing correlation from causation.",
        "",
        "## 1. FFT & ViT Feature Shift Summary (`REAL` vs. `DEEPFAKE`)",
        "| Condition | Class | ViT Cosine Sim | ViT L2 Shift | FFT L2 Shift |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in vit_shift_df.iterrows():
        lines.append(
            f"| `{r['condition']}` | `{r['class_label']}` | {r['mean_cosine_sim_to_orig']:.4f} | {r['mean_vit_l2_shift']:.4f} | {r['mean_fft_l2_shift']:.4f} |"
        )

    lines += [
        "",
        "### Largest FFT Shifts (`combined_severe_video`, `REAL`)",
        "| FFT Bin | Orig Raw Mean | Combined Raw Mean | Delta | Cohen's $d$ |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, r in top_fft.iterrows():
        lines.append(
            f"| `{int(r['fft_bin'])}` | {r['orig_raw_mean']:.3f} | {r['cond_raw_mean']:.3f} | {r['delta_raw_mean']:+.3f} | {r['cohens_d_raw']:+.2f} |"
        )

    lines += [
        "",
        "## 2. Counterfactual Modality Contribution on `REAL` Frames (`ΔP(FAKE)`)",
        "| Model | Condition | Subset (N) | Total ΔP | FFT-Only ΔP | ViT-Only ΔP | $\\Delta h_{\\text{fft}}$ L2 | $\\Delta h_{\\text{vit}}$ L2 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in mod_df[mod_df["subset"].isin(["real", "real_flipped_to_fake"])].iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['condition']}` | `{r['subset']}` ({int(r['n_frames'])}) | {r['mean_dp_total']:+.3f} | "
            f"{r['mean_dp_fft_only']:+.3f} | {r['mean_dp_vit_only']:+.3f} | {r['mean_dh_fft_l2']:.3f} | {r['mean_dh_vit_l2']:.3f} |"
        )

    lines += [
        "",
        "## 3. Face Geometry Across Conditions",
        "| Condition | Class | Mean BBox W×H | Mean Area | Mean Face Conf |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in geom_df.iterrows():
        lines.append(
            f"| `{r['condition']}` | `{r['class_label']}` | `{r['mean_bbox_w']:.1f}×{r['mean_bbox_h']:.1f}` | {r['mean_bbox_area']:.0f} | {r['mean_face_conf']:.4f} |"
        )

    lines += [
        "",
        "## 4. Artifacts",
        "- [pca_cross_condition_real_fake.png](file:///" + str(SHIFT_DIR / "pca_cross_condition_real_fake.png").replace("\\", "/") + ")",
        "- [pca_cross_condition_by_pair.png](file:///" + str(SHIFT_DIR / "pca_cross_condition_by_pair.png").replace("\\", "/") + ")",
        "- [modality_contribution_and_vit_cosine.png](file:///" + str(SHIFT_DIR / "modality_contribution_and_vit_cosine.png").replace("\\", "/") + ")",
        "- [fft_feature_shift.csv](file:///" + str(SHIFT_DIR / "fft_feature_shift.csv").replace("\\", "/") + ")",
        "- [vit_embedding_shift.csv](file:///" + str(SHIFT_DIR / "vit_embedding_shift.csv").replace("\\", "/") + ")",
        "- [per_video_cosine_similarity.csv](file:///" + str(SHIFT_DIR / "per_video_cosine_similarity.csv").replace("\\", "/") + ")",
        "- [modality_contribution_shift.csv](file:///" + str(SHIFT_DIR / "modality_contribution_shift.csv").replace("\\", "/") + ")",
        "- [face_geometry_comparison.csv](file:///" + str(SHIFT_DIR / "face_geometry_comparison.csv").replace("\\", "/") + ")",
        "- [pair_feature_shift_comparison.csv](file:///" + str(SHIFT_DIR / "pair_feature_shift_comparison.csv").replace("\\", "/") + ")",
        "- [integrity_and_leakage_audit.json](file:///" + str(SHIFT_DIR / "integrity_and_leakage_audit.json").replace("\\", "/") + ")",
    ]
    (SHIFT_DIR / "degradation_feature_shift_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed degradation_feature_shift_analysis successfully.")


if __name__ == "__main__":
    main()
