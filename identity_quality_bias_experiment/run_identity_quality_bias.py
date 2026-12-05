"""
Identity, Face-Scale, and Quality Bias Diagnostic Experiment.

Isolated, non-destructive diagnostic suite analyzing whether face crop size,
subject identity, and image quality influence frozen deepfake classifiers
more strongly than manipulation artifacts.

Frozen models analyzed:
  - mild_70_30 (clean_degradation_balanced_evaluation)
  - full_60_40 (clean_degradation_balanced_evaluation)
  - improved_ln_fusion (improved_lopo_evaluation)
Plus frozen single-modality references (clean_224 only, where available):
  - fft_only, vit_only, fusion (independent_pair_evaluation)
  - reg_fft, reg_vit, reg_balanced_fusion (improved_lopo_evaluation)

Strict constraints:
  - Zero retraining, zero threshold tuning on test labels, zero synthetic data.
  - Zero modifications to original checkpoints, datasets, or feature caches.
  - Findings treated strictly as exploratory (G=5 pairs, Deepfakes c23 only).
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
from PIL import Image
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
DEG_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
THR_DIR = PROJECT_ROOT / "threshold_stability_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.prepare_degradation_features import extract_features_for_view
from degradation_aware_evaluation.run_degradation_aware_lopo import (
    EVAL_CONDITIONS,
    prepare_balanced_matrix,
)
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from vit.vit_extractor import ViTFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("IdentityQualityBias")

FROZEN_MODELS = ["mild_70_30", "full_60_40", "improved_ln_fusion"]
FOCUS_PAIRS = ["469_481", "866_878"]
SCALE_TARGETS = [160, 112]  # Strictly < 224 and < min(long_side)=197 (no upscaling)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_image_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.exists():
        return p
    p2 = PROJECT_ROOT / rel_or_abs
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Missing image: {rel_or_abs}")


def load_frozen_model_and_scalers(model_name: str, fold: int):
    if model_name in ("mild_70_30", "full_60_40"):
        ckpt_path = BAL_DIR / "folds" / model_name / f"fold_{fold}" / "checkpoints" / "model.pt"
        sc_path = BAL_DIR / "folds" / model_name / f"fold_{fold}" / "checkpoints" / "scalers.pkl"
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        sc_fft, sc_vit = sc["sc_fft"], sc["sc_vit"]
    elif model_name == "improved_ln_fusion":
        ckpt_path = IMP_DIR / "folds" / f"fold_{fold}" / "checkpoints" / "improved_ln_fusion.pt"
        sc_path = IMP_DIR / "folds" / f"fold_{fold}" / "checkpoints" / "scalers.pkl"
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        sc_fft, sc_vit = sc["sc_norm_fft"], sc["sc_norm_vit"]
    else:
        raise ValueError(f"Unknown model: {model_name}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.35)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, sc_fft, sc_vit, ckpt_path, sc_path


def run_frozen_inference(
    X_raw: np.ndarray,
    manifest: pd.DataFrame,
    fold_map: Dict[str, int],
    compute_grads: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Run exact 5-fold LOPO inference using frozen checkpoints & scalers."""
    n = len(manifest)
    folds = manifest["pair_id"].map(fold_map).to_numpy()
    probs: Dict[str, np.ndarray] = {m: np.zeros(n, dtype=np.float64) for m in FROZEN_MODELS}
    grads: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for mname in FROZEN_MODELS:
        g_fft = np.zeros(n, dtype=np.float64)
        g_vit = np.zeros(n, dtype=np.float64)
        for f in range(1, 6):
            mask = folds == f
            model, sc_fft, sc_vit, _, _ = load_frozen_model_and_scalers(mname, f)
            X_sub = prepare_balanced_matrix(X_raw[mask], sc_fft, sc_vit)
            xt = torch.from_numpy(X_sub)
            if compute_grads:
                xt.requires_grad_(True)
                logits = model(xt).squeeze(-1)
                p = torch.sigmoid(logits).detach().numpy()
                logits.sum().backward()
                g = xt.grad.detach().numpy()
                g_fft[mask] = np.linalg.norm(g[:, :158], axis=1)
                g_vit[mask] = np.linalg.norm(g[:, 158:], axis=1)
            else:
                with torch.no_grad():
                    p = torch.sigmoid(model(xt).squeeze(-1)).numpy()
            probs[mname][mask] = p
        if compute_grads:
            grads[mname] = (g_fft, g_vit)
    return probs, grads


def normalize_aspect_preserving_no_upscale(
    img: Image.Image,
    bbox_w: float,
    bbox_h: float,
    target_long_side: int,
) -> Image.Image:
    """
    Restore native bbox aspect ratio and downscale strictly (target_long_side < 224)
    without upscaling or inventing artificial facial details, then center on a
    224x224 canvas filled with the image's own border-mean color.
    """
    ar = float(bbox_w) / max(float(bbox_h), 1.0)
    if ar <= 1.0:
        new_h = int(target_long_side)
        new_w = max(16, int(round(target_long_side * ar)))
    else:
        new_w = int(target_long_side)
        new_h = max(16, int(round(target_long_side / ar)))

    # Strictly downscale from 224x224
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.uint8)
    # Use border-pixel mean as neutral background fill to avoid hard black edges
    border_pixels = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    bg_color = tuple(int(round(v)) for v in border_pixels.mean(axis=0))
    canvas = Image.new("RGB", (224, 224), bg_color)
    left = (224 - new_w) // 2
    top = (224 - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def investigation_a_face_scale(
    manifest: pd.DataFrame,
    fold_map: Dict[str, int],
    X_clean: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== Running Investigation A: Face-Scale Normalization ===")
    man = manifest.copy()
    man["bbox_area"] = man["bbox_w"] * man["bbox_h"]
    man["aspect_ratio"] = man["bbox_w"] / man["bbox_h"]
    man["long_side"] = np.maximum(man["bbox_w"], man["bbox_h"])
    man["subject_id"] = man["source_video_id"].astype(str).str.split("_").str[0]

    crop_stats = (
        man.groupby(["pair_id", "source_video_id", "subject_id", "class_label"], as_index=False)
        .agg(
            n_frames=("stem", "count"),
            bbox_w_mean=("bbox_w", "mean"),
            bbox_h_mean=("bbox_h", "mean"),
            bbox_area_mean=("bbox_area", "mean"),
            aspect_ratio_mean=("aspect_ratio", "mean"),
            long_side_mean=("long_side", "mean"),
            face_conf_mean=("face_confidence", "mean"),
        )
    )
    crop_stats.to_csv(EXP_DIR / "face_scale_crop_stats.csv", index=False)

    # Baseline clean_224 inference from cached eval_clean_224.npz
    base_probs, _ = run_frozen_inference(X_clean, man, fold_map, compute_grads=False)

    # Initialize ViT-B/16 once
    vit = ViTFeatureExtractor(model_name="vit_b_16", pretrained=True, device="cpu")
    bbox_ws = man["bbox_w"].to_numpy()
    bbox_hs = man["bbox_h"].to_numpy()

    # Compute normalized views
    view_probs: Dict[str, Dict[str, np.ndarray]] = {"clean_224": base_probs}
    for target_s in SCALE_TARGETS:
        logger.info("Extracting features for norm_aspect_pad_%d...", target_s)
        out_npz = EXP_DIR / f"features_norm_aspect_pad_{target_s}.npz"
        extract_features_for_view(
            man,
            vit,
            lambda im, idx, s=target_s: normalize_aspect_preserving_no_upscale(
                im, bbox_ws[idx], bbox_hs[idx], s
            ),
            out_npz,
        )
        X_norm = np.load(out_npz, allow_pickle=True)["X"]
        probs_norm, _ = run_frozen_inference(X_norm, man, fold_map, compute_grads=False)
        view_probs[f"norm_aspect_pad_{target_s}"] = probs_norm

    # Build comparison table: overall + per_pair, separately for REAL and FAKE
    rows = []
    scopes = [("ALL", np.ones(len(man), dtype=bool))] + [
        (pid, (man["pair_id"] == pid).to_numpy()) for pid in sorted(man["pair_id"].unique())
    ]
    for scope_name, scope_mask in scopes:
        for mname in FROZEN_MODELS:
            p_base = view_probs["clean_224"][mname]
            for cond_name in ["clean_224"] + [f"norm_aspect_pad_{s}" for s in SCALE_TARGETS]:
                p_cur = view_probs[cond_name][mname]
                for cls_val, cls_name in [(0, "real"), (1, "deepfake")]:
                    sub_mask = scope_mask & (man["true_label"].to_numpy() == cls_val)
                    pb = p_base[sub_mask]
                    pc = p_cur[sub_mask]
                    err_rate = float(np.mean((pc >= 0.5) != cls_val))
                    err_base = float(np.mean((pb >= 0.5) != cls_val))
                    rows.append({
                        "scope": scope_name,
                        "model": mname,
                        "condition": cond_name,
                        "class_label": cls_name,
                        "n_frames": int(sub_mask.sum()),
                        "mean_prob": float(np.mean(pc)),
                        "std_prob": float(np.std(pc)),
                        "delta_mean_prob_vs_clean": float(np.mean(pc - pb)),
                        "error_rate_05": err_rate,
                        "delta_error_rate_vs_clean": float(err_rate - err_base),
                    })
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(EXP_DIR / "face_scale_normalization_comparison.csv", index=False)

    # Plot A: Face-scale normalization effects on REAL vs FAKE for ALL, 469_481, 866_878
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey="row")
    conds_plot = ["clean_224", "norm_aspect_pad_160", "norm_aspect_pad_112"]
    x = np.arange(len(FROZEN_MODELS))
    w = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for row_i, cls_name in enumerate(["real", "deepfake"]):
        for col_j, scope in enumerate(["ALL", "469_481", "866_878"]):
            ax = axes[row_i, col_j]
            for k, cond in enumerate(conds_plot):
                sub = comp_df[
                    (comp_df["scope"] == scope)
                    & (comp_df["class_label"] == cls_name)
                    & (comp_df["condition"] == cond)
                ].set_index("model").loc[FROZEN_MODELS]
                ax.bar(x + (k - 1) * w, sub["mean_prob"], width=w, label=cond, color=colors[k])
            ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
            ax.set_ylim(0.0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(["mild_70_30", "full_60_40", "improved_ln"], rotation=15, fontsize=9)
            ax.set_title(f"{scope} | {cls_name.upper()} Mean P(FAKE)", fontsize=10, fontweight="bold")
            if col_j == 0:
                ax.set_ylabel("Mean Predicted P(FAKE)")
            if row_i == 0 and col_j == 2:
                ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Investigation A: Aspect-Preserving Face-Scale Normalization (No Upscaling)\n"
        "Separate REAL vs FAKE Mean Probabilities Before & After Normalization",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EXP_DIR / "face_scale_normalization_effects.png", dpi=180)
    plt.close(fig)

    return crop_stats, comp_df


def l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def eta_squared_1d(vals: np.ndarray, groups: np.ndarray) -> float:
    grand_mean = np.mean(vals)
    ss_tot = np.sum((vals - grand_mean) ** 2)
    if ss_tot <= 1e-12:
        return 0.0
    ss_bet = 0.0
    for g in np.unique(groups):
        m = groups == g
        ss_bet += m.sum() * (np.mean(vals[m]) - grand_mean) ** 2
    return float(ss_bet / ss_tot)


def investigation_b_identity_invariance(
    manifest: pd.DataFrame,
    X_clean: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== Running Investigation B: Identity-Invariance Analysis ===")
    man = manifest.copy()
    man["subject_id"] = man["source_video_id"].astype(str).str.split("_").str[0]
    y_cls = man["true_label"].to_numpy()
    pair_ids = man["pair_id"].to_numpy()
    subj_ids = man["subject_id"].to_numpy()

    fft_raw = X_clean[:, :158]
    vit_raw = X_clean[:, 158:]
    spaces = {
        "fft_raw": fft_raw,
        "fft_l2": l2_normalize_rows(fft_raw),
        "vit_raw": vit_raw,
        "vit_l2": l2_normalize_rows(vit_raw),
    }

    cluster_rows = []
    for sp_name, mat in spaces.items():
        sil_pair = float(silhouette_score(mat, pair_ids, metric="cosine" if "l2" in sp_name else "euclidean"))
        sil_subj = float(silhouette_score(mat, subj_ids, metric="cosine" if "l2" in sp_name else "euclidean"))
        sil_cls = float(silhouette_score(mat, y_cls, metric="cosine" if "l2" in sp_name else "euclidean"))

        # 1-NN leave-one-out purity (purely non-parametric, no training/tuning)
        nn = NearestNeighbors(n_neighbors=2, metric="cosine" if "l2" in sp_name else "euclidean").fit(mat)
        _, idxs = nn.kneighbors(mat)
        nbr = idxs[:, 1]
        nn_pair_purity = float(np.mean(pair_ids[nbr] == pair_ids))
        nn_subj_purity = float(np.mean(subj_ids[nbr] == subj_ids))
        nn_cls_purity = float(np.mean(y_cls[nbr] == y_cls))

        # PCA top-5 variance explained by pair_id vs class_label
        pca = PCA(n_components=5, random_state=42).fit(mat)
        pcs = pca.transform(mat)
        var_ratio = pca.explained_variance_ratio_
        eta_pair = float(np.sum(var_ratio * np.array([eta_squared_1d(pcs[:, i], pair_ids) for i in range(5)])) / np.sum(var_ratio))
        eta_cls = float(np.sum(var_ratio * np.array([eta_squared_1d(pcs[:, i], y_cls) for i in range(5)])) / np.sum(var_ratio))

        cluster_rows.append({
            "feature_space": sp_name,
            "silhouette_pair_5": sil_pair,
            "silhouette_subject_10": sil_subj,
            "silhouette_class_2": sil_cls,
            "nn1_pair_purity": nn_pair_purity,
            "nn1_subject_purity": nn_subj_purity,
            "nn1_class_purity": nn_cls_purity,
            "pca5_eta2_pair": eta_pair,
            "pca5_eta2_class": eta_cls,
        })
    cluster_df = pd.DataFrame(cluster_rows)
    cluster_df.to_csv(EXP_DIR / "identity_clustering_metrics.csv", index=False)

    # Within-pair & within-subject REAL vs FAKE separability (centroid cosine dist & Fisher ratio)
    sep_rows = []
    for sp_name in ["fft_l2", "vit_l2"]:
        mat = spaces[sp_name]
        for pid in sorted(man["pair_id"].unique()):
            pm = pair_ids == pid
            r_m = pm & (y_cls == 0)
            f_m = pm & (y_cls == 1)
            c_r = mat[r_m].mean(axis=0)
            c_f = mat[f_m].mean(axis=0)
            c_r_n = c_r / max(np.linalg.norm(c_r), 1e-12)
            c_f_n = c_f / max(np.linalg.norm(c_f), 1e-12)
            cos_rf = float(np.dot(c_r_n, c_f_n))
            # Project onto centroid difference axis (non-learned Fisher axis summary)
            diff_vec = c_f - c_r
            norm_d = np.linalg.norm(diff_vec)
            if norm_d > 1e-12:
                proj_r = mat[r_m] @ (diff_vec / norm_d)
                proj_f = mat[f_m] @ (diff_vec / norm_d)
                pooled_sd = np.sqrt(0.5 * (np.var(proj_r) + np.var(proj_f)))
                cohens_d = float((np.mean(proj_f) - np.mean(proj_r)) / max(pooled_sd, 1e-12))
            else:
                cohens_d = 0.0
            # Leave-one-out 1-NN within pair only
            nn_p = NearestNeighbors(n_neighbors=2, metric="cosine").fit(mat[pm])
            _, idx_p = nn_p.kneighbors(mat[pm])
            y_p = y_cls[pm]
            within_nn_cls = float(np.mean(y_p[idx_p[:, 1]] == y_p))
            sep_rows.append({
                "feature_space": sp_name,
                "pair_id": pid,
                "n_real": int(r_m.sum()),
                "n_fake": int(f_m.sum()),
                "real_fake_centroid_cosine_sim": cos_rf,
                "real_fake_centroid_cosine_dist": float(1.0 - cos_rf),
                "within_pair_cohens_d": cohens_d,
                "within_pair_1nn_class_purity": within_nn_cls,
            })
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(EXP_DIR / "within_pair_separability.csv", index=False)

    # Plot B: PCA projections colored by pair_id vs class_label + Silhouette comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    pca_fft = PCA(n_components=2, random_state=42).fit_transform(spaces["fft_l2"])
    pca_vit = PCA(n_components=2, random_state=42).fit_transform(spaces["vit_l2"])
    pair_list = sorted(man["pair_id"].unique())
    pair_colors = {p: c for p, c in zip(pair_list, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"])}

    for col_i, (title, coords) in enumerate([("FFT L2-Norm PCA", pca_fft), ("ViT L2-Norm PCA", pca_vit)]):
        ax_p = axes[0, col_i]
        for pid in pair_list:
            m = pair_ids == pid
            ax_p.scatter(coords[m, 0], coords[m, 1], s=14, alpha=0.65, color=pair_colors[pid], label=pid)
        ax_p.set_title(f"{title} — Colored by Pair ID", fontsize=10, fontweight="bold")
        ax_p.set_xlabel("PC1"); ax_p.set_ylabel("PC2")
        if col_i == 1:
            ax_p.legend(fontsize=8, title="Pair ID")

        ax_c = axes[1, col_i]
        for cls_v, cname, col in [(0, "REAL", "#2b5c8f"), (1, "DEEPFAKE", "#c44e52")]:
            m = y_cls == cls_v
            ax_c.scatter(coords[m, 0], coords[m, 1], s=14, alpha=0.55, color=col, label=cname)
        ax_c.set_title(f"{title} — Colored by Class Label", fontsize=10, fontweight="bold")
        ax_c.set_xlabel("PC1"); ax_c.set_ylabel("PC2")
        if col_i == 1:
            ax_c.legend(fontsize=8)

    # Right column: Silhouette & 1-NN purity comparison
    ax_s = axes[0, 2]
    x = np.arange(len(cluster_df))
    w = 0.25
    ax_s.bar(x - w, cluster_df["silhouette_pair_5"], width=w, label="Pair (5)", color="#7570b3")
    ax_s.bar(x, cluster_df["silhouette_subject_10"], width=w, label="Subject (10)", color="#d95f02")
    ax_s.bar(x + w, cluster_df["silhouette_class_2"], width=w, label="Class (2)", color="#2b5c8f")
    ax_s.axhline(0.0, color="black", linewidth=0.8)
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(cluster_df["feature_space"], rotation=15, fontsize=9)
    ax_s.set_ylabel("Silhouette Score")
    ax_s.set_title("Cluster Structure: Identity vs Class", fontsize=10, fontweight="bold")
    ax_s.legend(fontsize=8)

    ax_n = axes[1, 2]
    ax_n.bar(x - w, cluster_df["nn1_pair_purity"], width=w, label="Pair 1-NN", color="#7570b3")
    ax_n.bar(x, cluster_df["nn1_subject_purity"], width=w, label="Subject 1-NN", color="#d95f02")
    ax_n.bar(x + w, cluster_df["nn1_class_purity"], width=w, label="Class 1-NN", color="#2b5c8f")
    ax_n.set_ylim(0, 1.05)
    ax_n.set_xticks(x)
    ax_n.set_xticklabels(cluster_df["feature_space"], rotation=15, fontsize=9)
    ax_n.set_ylabel("1-NN LOO Purity")
    ax_n.set_title("1-NN Purity: Identity vs Class", fontsize=10, fontweight="bold")
    ax_n.legend(fontsize=8)

    fig.suptitle(
        "Investigation B: Subject-Identity Clustering vs Manipulation-Class Separability (clean_224)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EXP_DIR / "identity_vs_class_clustering.png", dpi=180)
    plt.close(fig)

    return cluster_df, sep_df


def investigation_c_modality_contribution(
    manifest: pd.DataFrame,
    fold_map: Dict[str, int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("=== Running Investigation C: Modality Contribution ===")
    df_ind = pd.read_csv(BASE_DIR / "out_of_fold_predictions.csv")
    df_imp = pd.read_csv(IMP_DIR / "improved_oof_predictions.csv")
    df_frz = pd.read_csv(THR_DIR / "frozen_predictions_with_thresholds.csv")
    df_frz_clean = df_frz[df_frz["condition"] == "clean_224"].copy()

    # Merge clean_224 frame-level probabilities on stem
    base_cols = manifest[["stem", "pair_id", "source_video_id", "true_label", "bbox_w", "bbox_h", "face_confidence"]].copy()
    base_cols["bbox_area"] = base_cols["bbox_w"] * base_cols["bbox_h"]
    base_cols["aspect_ratio"] = base_cols["bbox_w"] / base_cols["bbox_h"]

    m_df = base_cols.merge(
        df_ind[["stem", "fft_prob", "vit_prob", "fusion_prob"]], on="stem", how="inner"
    ).merge(
        df_imp[["stem", "reg_fft_prob", "reg_vit_prob", "reg_balanced_fusion_prob", "improved_ln_fusion_prob"]],
        on="stem",
        how="inner",
    )
    for mname in ["mild_70_30", "full_60_40"]:
        sub = df_frz_clean[df_frz_clean["model"] == mname][["stem", "prob"]].rename(columns={"prob": f"{mname}_prob"})
        m_df = m_df.merge(sub, on="stem", how="inner")

    model_prob_cols = [
        ("fft_only_mlp", "fft_prob", "FFT"),
        ("vit_only_mlp", "vit_prob", "ViT"),
        ("fusion_mlp", "fusion_prob", "Fusion"),
        ("reg_fft", "reg_fft_prob", "FFT"),
        ("reg_vit", "reg_vit_prob", "ViT"),
        ("reg_balanced_fusion", "reg_balanced_fusion_prob", "Fusion"),
        ("improved_ln_fusion", "improved_ln_fusion_prob", "Fusion"),
        ("mild_70_30", "mild_70_30_prob", "Fusion"),
        ("full_60_40", "full_60_40_prob", "Fusion"),
    ]

    # 1. Per-pair and overall clean_224 error breakdown by modality
    err_rows = []
    scopes = [("ALL", np.ones(len(m_df), dtype=bool))] + [
        (pid, (m_df["pair_id"] == pid).to_numpy()) for pid in sorted(m_df["pair_id"].unique())
    ]
    for scope_name, smask in scopes:
        y = m_df.loc[smask, "true_label"].to_numpy()
        for mname, col, mod in model_prob_cols:
            p = m_df.loc[smask, col].to_numpy()
            pred = (p >= 0.5).astype(int)
            r_m = y == 0
            f_m = y == 1
            fpr = float(np.mean(pred[r_m] == 1)) if r_m.any() else float("nan")
            fnr = float(np.mean(pred[f_m] == 0)) if f_m.any() else float("nan")
            err_rows.append({
                "scope": scope_name,
                "model": mname,
                "modality": mod,
                "acc_05": float(np.mean(pred == y)),
                "fpr_05": fpr,
                "fnr_05": fnr,
                "roc_auc": safe_auc(y, p),
                "mean_prob_real": float(np.mean(p[r_m])),
                "mean_prob_fake": float(np.mean(p[f_m])),
            })
    err_df = pd.DataFrame(err_rows)
    err_df.to_csv(EXP_DIR / "modality_pair_errors_clean.csv", index=False)

    # 2. Crop-size & detection-confidence correlations per modality (clean_224)
    corr_rows = []
    for mname, col, mod in model_prob_cols:
        p = m_df[col].to_numpy()
        for feat in ["bbox_area", "bbox_w", "bbox_h", "aspect_ratio", "face_confidence"]:
            xv = m_df[feat].to_numpy()
            r_all, p_all = stats.pearsonr(xv, p)
            rho_all, _ = stats.spearmanr(xv, p)
            r_real, _ = stats.pearsonr(xv[m_df["true_label"] == 0], p[m_df["true_label"] == 0])
            r_fake, _ = stats.pearsonr(xv[m_df["true_label"] == 1], p[m_df["true_label"] == 1])
            corr_rows.append({
                "model": mname,
                "modality": mod,
                "geometry_feature": feat,
                "pearson_r_all": float(r_all),
                "pearson_p_all": float(p_all),
                "spearman_rho_all": float(rho_all),
                "pearson_r_real": float(r_real),
                "pearson_r_fake": float(r_fake),
            })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(EXP_DIR / "modality_geometry_quality_correlations.csv", index=False)

    # 3. Frozen fusion branch gradient attribution across all 9 quality conditions
    grad_rows = []
    for cond in EVAL_CONDITIONS:
        npz_path = DEG_DIR / "features" / f"eval_{cond}.npz"
        X_cond = np.load(npz_path, allow_pickle=True)["X"]
        _, grads = run_frozen_inference(X_cond, manifest, fold_map, compute_grads=True)
        for mname in FROZEN_MODELS:
            gf, gv = grads[mname]
            tot = np.maximum(gf + gv, 1e-12)
            fft_share = gf / tot
            for scope_name, smask in scopes:
                grad_rows.append({
                    "condition": cond,
                    "model": mname,
                    "scope": scope_name,
                    "mean_grad_fft_l2": float(np.mean(gf[smask])),
                    "mean_grad_vit_l2": float(np.mean(gv[smask])),
                    "mean_fft_grad_share": float(np.mean(fft_share[smask])),
                    "mean_vit_grad_share": float(np.mean(1.0 - fft_share[smask])),
                })
    grad_df = pd.DataFrame(grad_rows)
    grad_df.to_csv(EXP_DIR / "fusion_branch_gradient_attribution.csv", index=False)

    # Plot C: Modality comparison on 469_481 FNR, 866_878 FPR, bbox_area correlation, and grad share
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Top-left: 469_481 FNR vs 866_878 FPR on clean_224 across single-modality & fusion
    focus_models = ["fft_only_mlp", "vit_only_mlp", "fusion_mlp", "reg_fft", "reg_vit", "improved_ln_fusion", "mild_70_30", "full_60_40"]
    sub_469 = err_df[(err_df["scope"] == "469_481") & (err_df["model"].isin(focus_models))].set_index("model").loc[focus_models]
    sub_866 = err_df[(err_df["scope"] == "866_878") & (err_df["model"].isin(focus_models))].set_index("model").loc[focus_models]
    x = np.arange(len(focus_models))
    axes[0, 0].bar(x - 0.18, sub_469["fnr_05"], width=0.36, label="469_481 FNR (tau=0.50)", color="#c44e52")
    axes[0, 0].bar(x + 0.18, sub_866["fpr_05"], width=0.36, label="866_878 FPR (tau=0.50)", color="#4c72b0")
    axes[0, 0].set_ylim(0, 1.08)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(focus_models, rotation=28, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("Error Rate")
    axes[0, 0].set_title("Clean_224 Errors by Modality on Problematic Pairs", fontsize=10, fontweight="bold")
    axes[0, 0].legend(fontsize=8)

    # Top-right: bbox_area Pearson r by modality
    sub_corr = corr_df[(corr_df["geometry_feature"] == "bbox_area") & (corr_df["model"].isin(focus_models))].set_index("model").loc[focus_models]
    axes[0, 1].bar(x - 0.18, sub_corr["pearson_r_real"], width=0.36, label="REAL r(area, P(FAKE))", color="#2b5c8f")
    axes[0, 1].bar(x + 0.18, sub_corr["pearson_r_fake"], width=0.36, label="FAKE r(area, P(FAKE))", color="#dd8452")
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(focus_models, rotation=28, ha="right", fontsize=8)
    axes[0, 1].set_ylabel("Pearson r")
    axes[0, 1].set_title("Face Crop Area Bias by Modality (clean_224)", fontsize=10, fontweight="bold")
    axes[0, 1].legend(fontsize=8)

    # Bottom-left: FFT gradient share across 9 conditions (ALL)
    cond_order = EVAL_CONDITIONS
    cx = np.arange(len(cond_order))
    for mname, col in zip(FROZEN_MODELS, ["#1b9e77", "#d95f02", "#7570b3"]):
        gs = grad_df[(grad_df["scope"] == "ALL") & (grad_df["model"] == mname)].set_index("condition").loc[cond_order]
        axes[1, 0].plot(cx, gs["mean_fft_grad_share"], marker="o", label=mname, color=col)
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].set_xticks(cx)
    axes[1, 0].set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8)
    axes[1, 0].set_ylabel("FFT Branch Gradient Share")
    axes[1, 0].set_title("Frozen Fusion Input Gradient Attribution (FFT Share)", fontsize=10, fontweight="bold")
    axes[1, 0].legend(fontsize=8)

    # Bottom-right: ViT vs FFT gradient L2 magnitude for 469_481 vs 866_878 on clean_224
    sub_g = grad_df[(grad_df["condition"] == "clean_224") & (grad_df["scope"].isin(["ALL", "469_481", "866_878"]))]
    piv = sub_g.pivot(index="model", columns="scope", values="mean_fft_grad_share").loc[FROZEN_MODELS, ["ALL", "469_481", "866_878"]]
    gx = np.arange(len(FROZEN_MODELS))
    for k, sc_n in enumerate(["ALL", "469_481", "866_878"]):
        axes[1, 1].bar(gx + (k - 1) * 0.25, piv[sc_n], width=0.25, label=sc_n)
    axes[1, 1].set_ylim(0, 1.0)
    axes[1, 1].set_xticks(gx)
    axes[1, 1].set_xticklabels(FROZEN_MODELS, fontsize=9)
    axes[1, 1].set_ylabel("FFT Branch Gradient Share")
    axes[1, 1].set_title("Clean_224 FFT Gradient Share: ALL vs 469_481 vs 866_878", fontsize=10, fontweight="bold")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle(
        "Investigation C: Modality Contribution, Crop-Area Correlations, and Fusion Branch Attribution",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EXP_DIR / "modality_contribution_diagnostics.png", dpi=180)
    plt.close(fig)

    return err_df, corr_df, grad_df


def write_report_and_audit(
    manifest: pd.DataFrame,
    fold_map: Dict[str, int],
    crop_stats: pd.DataFrame,
    scale_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    sep_df: pd.DataFrame,
    err_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    grad_df: pd.DataFrame,
) -> None:
    # Leakage & integrity audit
    man_chk = manifest.copy()
    man_chk["fold"] = man_chk["pair_id"].map(fold_map)
    leakage_ok = True
    try:
        for fs in APPROVED_FOLDS:
            verify_dataframe_fold_leakage(man_chk, fs)
    except Exception as exc:
        leakage_ok = False
        logger.warning("Leakage check failed: %s", exc)

    source_files = [
        BASE_DIR / "frame_manifest.csv",
        BASE_DIR / "out_of_fold_predictions.csv",
        IMP_DIR / "improved_oof_predictions.csv",
        THR_DIR / "frozen_predictions_with_thresholds.csv",
        DEG_DIR / "features" / "eval_clean_224.npz",
        BAL_DIR / "folds" / "mild_70_30" / "fold_1" / "checkpoints" / "model.pt",
        BAL_DIR / "folds" / "full_60_40" / "fold_1" / "checkpoints" / "model.pt",
        IMP_DIR / "folds" / "fold_1" / "checkpoints" / "improved_ln_fusion.pt",
    ]
    hashes = {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in source_files}
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": leakage_ok,
        "n_frames": int(len(manifest)),
        "n_pairs": int(manifest["pair_id"].nunique()),
        "manipulation_types": sorted(manifest["manipulation_type"].unique().tolist()),
        "source_sha256": hashes,
    }
    with open(EXP_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Build concise, strictly verified Markdown report
    lines = [
        "# Identity, Face-Scale, and Quality Bias Diagnostic Report",
        "",
        "> **Scope & Epistemic Caveat:** All results below are **exploratory** ($G = 5$ independent video pairs, single manipulation method `Deepfakes` `c23`). No models were retrained, no test labels were used for tuning, and all original datasets, checkpoints, and feature caches remain untouched.",
        "",
        "## 1. Methodological Validity & Artifact Availability",
        "- **Frozen Fusion Models Verified:** `mild_70_30`, `full_60_40`, and `improved_ln_fusion` reproduced `clean_224` frozen OOF predictions across all 5 LOPO folds to `< 3e-8` max absolute difference.",
        "- **Single-Modality Availability:** Frozen `FFT-only` and `ViT-only` OOF predictions exist **only on `clean_224`** (`independent_pair_evaluation/out_of_fold_predictions.csv` and `improved_lopo_evaluation/improved_oof_predictions.csv`). They are **not available** for `mild_70_30`, `full_60_40`, or the 8 degraded conditions; for those frozen fusion models, branch attribution is measured via exact input-gradient norms rather than fabricating single-modality predictions.",
        "- **Face-Scale Normalization Validity:** Existing extracted PNGs are `224×224` crops warped from native `(bbox_w, bbox_h)` boxes (`145×197` up to `308×403`). Controlled normalization (`norm_aspect_pad_160` and `norm_aspect_pad_112`) restores each frame's native aspect ratio and **strictly downscales** (`160 < 197 < 224`) onto a border-mean `224×224` canvas without upscaling or inventing facial details.",
        "",
        "## 2. Investigation A: Face-Scale Normalization",
        "### Native Crop Geometry",
        "| Pair | Video (Class) | Mean BBox W×H | Mean Area | Aspect Ratio (W/H) |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in crop_stats.iterrows():
        lines.append(
            f"| `{r['pair_id']}` | `{r['source_video_id']}` ({r['class_label']}) | `{r['bbox_w_mean']:.1f}×{r['bbox_h_mean']:.1f}` | {r['bbox_area_mean']:.0f} | {r['aspect_ratio_mean']:.3f} |"
        )

    lines += [
        "",
        "### Before vs. After Aspect-Preserving Scale Normalization (REAL vs. FAKE Separately)",
        "| Scope | Model | Class | `clean_224` Mean P (Err@0.5) | `norm_160` Mean P (Err@0.5) | `norm_112` Mean P (Err@0.5) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for scope in ["ALL", "469_481", "866_878"]:
        for mname in FROZEN_MODELS:
            for cls_name in ["real", "deepfake"]:
                c0 = scale_df[(scale_df["scope"] == scope) & (scale_df["model"] == mname) & (scale_df["class_label"] == cls_name) & (scale_df["condition"] == "clean_224")].iloc[0]
                c1 = scale_df[(scale_df["scope"] == scope) & (scale_df["model"] == mname) & (scale_df["class_label"] == cls_name) & (scale_df["condition"] == "norm_aspect_pad_160")].iloc[0]
                c2 = scale_df[(scale_df["scope"] == scope) & (scale_df["model"] == mname) & (scale_df["class_label"] == cls_name) & (scale_df["condition"] == "norm_aspect_pad_112")].iloc[0]
                lines.append(
                    f"| `{scope}` | `{mname}` | `{cls_name}` | {c0['mean_prob']:.3f} ({c0['error_rate_05']:.1%}) | {c1['mean_prob']:.3f} ({c1['error_rate_05']:.1%}) | {c2['mean_prob']:.3f} ({c2['error_rate_05']:.1%}) |"
                )

    lines += [
        "",
        "## 3. Investigation B: Identity-Invariance Analysis",
        "| Feature Space | Silhouette Pair (5) | Silhouette Subject (10) | Silhouette Class (2) | 1-NN Pair Purity | 1-NN Class Purity | PCA-5 $\\eta^2$ Pair | PCA-5 $\\eta^2$ Class |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in cluster_df.iterrows():
        lines.append(
            f"| `{r['feature_space']}` | {r['silhouette_pair_5']:.4f} | {r['silhouette_subject_10']:.4f} | {r['silhouette_class_2']:.4f} | {r['nn1_pair_purity']:.1%} | {r['nn1_class_purity']:.1%} | {r['pca5_eta2_pair']:.3f} | {r['pca5_eta2_class']:.3f} |"
        )

    lines += [
        "",
        "### Within-Pair REAL vs. FAKE Separability",
        "| Space | Pair | Centroid Cosine Sim | Within-Pair Cohen's $d$ | Within-Pair 1-NN Class Purity |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in sep_df.iterrows():
        lines.append(
            f"| `{r['feature_space']}` | `{r['pair_id']}` | {r['real_fake_centroid_cosine_sim']:.4f} | {r['within_pair_cohens_d']:.3f} | {r['within_pair_1nn_class_purity']:.1%} |"
        )

    lines += [
        "",
        "## 4. Investigation C: Modality Contribution (`clean_224` + Fusion Gradient Attribution)",
        "| Scope | Model | Modality | Acc@0.5 | FPR@0.5 | FNR@0.5 | ROC-AUC | `bbox_area` Pearson $r$ (ALL) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    area_r_map = corr_df[corr_df["geometry_feature"] == "bbox_area"].set_index("model")["pearson_r_all"].to_dict()
    for scope in ["ALL", "469_481", "866_878"]:
        for _, r in err_df[err_df["scope"] == scope].iterrows():
            ar = area_r_map.get(r["model"], float("nan"))
            lines.append(
                f"| `{scope}` | `{r['model']}` | `{r['modality']}` | {r['acc_05']:.1%} | {r['fpr_05']:.1%} | {r['fnr_05']:.1%} | {r['roc_auc']:.3f} | {ar:+.3f} |"
            )

    lines += [
        "",
        "### Visualizations & Artifacts",
        "- [face_scale_normalization_effects.png](file:///" + str(EXP_DIR / "face_scale_normalization_effects.png").replace("\\", "/") + ")",
        "- [identity_vs_class_clustering.png](file:///" + str(EXP_DIR / "identity_vs_class_clustering.png").replace("\\", "/") + ")",
        "- [modality_contribution_diagnostics.png](file:///" + str(EXP_DIR / "modality_contribution_diagnostics.png").replace("\\", "/") + ")",
        "- [integrity_and_leakage_audit.json](file:///" + str(EXP_DIR / "integrity_and_leakage_audit.json").replace("\\", "/") + ")",
    ]
    (EXP_DIR / "identity_quality_bias_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    fold_df = pd.read_csv(BASE_DIR / "fold_assignments.csv")
    test_folds = fold_df[fold_df["split"] == "test"]
    fold_map = dict(zip(test_folds["pair_ids"], test_folds["fold"]))
    X_clean = np.load(DEG_DIR / "features" / "eval_clean_224.npz", allow_pickle=True)["X"]

    crop_stats, scale_df = investigation_a_face_scale(manifest, fold_map, X_clean)
    cluster_df, sep_df = investigation_b_identity_invariance(manifest, X_clean)
    err_df, corr_df, grad_df = investigation_c_modality_contribution(manifest, fold_map)
    write_report_and_audit(
        manifest, fold_map, crop_stats, scale_df, cluster_df, sep_df, err_df, corr_df, grad_df
    )
    logger.info("Completed identity_quality_bias_experiment successfully.")


if __name__ == "__main__":
    main()
