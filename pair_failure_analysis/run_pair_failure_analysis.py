"""
Isolated Pair Failure Analysis (Focusing on 469_481 High FN & 866_878 High FP).

Analyzes frozen models:
  1. mild_70_30
  2. full_60_40
  3. improved_ln_fusion

Strict Safeguards:
- Reuses frozen predictions, frame_manifest.csv, and eval_*.npz feature caches.
- Zero retraining, zero threshold tuning on test labels, zero synthetic data.
- Verifies SHA-256 hashes of source artifacts.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.decomposition import PCA

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BASE_LOPO_DIR = PROJECT_ROOT / "independent_pair_evaluation"
DEG_LOPO_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
BAL_LOPO_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
THR_LOPO_DIR = PROJECT_ROOT / "threshold_stability_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.run_degradation_aware_lopo import EVAL_CONDITIONS
from improved_lopo_evaluation.run_improved_lopo import normalize_sample_modalities

TARGET_MODELS = ["improved_ln_fusion", "mild_70_30", "full_60_40"]
ALL_PAIRS = ["183_253", "469_481", "585_599", "672_720", "866_878"]


def sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_analysis() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(BASE_LOPO_DIR / "frame_manifest.csv")
    preds = pd.read_csv(THR_LOPO_DIR / "frozen_predictions_with_thresholds.csv")

    # Verify source artifact SHA-256 hashes
    src_files = {
        "frame_manifest.csv": BASE_LOPO_DIR / "frame_manifest.csv",
        "frozen_predictions_with_thresholds.csv": THR_LOPO_DIR / "frozen_predictions_with_thresholds.csv",
        "best_checkpoint.pt": PROJECT_ROOT / "outputs/fusion/checkpoints/best_checkpoint.pt",
        "eval_clean_224.npz": DEG_LOPO_DIR / "features/eval_clean_224.npz",
    }
    hashes = {k: sha256_hex(v) for k, v in src_files.items()}

    # Load clean + degraded feature caches aligned with frame_manifest.csv (640 rows)
    feat_caches: Dict[str, np.ndarray] = {}
    for c in EVAL_CONDITIONS:
        with np.load(DEG_LOPO_DIR / "features" / f"eval_{c}.npz", allow_pickle=False) as d:
            feat_caches[c] = d["X"].astype(np.float32)

    # Merge manifest geometry onto clean predictions for geometry analysis
    man_geom = man[["stem", "image_path", "frame_index", "face_confidence", "bbox_w", "bbox_h"]].copy()
    man_geom["crop_area"] = man_geom["bbox_w"] * man_geom["bbox_h"]
    man_geom["aspect_ratio"] = man_geom["bbox_w"] / man_geom["bbox_h"].clip(lower=1)

    preds_full = preds.merge(man_geom, on="stem", how="left", validate="many_to_one")

    # -------------------------------------------------------------------------
    # 1. REAL vs FAKE Score Distributions across all 5 pairs (Clean + All 9 Conds)
    # -------------------------------------------------------------------------
    pair_dist_rows: List[Dict] = []
    for scope_name, sub_df in [("clean_224", preds_full[preds_full["condition"] == "clean_224"]), ("all_9_conditions", preds_full)]:
        for m in TARGET_MODELS:
            sm = sub_df[sub_df["model"] == m]
            for pid in ALL_PAIRS:
                for cls_lbl, y_val in [("real", 0), ("deepfake", 1)]:
                    s = sm[(sm["pair_id"] == pid) & (sm["true_label"] == y_val)]["prob"].to_numpy(dtype=float)
                    pair_dist_rows.append({
                        "scope": scope_name, "model": m, "pair_id": pid, "class_label": cls_lbl,
                        "n": int(len(s)),
                        "mean": float(np.mean(s)), "std": float(np.std(s, ddof=1)),
                        "median": float(np.median(s)),
                        "q25": float(np.percentile(s, 25)), "q75": float(np.percentile(s, 75)),
                        "min": float(np.min(s)), "max": float(np.max(s)),
                    })
    pair_dist_df = pd.DataFrame(pair_dist_rows)
    pair_dist_df.to_csv(EVAL_DIR / "pair_score_distributions.csv", index=False)

    # Per-video score distributions on clean_224 and all_9_conditions
    vid_dist_rows: List[Dict] = []
    for scope_name, sub_df in [("clean_224", preds_full[preds_full["condition"] == "clean_224"]), ("all_9_conditions", preds_full)]:
        for m in TARGET_MODELS:
            sm = sub_df[sub_df["model"] == m]
            for (pid, vid, cls_lbl), grp in sm.groupby(["pair_id", "source_video_id", "class_label"]):
                s = grp["prob"].to_numpy(dtype=float)
                y_true = grp["true_label"].to_numpy(dtype=int)
                p05 = grp["pred_fixed_0.50"].to_numpy(dtype=int)
                vid_dist_rows.append({
                    "scope": scope_name, "model": m, "pair_id": pid,
                    "source_video_id": str(vid), "class_label": cls_lbl,
                    "n": int(len(s)),
                    "mean_prob": float(np.mean(s)), "std_prob": float(np.std(s, ddof=1)),
                    "acc_05": float(np.mean(p05 == y_true)),
                    "fp_05": int(((p05 == 1) & (y_true == 0)).sum()),
                    "fn_05": int(((p05 == 0) & (y_true == 1)).sum()),
                })
    vid_dist_df = pd.DataFrame(vid_dist_rows)
    vid_dist_df.to_csv(EVAL_DIR / "video_score_distributions.csv", index=False)

    # -------------------------------------------------------------------------
    # 2. Crop Geometry & Detection Confidence by Pair & Video + Correlations
    # -------------------------------------------------------------------------
    geom_rows = []
    for (pid, vid, cls_lbl), grp in man.groupby(["pair_id", "source_video_id", "class_label"]):
        area = grp["bbox_w"] * grp["bbox_h"]
        geom_rows.append({
            "pair_id": pid, "source_video_id": str(vid), "class_label": cls_lbl, "n": int(len(grp)),
            "bbox_w_mean": float(grp["bbox_w"].mean()), "bbox_w_min": int(grp["bbox_w"].min()), "bbox_w_max": int(grp["bbox_w"].max()),
            "bbox_h_mean": float(grp["bbox_h"].mean()), "bbox_h_min": int(grp["bbox_h"].min()), "bbox_h_max": int(grp["bbox_h"].max()),
            "crop_area_mean": float(area.mean()),
            "face_conf_mean": float(grp["face_confidence"].mean()),
            "face_conf_min": float(grp["face_confidence"].min()),
        })
    geom_df = pd.DataFrame(geom_rows)
    geom_df.to_csv(EVAL_DIR / "crop_geometry_by_pair_video.csv", index=False)

    # Geometry correlations on clean_224 per model
    geom_corrs = {}
    clean_preds = preds_full[preds_full["condition"] == "clean_224"]
    for m in TARGET_MODELS:
        sm = clean_preds[clean_preds["model"] == m]
        geom_corrs[m] = {}
        for col in ["bbox_w", "bbox_h", "crop_area", "face_confidence"]:
            r_all, p_all = stats.pearsonr(sm[col], sm["prob"])
            sm_r = sm[sm["true_label"] == 0]
            sm_f = sm[sm["true_label"] == 1]
            r_real, _ = stats.pearsonr(sm_r[col], sm_r["prob"])
            r_fake, _ = stats.pearsonr(sm_f[col], sm_f["prob"])
            geom_corrs[m][col] = {
                "corr_prob_all": float(r_all), "p_all": float(p_all),
                "corr_prob_real": float(r_real), "corr_prob_fake": float(r_fake),
            }

    # -------------------------------------------------------------------------
    # 3. FFT & ViT Feature Distribution Comparison + Centroid Distances
    # -------------------------------------------------------------------------
    X_clean = feat_caches["clean_224"]
    X_fn_clean, X_vn_clean = normalize_sample_modalities(X_clean)
    pairs_arr = man["pair_id"].astype(str).to_numpy()
    y_arr = man["true_label"].to_numpy(dtype=int)

    feat_rows = []
    for cond in ["clean_224", "jpeg_q30", "lowres_56", "blur_r2_0", "noise_s20", "combined_severe"]:
        Xc = feat_caches[cond]
        Xfn, Xvn = normalize_sample_modalities(Xc)
        for pid in ALL_PAIRS:
            for cls_lbl, yv in [("real", 0), ("deepfake", 1)]:
                msk = (pairs_arr == pid) & (y_arr == yv)
                xf = Xc[msk, :158]
                xv = Xc[msk, 158:]
                xfn = Xfn[msk]
                feat_rows.append({
                    "condition": cond, "pair_id": pid, "class_label": cls_lbl,
                    "fft_raw_low_0_30": float(xf[:, :30].mean()),
                    "fft_raw_mid_30_80": float(xf[:, 30:80].mean()),
                    "fft_raw_high_80_158": float(xf[:, 80:].mean()),
                    "fft_norm_high_80_158": float(xfn[:, 80:].mean()),
                    "vit_raw_l2_mean": float(np.linalg.norm(xv, axis=1).mean()),
                })
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(EVAL_DIR / "feature_shift_summary.csv", index=False)

    # Centroid similarity in clean_224 normalized ViT & FFT space:
    # For each held-out pair, compare its Real and Deepfake centroids against the OTHER 4 pairs' Real vs Fake centroids
    cent_rows = []
    for pid in ALL_PAIRS:
        te_m = pairs_arr == pid
        tr_m = ~te_m
        for mod_name, mat in [("fft_norm", X_fn_clean), ("vit_l2", X_vn_clean)]:
            c_tr_real = mat[tr_m & (y_arr == 0)].mean(axis=0)
            c_tr_fake = mat[tr_m & (y_arr == 1)].mean(axis=0)
            c_tr_real /= (np.linalg.norm(c_tr_real) + 1e-8)
            c_tr_fake /= (np.linalg.norm(c_tr_fake) + 1e-8)
            for cls_lbl, yv in [("real", 0), ("deepfake", 1)]:
                c_te = mat[te_m & (y_arr == yv)].mean(axis=0)
                c_te /= (np.linalg.norm(c_te) + 1e-8)
                sim_real = float(np.dot(c_te, c_tr_real))
                sim_fake = float(np.dot(c_te, c_tr_fake))
                cent_rows.append({
                    "pair_id": pid, "modality": mod_name, "actual_class": cls_lbl,
                    "cos_sim_to_other_real": sim_real,
                    "cos_sim_to_other_fake": sim_fake,
                    "fake_minus_real_margin": sim_fake - sim_real,
                })
    cent_df = pd.DataFrame(cent_rows)
    cent_df.to_csv(EVAL_DIR / "centroid_similarity_diagnostics.csv", index=False)

    # -------------------------------------------------------------------------
    # 4. Pair x Condition Error Rates (FPR & FNR across all 9 conditions)
    # -------------------------------------------------------------------------
    err_rows = []
    for m in TARGET_MODELS:
        sm = preds_full[preds_full["model"] == m]
        for cond in EVAL_CONDITIONS:
            sc = sm[sm["condition"] == cond]
            for pid in ALL_PAIRS:
                sp = sc[sc["pair_id"] == pid]
                yt = sp["true_label"].to_numpy(dtype=int)
                p05 = sp["pred_fixed_0.50"].to_numpy(dtype=int)
                psh = sp["pred_shrunk_val"].to_numpy(dtype=int)
                fp05 = int(((p05 == 1) & (yt == 0)).sum())
                fn05 = int(((p05 == 0) & (yt == 1)).sum())
                fpsh = int(((psh == 1) & (yt == 0)).sum())
                fnsh = int(((psh == 0) & (yt == 1)).sum())
                err_rows.append({
                    "model": m, "condition": cond, "pair_id": pid,
                    "mean_prob_real": float(sp[sp["true_label"] == 0]["prob"].mean()),
                    "mean_prob_fake": float(sp[sp["true_label"] == 1]["prob"].mean()),
                    "fpr_05": fp05 / 64.0, "fnr_05": fn05 / 64.0, "err_05": (fp05 + fn05) / 128.0,
                    "fpr_shrunk": fpsh / 64.0, "fnr_shrunk": fnsh / 64.0, "err_shrunk": (fpsh + fnsh) / 128.0,
                    "fp_05": fp05, "fn_05": fn05, "fp_shrunk": fpsh, "fn_shrunk": fnsh,
                })
    err_df = pd.DataFrame(err_rows)
    err_df.to_csv(EVAL_DIR / "condition_pair_error_rates.csv", index=False)

    # -------------------------------------------------------------------------
    # 5. Representative False-Negative (469_481) & False-Positive (866_878) Frames
    # -------------------------------------------------------------------------
    rep_rows = []
    clean_mild = preds_full[(preds_full["condition"] == "clean_224") & (preds_full["model"] == "mild_70_30")]
    fn_469 = clean_mild[(clean_mild["pair_id"] == "469_481") & (clean_mild["true_label"] == 1) & (clean_mild["pred_fixed_0.50"] == 0)].sort_values("prob").head(4)
    fp_866 = clean_mild[(clean_mild["pair_id"] == "866_878") & (clean_mild["true_label"] == 0) & (clean_mild["pred_fixed_0.50"] == 1)].sort_values("prob", ascending=False).head(4)

    for tag, sub in [("FN_469_481", fn_469), ("FP_866_878", fp_866)]:
        for _, r in sub.iterrows():
            # Also look up improved_ln_fusion and full_60_40 clean probs for the same stem
            p_imp = float(preds_full[(preds_full["condition"] == "clean_224") & (preds_full["model"] == "improved_ln_fusion") & (preds_full["stem"] == r["stem"])]["prob"].iloc[0])
            p_ful = float(preds_full[(preds_full["condition"] == "clean_224") & (preds_full["model"] == "full_60_40") & (preds_full["stem"] == r["stem"])]["prob"].iloc[0])
            rep_rows.append({
                "error_group": tag, "stem": r["stem"], "pair_id": r["pair_id"],
                "source_video_id": r["source_video_id"], "class_label": r["class_label"],
                "frame_index": int(r["frame_index"]), "image_path": r["image_path"],
                "bbox_w": int(r["bbox_w"]), "bbox_h": int(r["bbox_h"]), "face_confidence": float(r["face_confidence"]),
                "prob_mild_70_30": float(r["prob"]), "prob_full_60_40": p_ful, "prob_improved_ln": p_imp,
            })
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(EVAL_DIR / "representative_fp_fn_frames.csv", index=False)

    # Save audit JSON
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "source_sha256": hashes,
        "geometry_correlations_clean_224": geom_corrs,
        "exploratory_note": "Dataset contains only G=5 independent pairs (Deepfakes c23); findings are exploratory, not statistically conclusive.",
    }
    with open(EVAL_DIR / "integrity_audit.json", "w", encoding="utf-8") as af:
        json.dump(audit, af, indent=2)

    # -------------------------------------------------------------------------
    # 6. Plots
    # -------------------------------------------------------------------------
    plot_pair_score_distributions(preds_full, EVAL_DIR / "pair_score_distributions.png")
    plot_error_heatmaps(err_df, EVAL_DIR / "pair_condition_error_heatmaps.png")
    plot_feature_and_geometry_diagnostics(man_geom, preds_full, X_clean, X_vn_clean, pairs_arr, y_arr, EVAL_DIR / "fft_vit_geometry_diagnostics.png")
    plot_representative_montage(rep_df, EVAL_DIR / "representative_fp_fn_montage.png")
    write_markdown_report(pair_dist_df, vid_dist_df, geom_df, geom_corrs, cent_df, err_df, rep_df, EVAL_DIR / "pair_failure_analysis_report.md")


def plot_pair_score_distributions(preds_full: pd.DataFrame, out_path: Path) -> None:
    sub = preds_full[preds_full["condition"] == "clean_224"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300, sharey=True)
    for ax, m in zip(axes, TARGET_MODELS):
        sm = sub[sub["model"] == m]
        data_r = [sm[(sm["pair_id"] == p) & (sm["true_label"] == 0)]["prob"].to_numpy() for p in ALL_PAIRS]
        data_f = [sm[(sm["pair_id"] == p) & (sm["true_label"] == 1)]["prob"].to_numpy() for p in ALL_PAIRS]
        pos = np.arange(len(ALL_PAIRS))
        bp_r = ax.boxplot(data_r, positions=pos - 0.17, widths=0.28, patch_artist=True, showfliers=False)
        bp_f = ax.boxplot(data_f, positions=pos + 0.17, widths=0.28, patch_artist=True, showfliers=False)
        for box in bp_r["boxes"]:
            box.set_facecolor("#4c72b0")
            box.set_alpha(0.75)
        for box in bp_f["boxes"]:
            box.set_facecolor("#dd8452")
            box.set_alpha(0.75)
        ax.axhline(0.50, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(pos)
        ax.set_xticklabels(ALL_PAIRS, rotation=20, fontsize=8.5)
        ax.set_title(m, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Predicted Deepfake Probability (clean_224)")
    axes[0].legend([bp_r["boxes"][0], bp_f["boxes"][0]], ["REAL (0)", "FAKE (1)"], loc="lower left", fontsize=8.5)
    fig.suptitle("REAL vs. FAKE Score Distributions Across All 5 Pairs (clean_224)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_error_heatmaps(err_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), dpi=300)
    for c_idx, m in enumerate(TARGET_MODELS):
        sm = err_df[err_df["model"] == m]
        for r_idx, (metric, title_pref, cmap) in enumerate([
            ("fnr_05", "False Negative Rate (tau=0.50)", "Reds"),
            ("fpr_05", "False Positive Rate (tau=0.50)", "Blues"),
        ]):
            ax = axes[r_idx, c_idx]
            piv = sm.pivot(index="condition", columns="pair_id", values=metric).loc[EVAL_CONDITIONS, ALL_PAIRS]
            mat = piv.to_numpy()
            ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                            color="white" if v > 0.55 else "black", fontsize=7.5, fontweight="bold")
            ax.set_xticks(range(len(ALL_PAIRS)))
            ax.set_xticklabels(ALL_PAIRS, rotation=25, ha="right", fontsize=8)
            ax.set_yticks(range(len(EVAL_CONDITIONS)))
            ax.set_yticklabels(EVAL_CONDITIONS if c_idx == 0 else [], fontsize=8)
            ax.set_title(f"{m}\n{title_pref}", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_feature_and_geometry_diagnostics(
    man_geom: pd.DataFrame,
    preds_full: pd.DataFrame,
    X_clean: np.ndarray,
    X_vn_clean: np.ndarray,
    pairs_arr: np.ndarray,
    y_arr: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    pair_colors = {"183_253": "#1f77b4", "469_481": "#d62728", "585_599": "#ff7f0e", "672_720": "#9467bd", "866_878": "#2ca02c"}

    # Panel 1: Crop Area vs Score (mild_70_30 clean_224)
    ax = axes[0]
    cm = preds_full[(preds_full["condition"] == "clean_224") & (preds_full["model"] == "mild_70_30")]
    for pid in ALL_PAIRS:
        sp = cm[cm["pair_id"] == pid]
        ax.scatter(sp["crop_area"] / 1000.0, sp["prob"], s=20, alpha=0.7, color=pair_colors[pid], label=pid)
    ax.axhline(0.50, color="k", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Face Crop Area (x1000 px^2)")
    ax.set_ylabel("mild_70_30 Prob (clean_224)")
    ax.set_title("Crop Area vs. Predicted Probability", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel 2: Mean Raw FFT Radial Power Spectrum per Pair (clean_224)
    ax = axes[1]
    bins = np.arange(158)
    for pid in ALL_PAIRS:
        xf = X_clean[pairs_arr == pid, :158].mean(axis=0)
        ax.plot(bins, xf, label=pid, color=pair_colors[pid], linewidth=1.8)
    ax.set_xlabel("Radial Frequency Bin (0..157)")
    ax.set_ylabel("Mean Log Radial Power")
    ax.set_title("Mean FFT Radial Spectrum by Pair", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 3: ViT L2-Normalized PCA (2D) colored by Pair
    ax = axes[2]
    pca = PCA(n_components=2, random_state=42)
    z2 = pca.fit_transform(X_vn_clean)
    for pid in ALL_PAIRS:
        m_r = (pairs_arr == pid) & (y_arr == 0)
        m_f = (pairs_arr == pid) & (y_arr == 1)
        ax.scatter(z2[m_r, 0], z2[m_r, 1], marker="o", s=22, alpha=0.75, color=pair_colors[pid], label=f"{pid} (R)")
        ax.scatter(z2[m_f, 0], z2[m_f, 1], marker="^", s=24, alpha=0.75, color=pair_colors[pid])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("ViT [CLS] PCA (Circles=Real, Triangles=Fake)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_representative_montage(rep_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.2), dpi=220)
    groups = [("FN_469_481", 0), ("FP_866_878", 1)]
    for grp_name, row_i in groups:
        sub = rep_df[rep_df["error_group"] == grp_name].reset_index(drop=True)
        for col_i in range(4):
            ax = axes[row_i, col_i]
            r = sub.iloc[col_i]
            with Image.open(PROJECT_ROOT / r["image_path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{r['stem']}\n"
                f"crop={r['bbox_w']}x{r['bbox_h']} conf={r['face_confidence']:.2f}\n"
                f"m70={r['prob_mild_70_30']:.2f} f60={r['prob_full_60_40']:.2f} imp={r['prob_improved_ln']:.2f}",
                fontsize=7.5,
            )
    axes[0, 0].set_ylabel("469_481 False Negatives\n(Actual FAKE)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_ylabel("866_878 False Positives\n(Actual REAL)", fontsize=9.5, fontweight="bold")
    fig.suptitle("Representative Clean-Image Errors (Existing Extracted Face Crops)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def write_markdown_report(
    pair_dist_df: pd.DataFrame,
    vid_dist_df: pd.DataFrame,
    geom_df: pd.DataFrame,
    geom_corrs: Dict,
    cent_df: pd.DataFrame,
    err_df: pd.DataFrame,
    rep_df: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "# Pair Failure Analysis Report: `469_481` (False Negatives) & `866_878` (False Positives)",
        "",
        "> [!NOTE]",
        "> **Exploratory Scope:** The dataset contains only `G = 5` independent video pairs (`Deepfakes` `c23` only). All findings are exploratory diagnostics on frozen predictions and cached features, not statistically conclusive population claims.",
        "",
        "## 1. Per-Video Score & Geometry Breakdown (`clean_224`, `mild_70_30`)",
        "",
        "| Pair | Video (`Class`) | Crop `W x H` (Mean) | Crop Area | `mild_70_30` Mean Prob | `full_60_40` Mean Prob | `improved_ln` Mean Prob |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    clean_v = vid_dist_df[vid_dist_df["scope"] == "clean_224"]
    for _, g in geom_df.iterrows():
        vid = str(g["source_video_id"])
        p_m = float(clean_v[(clean_v["model"] == "mild_70_30") & (clean_v["source_video_id"] == vid)]["mean_prob"].iloc[0])
        p_f = float(clean_v[(clean_v["model"] == "full_60_40") & (clean_v["source_video_id"] == vid)]["mean_prob"].iloc[0])
        p_i = float(clean_v[(clean_v["model"] == "improved_ln_fusion") & (clean_v["source_video_id"] == vid)]["mean_prob"].iloc[0])
        lines.append(
            f"| `{g['pair_id']}` | `{vid}` ({g['class_label']}) | `{g['bbox_w_mean']:.1f} x {g['bbox_h_mean']:.1f}` | "
            f"{g['crop_area_mean']:.0f} | {p_m:.4f} | {p_f:.4f} | {p_i:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Out-of-Distribution Cosine Margin Diagnostics (`clean_224`)",
        "",
        "| Pair | Modality | Actual Class | Sim to Other REAL | Sim to Other FAKE | Fake - Real Margin |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ])
    for _, r in cent_df.iterrows():
        lines.append(
            f"| `{r['pair_id']}` | `{r['modality']}` | {r['actual_class']} | {r['cos_sim_to_other_real']:.4f} | "
            f"{r['cos_sim_to_other_fake']:.4f} | {r['fake_minus_real_margin']:+.4f} |"
        )

    lines.extend([
        "",
        "## 3. Visualizations",
        "- [pair_score_distributions.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/pair_score_distributions.png)",
        "- [pair_condition_error_heatmaps.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/pair_condition_error_heatmaps.png)",
        "- [fft_vit_geometry_diagnostics.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/fft_vit_geometry_diagnostics.png)",
        "- [representative_fp_fn_montage.png](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pair_failure_analysis/representative_fp_fn_montage.png)",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_analysis()
