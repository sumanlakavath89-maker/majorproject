"""
Stage 34E — Final Robustness Results Analysis & Research Artifact Preservation.

Reconstructs per-sample 27-group OOF predictions from Stage 34D checkpoints,
computes fold-wise and pooled metrics (including Brier & 10-bin ECE), and
generates publication-quality plots under robustness_v2_experiment/stage34e_analysis/.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

E_DIR = Path(__file__).resolve().parent
V2_DIR = E_DIR.parent
RES_DIR = V2_DIR / "results"
CKPT_DIR = RES_DIR / "checkpoints"
PROJECT_ROOT = V2_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from robustness_v2_experiment.run_stage34d_experiments import (
    FIXED_THRESHOLD,
    build_feature_matrix,
    eval_with_cluster_ci,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def main() -> None:
    df = pd.read_csv(V2_DIR / "features" / "clean_27group_frames.csv")
    y_all = df["label_int"].to_numpy(dtype=np.int64)
    folds_json = json.load(open(V2_DIR / "folds_27group.json", encoding="utf-8"))
    temps = json.load(open(RES_DIR / "stage34d_temperatures.json", encoding="utf-8"))

    with np.load(V2_DIR / "features" / "clean_27group_features.npz", allow_pickle=False) as d:
        X_clean = d["X"].astype(np.float32)

    oof_out = df[["dataset_source", "identity_group", "pair_id", "video_id", "frame_index", "label_int"]].copy()
    oof_out["fold"] = 0

    exps = ["E0_27grp", "E1_blur", "E2_small_scale", "E3_combined", "E4_25_75", "E4_vit_only"]
    fold_rows: List[Dict] = []
    pooled_rows: List[Dict] = []

    for exp in exps:
        z_all = np.zeros(len(df), dtype=float)
        p_all = np.zeros(len(df), dtype=float)
        p_cal_all = np.zeros(len(df), dtype=float)

        for fnum in range(1, 6):
            f_info = folds_json[str(fnum)]
            te_mask = df["identity_group"].isin(f_info["test_groups"]).to_numpy()
            oof_out.loc[te_mask, "fold"] = fnum

            with open(CKPT_DIR / exp / f"scalers_fold_{fnum}.pkl", "rb") as sf:
                sc_d = pickle.load(sf)
            ck = torch.load(CKPT_DIR / exp / f"fold_{fnum}.pt", map_location="cpu", weights_only=False)
            model = BalancedLayerNormFusionMLP(ck["in_features"], (128, 32), dropout=0.5)
            model.load_state_dict(ck["model_state_dict"])
            model.eval()

            X_te_in, _, _ = build_feature_matrix(X_clean[te_mask], sc_d["sc_fft"], sc_d["sc_vit"], mode=sc_d["mode"], fit=False)
            with torch.no_grad():
                z = model(torch.from_numpy(X_te_in)).squeeze(-1).numpy()
            t_k = temps[exp][fnum - 1]
            p_raw = 1.0 / (1.0 + np.exp(-z))
            p_cal = 1.0 / (1.0 + np.exp(-(z / t_k)))

            z_all[te_mask] = z
            p_all[te_mask] = p_raw
            p_cal_all[te_mask] = p_cal

            yt = y_all[te_mask]
            pred_raw = (p_raw >= FIXED_THRESHOLD).astype(int)
            fold_rows.append({
                "model": exp, "fold": fnum, "n_frames": int(te_mask.sum()), "temp": float(t_k),
                "accuracy": float(accuracy_score(yt, pred_raw)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, pred_raw)),
                "roc_auc": float(roc_auc_score(yt, p_raw)),
                "pr_auc": float(average_precision_score(yt, p_raw)),
                "fpr": float((pred_raw[yt == 0] == 1).mean()),
                "fnr": float((pred_raw[yt == 1] == 0).mean()),
                "brier": float(brier_score_loss(yt, p_raw)),
                "ece": compute_ece(yt, p_raw),
            })
            if exp in ("E3_combined", "E4_vit_only"):
                pred_cal = (p_cal >= FIXED_THRESHOLD).astype(int)
                fold_rows.append({
                    "model": f"E5_{exp}_temp_cal", "fold": fnum, "n_frames": int(te_mask.sum()), "temp": float(t_k),
                    "accuracy": float(accuracy_score(yt, pred_cal)),
                    "balanced_accuracy": float(balanced_accuracy_score(yt, pred_cal)),
                    "roc_auc": float(roc_auc_score(yt, p_cal)),
                    "pr_auc": float(average_precision_score(yt, p_cal)),
                    "fpr": float((pred_cal[yt == 0] == 1).mean()),
                    "fnr": float((pred_cal[yt == 1] == 0).mean()),
                    "brier": float(brier_score_loss(yt, p_cal)),
                    "ece": compute_ece(yt, p_cal),
                })

        oof_out[f"{exp}_logit"] = z_all
        oof_out[f"{exp}_prob"] = p_all
        m_pool = eval_with_cluster_ci(y_all, p_all, df["identity_group"].to_numpy())
        m_pool["ece"] = compute_ece(y_all, p_all)
        pooled_rows.append({"model": exp, **m_pool})

        if exp in ("E3_combined", "E4_vit_only"):
            cal_name = f"E5_{exp}_temp_cal"
            oof_out[f"{cal_name}_prob"] = p_cal_all
            mc_pool = eval_with_cluster_ci(y_all, p_cal_all, df["identity_group"].to_numpy())
            mc_pool["ece"] = compute_ece(y_all, p_cal_all)
            pooled_rows.append({"model": cal_name, **mc_pool})

    oof_out.to_csv(E_DIR / "stage34e_reconstructed_27group_oof_predictions.csv", index=False)
    fdf = pd.DataFrame(fold_rows)
    fdf.to_csv(E_DIR / "stage34e_foldwise_oof_metrics.csv", index=False)
    pdf = pd.DataFrame(pooled_rows)
    pdf.to_csv(E_DIR / "stage34e_pooled_oof_metrics.csv", index=False)

    # Plot 1: Pooled OOF Progression with 27-Cluster 95% CIs
    order = ["E0_27grp", "E1_blur", "E2_small_scale", "E3_combined", "E5_E3_combined_temp_cal", "E4_25_75", "E4_vit_only", "E5_E4_vit_only_temp_cal"]
    sub_p = pdf.set_index("model").loc[order]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].errorbar(
        x, sub_p["balanced_accuracy"],
        yerr=[sub_p["balanced_accuracy"] - sub_p["bal_ci95_low"], sub_p["bal_ci95_high"] - sub_p["balanced_accuracy"]],
        fmt="o-", capsize=4, color="#2b6cb0", label="Balanced Acc (0.50)"
    )
    axes[0].errorbar(
        x, sub_p["roc_auc"],
        yerr=[sub_p["roc_auc"] - sub_p["auc_ci95_low"], sub_p["auc_ci95_high"] - sub_p["roc_auc"]],
        fmt="s--", capsize=4, color="#c53030", label="ROC-AUC"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("_", "\n") for m in order], fontsize=7)
    axes[0].set_ylim(0.55, 0.85)
    axes[0].set_title("27-Group Pooled OOF (N=3,456, G=27 Cluster 95% CI)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - 0.18, sub_p["brier"], 0.36, label="Brier Score", color="#4a5568")
    axes[1].bar(x + 0.18, sub_p["ece"], 0.36, label="10-Bin ECE", color="#d69e2e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace("_", "\n") for m in order], fontsize=7)
    axes[1].set_title("27-Group Pooled OOF Calibration (Lower is Better)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Stage 34E: 27-Group 5-Fold OOF Progression & Calibration", fontweight="bold")
    fig.tight_layout()
    fig.savefig(E_DIR / "stage34e_oof_progression.png", dpi=150)
    plt.close(fig)

    print("=== POOLED OOF (N=3456, G=27) ===")
    print(sub_p[["balanced_accuracy", "bal_ci95_low", "bal_ci95_high", "roc_auc", "auc_ci95_low", "auc_ci95_high", "fpr", "fnr", "brier", "ece"]].to_string())
    print("\n=== FOLD-WISE MEAN +/- SD (5 FOLDS) ===")
    for m in order:
        sm = fdf[fdf["model"] == m]
        print(
            f"  {m:24s}: bal={sm['balanced_accuracy'].mean():.4f}±{sm['balanced_accuracy'].std(ddof=1):.4f} | "
            f"auc={sm['roc_auc'].mean():.4f}±{sm['roc_auc'].std(ddof=1):.4f} | "
            f"brier={sm['brier'].mean():.4f}±{sm['brier'].std(ddof=1):.4f} | "
            f"ece={sm['ece'].mean():.4f}±{sm['ece'].std(ddof=1):.4f}"
        )


if __name__ == "__main__":
    main()
