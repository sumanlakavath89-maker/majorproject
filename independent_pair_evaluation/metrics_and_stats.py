"""
Metrics, Threshold Calibration, Confusion Matrices, and Statistical Uncertainty Utilities
for the 5-Fold Leave-One-Pair-Out (LOPO) Independent Evaluation.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """
    Compute full binary classification metrics at a given probability threshold.
    Includes accuracy, precision, recall, specificity, F1, balanced accuracy,
    ROC-AUC, PR-AUC (average precision), FPR, FNR, and confusion matrix counts.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1_score": f1,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "fnr": fnr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def select_youden_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Maximize Youden's J = TPR - FPR strictly on validation predictions.
    Ties are broken closest to 0.50; threshold is clipped to [0.01, 0.99].
    Returns (threshold, best_j, val_sensitivity, val_specificity).
    """
    fpr, tpr, thresholds = roc_curve(y_val, y_val_prob)
    j_scores = tpr - fpr
    valid_mask = np.isfinite(thresholds)
    if not np.any(valid_mask):
        return 0.50, 0.0, 0.50, 0.50

    fpr_v = fpr[valid_mask]
    tpr_v = tpr[valid_mask]
    thresh_v = thresholds[valid_mask]
    j_v = j_scores[valid_mask]

    max_j = np.max(j_v)
    cand = np.where(np.isclose(j_v, max_j, atol=1e-6))[0]
    best_idx = cand[np.argmin(np.abs(thresh_v[cand] - 0.50))]

    best_tau = float(np.clip(thresh_v[best_idx], 0.01, 0.99))
    return best_tau, float(j_v[best_idx]), float(tpr_v[best_idx]), float(1.0 - fpr_v[best_idx])


def delong_placement_values(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute structural placement components for DeLong's correlated ROC test."""
    preds_0 = y_prob[y_true == 0]
    preds_1 = y_prob[y_true == 1]
    v01 = np.array([np.mean(preds_1 > p0) + 0.5 * np.mean(preds_1 == p0) for p0 in preds_0], dtype=float)
    v10 = np.array([np.mean(preds_0 < p1) + 0.5 * np.mean(preds_0 == p1) for p1 in preds_1], dtype=float)
    return v01, v10


def delong_paired_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> Dict[str, float]:
    """Two-sided & one-sided asymptotic DeLong test for AUC(a) - AUC(b)."""
    v01_a, v10_a = delong_placement_values(y_true, prob_a)
    v01_b, v10_b = delong_placement_values(y_true, prob_b)
    m = len(v01_a)
    n = len(v10_a)
    s01 = np.cov(v01_a, v01_b)
    s10 = np.cov(v10_a, v10_b)

    var_a = s01[0, 0] / m + s10[0, 0] / n
    var_b = s01[1, 1] / m + s10[1, 1] / n
    cov_ab = s01[0, 1] / m + s10[0, 1] / n
    var_diff = max(float(var_a + var_b - 2.0 * cov_ab), 1e-12)
    se_diff = float(np.sqrt(var_diff))

    auc_a = float(roc_auc_score(y_true, prob_a))
    auc_b = float(roc_auc_score(y_true, prob_b))
    diff = auc_a - auc_b
    z = float(diff / se_diff)
    p_two = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    p_one = float(1.0 - stats.norm.cdf(z))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": float(diff),
        "se_diff": se_diff,
        "z_stat": z,
        "p_two_sided": p_two,
        "p_one_sided": p_one,
    }


def compute_statistical_analysis(
    oof_df: pd.DataFrame,
    per_pair_df: pd.DataFrame,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> Dict:
    """
    Compute pooled frame-level (with explicit cluster autocorrelation caveats) and
    pair-level (G=5 exploratory) uncertainty and hypothesis tests.
    """
    rng = np.random.default_rng(seed)

    y = oof_df["true_label"].to_numpy(dtype=int)
    p_fft = oof_df["fft_prob"].to_numpy(dtype=float)
    p_vit = oof_df["vit_prob"].to_numpy(dtype=float)
    p_fus = oof_df["fusion_prob"].to_numpy(dtype=float)
    pairs = oof_df["pair_id"].astype(str).to_numpy()

    real_idx = np.where(y == 0)[0]
    fake_idx = np.where(y == 1)[0]
    n_real, n_fake = len(real_idx), len(fake_idx)

    # 1. Pooled Class-Stratified Bootstrap (frame-level, B=10,000)
    boot_auc = {"fft_only": [], "vit_only": [], "fusion": []}
    boot_pr = {"fft_only": [], "vit_only": [], "fusion": []}
    diff_fft = []
    diff_vit = []

    for _ in range(n_bootstraps):
        b_real = rng.choice(real_idx, size=n_real, replace=True)
        b_fake = rng.choice(fake_idx, size=n_fake, replace=True)
        b_idx = np.concatenate([b_real, b_fake])
        yb = y[b_idx]

        auc_f = roc_auc_score(yb, p_fft[b_idx])
        auc_v = roc_auc_score(yb, p_vit[b_idx])
        auc_m = roc_auc_score(yb, p_fus[b_idx])

        boot_auc["fft_only"].append(auc_f)
        boot_auc["vit_only"].append(auc_v)
        boot_auc["fusion"].append(auc_m)

        boot_pr["fft_only"].append(average_precision_score(yb, p_fft[b_idx]))
        boot_pr["vit_only"].append(average_precision_score(yb, p_vit[b_idx]))
        boot_pr["fusion"].append(average_precision_score(yb, p_fus[b_idx]))

        diff_fft.append(auc_m - auc_f)
        diff_vit.append(auc_m - auc_v)

    def summarize_boot(arr: List[float], obs: float) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {
            "observed": float(obs),
            "bootstrap_mean": float(np.mean(a)),
            "bootstrap_se": float(np.std(a, ddof=1)),
            "ci_95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
        }

    obs_auc = {
        "fft_only": float(roc_auc_score(y, p_fft)),
        "vit_only": float(roc_auc_score(y, p_vit)),
        "fusion": float(roc_auc_score(y, p_fus)),
    }
    obs_pr = {
        "fft_only": float(average_precision_score(y, p_fft)),
        "vit_only": float(average_precision_score(y, p_vit)),
        "fusion": float(average_precision_score(y, p_fus)),
    }

    diff_fft_arr = np.asarray(diff_fft, dtype=float)
    diff_vit_arr = np.asarray(diff_vit, dtype=float)
    obs_diff_fft = obs_auc["fusion"] - obs_auc["fft_only"]
    obs_diff_vit = obs_auc["fusion"] - obs_auc["vit_only"]

    # 2. Pair-Cluster Bootstrap (Monte Carlo B=10,000 + Exact 5^5=3,125 enumeration)
    unique_pairs = sorted(np.unique(pairs).tolist())
    g_clusters = len(unique_pairs)
    pair_indices = [np.where(pairs == pid)[0] for pid in unique_pairs]

    # Exact discrete cluster-bootstrap distribution over all G^G combinations (5^5 = 3125)
    exact_cluster_auc = {"fft_only": [], "vit_only": [], "fusion": []}
    exact_cluster_acc_cal = {"fft_only": [], "vit_only": [], "fusion": []}
    for combo in product(range(g_clusters), repeat=g_clusters):
        c_idx = np.concatenate([pair_indices[c] for c in combo])
        yc = y[c_idx]
        exact_cluster_auc["fft_only"].append(roc_auc_score(yc, p_fft[c_idx]))
        exact_cluster_auc["vit_only"].append(roc_auc_score(yc, p_vit[c_idx]))
        exact_cluster_auc["fusion"].append(roc_auc_score(yc, p_fus[c_idx]))
        exact_cluster_acc_cal["fft_only"].append(
            float(np.mean(oof_df["fft_pred_val"].to_numpy()[c_idx] == yc))
        )
        exact_cluster_acc_cal["vit_only"].append(
            float(np.mean(oof_df["vit_pred_val"].to_numpy()[c_idx] == yc))
        )
        exact_cluster_acc_cal["fusion"].append(
            float(np.mean(oof_df["fusion_pred_val"].to_numpy()[c_idx] == yc))
        )

    cluster_auc_summary = {}
    for m_key in ("fft_only", "vit_only", "fusion"):
        vals = np.asarray(exact_cluster_auc[m_key], dtype=float)
        cluster_auc_summary[m_key] = {
            "exact_5pow5_mean": float(np.mean(vals)),
            "exact_5pow5_se": float(np.std(vals, ddof=1)),
            "exact_5pow5_ci_95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "exact_5pow5_range": [float(np.min(vals)), float(np.max(vals))],
        }

    exact_cdiff_fft = np.asarray(exact_cluster_auc["fusion"]) - np.asarray(exact_cluster_auc["fft_only"])
    exact_cdiff_vit = np.asarray(exact_cluster_auc["fusion"]) - np.asarray(exact_cluster_auc["vit_only"])

    # 3. Pair-Level Summary & Parametric Paired t-Tests (df = G - 1 = 4)
    def pair_level_stats(model_name: str, threshold_type: str = "calibrated_val") -> Dict:
        sub = per_pair_df[(per_pair_df["model"] == model_name) & (per_pair_df["threshold_type"] == threshold_type)]
        aucs = sub["roc_auc"].to_numpy(dtype=float)
        accs = sub["accuracy"].to_numpy(dtype=float)
        f1s = sub["f1_score"].to_numpy(dtype=float)
        recs = sub["recall"].to_numpy(dtype=float)
        specs = sub["specificity"].to_numpy(dtype=float)
        pr_aucs = sub["pr_auc"].to_numpy(dtype=float)

        def mean_sd_tci(arr: np.ndarray) -> Dict[str, float]:
            n = len(arr)
            mean_v = float(np.mean(arr))
            sd_v = float(np.std(arr, ddof=1))
            se_v = sd_v / np.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            return {
                "mean": mean_v,
                "std": sd_v,
                "se": float(se_v),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "t_ci_95": [float(mean_v - t_crit * se_v), float(mean_v + t_crit * se_v)],
            }

        return {
            "roc_auc": mean_sd_tci(aucs),
            "pr_auc": mean_sd_tci(pr_aucs),
            "accuracy": mean_sd_tci(accs),
            "f1_score": mean_sd_tci(f1s),
            "recall": mean_sd_tci(recs),
            "specificity": mean_sd_tci(specs),
        }

    # Paired t-tests across G=5 independent test pairs (ROC-AUC and Calibrated Accuracy)
    def pair_t_diff(metric_col: str, thr_type: str, m_a: str, m_b: str) -> Dict[str, float]:
        a_df = per_pair_df[(per_pair_df["model"] == m_a) & (per_pair_df["threshold_type"] == thr_type)].sort_values("pair_id")
        b_df = per_pair_df[(per_pair_df["model"] == m_b) & (per_pair_df["threshold_type"] == thr_type)].sort_values("pair_id")
        d = a_df[metric_col].to_numpy(dtype=float) - b_df[metric_col].to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_rel(a_df[metric_col].to_numpy(dtype=float), b_df[metric_col].to_numpy(dtype=float))
        se_d = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        t_crit = float(stats.t.ppf(0.975, df=len(d) - 1))
        return {
            "per_pair_diffs": [float(x) for x in d],
            "mean_diff": float(np.mean(d)),
            "std_diff": float(np.std(d, ddof=1)),
            "se_diff": se_d,
            "t_stat_df4": float(t_stat),
            "p_two_sided": float(p_val),
            "t_ci_95": [float(np.mean(d) - t_crit * se_d), float(np.mean(d) + t_crit * se_d)],
        }

    return {
        "cohort_summary": {
            "total_out_of_fold_frames": int(len(y)),
            "real_frames": int(n_real),
            "deepfake_frames": int(n_fake),
            "independent_video_pairs_G": int(g_clusters),
            "pair_ids": unique_pairs,
            "frames_per_pair": 128,
        },
        "pooled_frame_level_bootstrap": {
            "n_bootstraps": n_bootstraps,
            "seed": seed,
            "roc_auc": {k: summarize_boot(boot_auc[k], obs_auc[k]) for k in ("fft_only", "vit_only", "fusion")},
            "pr_auc": {k: summarize_boot(boot_pr[k], obs_pr[k]) for k in ("fft_only", "vit_only", "fusion")},
            "paired_delta_roc_auc": {
                "fusion_minus_fft": {
                    **summarize_boot(diff_fft, obs_diff_fft),
                    "empirical_p_direct": float((np.sum(diff_fft_arr <= 0) + 1) / (n_bootstraps + 1)),
                    "empirical_p_shifted": float((np.sum((diff_fft_arr - np.mean(diff_fft_arr)) >= obs_diff_fft) + 1) / (n_bootstraps + 1)),
                },
                "fusion_minus_vit": {
                    **summarize_boot(diff_vit, obs_diff_vit),
                    "empirical_p_direct": float((np.sum(diff_vit_arr <= 0) + 1) / (n_bootstraps + 1)),
                    "empirical_p_shifted": float((np.sum((diff_vit_arr - np.mean(diff_vit_arr)) >= obs_diff_vit) + 1) / (n_bootstraps + 1)),
                },
            },
            "delong_paired_test": {
                "fusion_vs_fft": delong_paired_test(y, p_fus, p_fft),
                "fusion_vs_vit": delong_paired_test(y, p_fus, p_vit),
            },
            "methodological_warning": (
                "Frame-level stratified bootstrap and DeLong tests assume independent observations. "
                "Because the 640 OOF frames come from 5 correlated video pairs (128 frames/pair), "
                "effective sample size is bounded by temporal frame correlation; frame-level p-values "
                "anti-conservatively overstate population significance."
            ),
        },
        "pair_cluster_level_analysis": {
            "exact_pair_cluster_bootstrap_5pow5": {
                "num_combinations": 5 ** g_clusters,
                "roc_auc": cluster_auc_summary,
                "delta_roc_auc_fusion_minus_fft": {
                    "mean": float(np.mean(exact_cdiff_fft)),
                    "se": float(np.std(exact_cdiff_fft, ddof=1)),
                    "ci_95": [float(np.percentile(exact_cdiff_fft, 2.5)), float(np.percentile(exact_cdiff_fft, 97.5))],
                    "prop_le_zero": float(np.mean(exact_cdiff_fft <= 0)),
                },
                "delta_roc_auc_fusion_minus_vit": {
                    "mean": float(np.mean(exact_cdiff_vit)),
                    "se": float(np.std(exact_cdiff_vit, ddof=1)),
                    "ci_95": [float(np.percentile(exact_cdiff_vit, 2.5)), float(np.percentile(exact_cdiff_vit, 97.5))],
                    "prop_le_zero": float(np.mean(exact_cdiff_vit <= 0)),
                },
            },
            "per_pair_parametric_summary": {
                "default_0.5": {m: pair_level_stats(m, "default_0.5") for m in ("fft_only", "vit_only", "fusion")},
                "calibrated_val": {m: pair_level_stats(m, "calibrated_val") for m in ("fft_only", "vit_only", "fusion")},
            },
            "paired_t_tests_across_5_pairs": {
                "roc_auc_fusion_vs_fft": pair_t_diff("roc_auc", "default_0.5", "fusion", "fft_only"),
                "roc_auc_fusion_vs_vit": pair_t_diff("roc_auc", "default_0.5", "fusion", "vit_only"),
                "acc_default_fusion_vs_fft": pair_t_diff("accuracy", "default_0.5", "fusion", "fft_only"),
                "acc_default_fusion_vs_vit": pair_t_diff("accuracy", "default_0.5", "fusion", "vit_only"),
                "acc_cal_fusion_vs_fft": pair_t_diff("accuracy", "calibrated_val", "fusion", "fft_only"),
                "acc_cal_fusion_vs_vit": pair_t_diff("accuracy", "calibrated_val", "fusion", "vit_only"),
            },
            "exploratory_limitation_statement": (
                "CRITICAL LIMITATION: Although all 5 video pairs are independent out-of-fold clusters "
                "(solving the G=1 degeneracy of the prior single-pair test set), G=5 clusters yields only "
                "df=4 degrees of freedom and 126 unique cluster bootstrap multisets (far below the G>=30-50 "
                "clusters required for asymptotic cluster-bootstrap validity). All pair-level CIs and tests "
                "must be treated strictly as exploratory, not definitive."
            ),
        },
    }


def save_confusion_matrix_artifacts(
    oof_df: pd.DataFrame,
    cm_dir: Path,
) -> None:
    """Save CSV/JSON confusion matrices and pooled OOF 2x3 + per-pair heatmaps."""
    cm_dir.mkdir(parents=True, exist_ok=True)
    y = oof_df["true_label"].to_numpy(dtype=int)

    configs = [
        ("fft_only", "FFT-only (158-d)", "fft_pred_05", "fft_pred_val"),
        ("vit_only", "ViT-only (768-d)", "vit_pred_05", "vit_pred_val"),
        ("fusion", "Fusion (926-d)", "fusion_pred_05", "fusion_pred_val"),
    ]

    summary_cms = {"pooled_oof": {}, "per_pair": {}}
    for m_key, m_label, col_05, col_val in configs:
        for t_key, col in [("default_0.5", col_05), ("calibrated_val", col_val)]:
            cm = confusion_matrix(y, oof_df[col].to_numpy(dtype=int), labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]
            summary_cms["pooled_oof"].setdefault(m_key, {})[t_key] = {
                "tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()
            }
            pd.DataFrame(
                cm,
                index=["Actual Real (0)", "Actual Deepfake (1)"],
                columns=["Pred Real (0)", "Pred Deepfake (1)"],
            ).to_csv(cm_dir / f"pooled_{m_key}_{t_key}.csv")

    for pid in sorted(oof_df["pair_id"].unique()):
        sub = oof_df[oof_df["pair_id"] == pid]
        ys = sub["true_label"].to_numpy(dtype=int)
        summary_cms["per_pair"][pid] = {}
        for m_key, _, col_05, col_val in configs:
            summary_cms["per_pair"][pid][m_key] = {}
            for t_key, col in [("default_0.5", col_05), ("calibrated_val", col_val)]:
                cm = confusion_matrix(ys, sub[col].to_numpy(dtype=int), labels=[0, 1])
                tn, fp, fn, tp = [int(v) for v in cm.ravel()]
                summary_cms["per_pair"][pid][m_key][t_key] = {
                    "tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()
                }

    with open(cm_dir / "confusion_matrices_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_cms, f, indent=2)

    # Plot 2x3 pooled OOF confusion matrix grid
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=300)
    for row_idx, (t_key, t_title) in enumerate([("default_0.5", "Default tau = 0.50"), ("calibrated_val", "Validation Calibrated tau*_val")]):
        for col_idx, (m_key, m_label, _, _) in enumerate(configs):
            ax = axes[row_idx, col_idx]
            mat = np.array(summary_cms["pooled_oof"][m_key][t_key]["matrix"])
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=320)
            for i in range(2):
                for j in range(2):
                    val = mat[i, j]
                    txt_color = "white" if val > 160 else "black"
                    ax.text(j, i, f"{val}\n({val/640*100:.1f}%)", ha="center", va="center",
                            color=txt_color, fontsize=10, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Real (0)", "Deepfake (1)"], fontsize=9)
            ax.set_yticklabels(["Real (0)", "Deepfake (1)"], fontsize=9)
            if row_idx == 0:
                ax.set_title(m_label, fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"{t_title}\nActual Label", fontsize=9.5, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Predicted Label", fontsize=9.5)

    fig.suptitle("5-Fold LOPO Pooled Out-of-Fold Confusion Matrices (N = 640 Frames, 5 Pairs)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(cm_dir / "pooled_confusion_matrices.png", dpi=300)
    plt.close(fig)
