"""
Stage 33D.1 — Strictly Read-Only Group Classification & False-Positive Forensic Audit.
Saves outputs exclusively under DeepfakeDetection/group_image_evaluation/stage33d1_audit/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AUDIT_DIR = Path(__file__).resolve().parent
GROUP_EVAL_DIR = AUDIT_DIR.parent
RESULTS_33D = GROUP_EVAL_DIR / "stage33d_results"
PROJECT_ROOT = GROUP_EVAL_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from group_image_evaluation.stage33d_results.run_stage33d_evaluation import (
    FIXED_THRESHOLD,
    MODELS,
    SEED,
    fast_roc_pr,
    predict_frozen_model,
)


def main() -> None:
    face_df = pd.read_csv(RESULTS_33D / "group_detected_faces.csv")
    with np.load(RESULTS_33D / "group_detected_features.npz", allow_pickle=False) as d:
        X = d["X"].astype(np.float32)

    geom_log = np.column_stack([
        np.log(np.maximum(face_df["bbox_area"].to_numpy(), 1.0)),
        face_df["bbox_aspect"].to_numpy(),
        face_df["det_conf"].to_numpy(),
    ]).astype(np.float32)

    for m in MODELS:
        face_df[f"{m}_prob"] = predict_frozen_model(m, X, geom_log)

    # 1. Score distributions & near-0.50 mass on synthetic_base (matched) & natural_clean
    sb = face_df[(face_df["cohort"] == "synthetic_base") & (face_df["matched_gt"])].copy()
    nc = face_df[face_df["cohort"] == "natural_clean"].copy()
    blur_df = face_df[(face_df["cohort"] == "synthetic_degraded") & (face_df["degradation"] == "blur") & (face_df["matched_gt"])].copy()

    dist_rows = []
    for cname, sub, lbl_filter in [
        ("synthetic_base_real", sb[sb["true_label"] == 0], 0),
        ("synthetic_base_fake", sb[sb["true_label"] == 1], 1),
        ("natural_clean_real", nc, 0),
        ("deg_blur_real", blur_df[blur_df["true_label"] == 0], 0),
        ("deg_blur_fake", blur_df[blur_df["true_label"] == 1], 1),
    ]:
        for m in MODELS:
            p = sub[f"{m}_prob"].to_numpy()
            dist_rows.append({
                "subset": cname,
                "model": m,
                "n": len(p),
                "mean": float(p.mean()),
                "std": float(p.std()),
                "p10": float(np.percentile(p, 10)),
                "median": float(np.median(p)),
                "p90": float(np.percentile(p, 90)),
                "frac_ge_050": float((p >= 0.50).mean()),
                "frac_near_045_055": float(((p >= 0.45) & (p <= 0.55)).mean()),
            })
    pd.DataFrame(dist_rows).to_csv(AUDIT_DIR / "stage33d1_score_distributions.csv", index=False)

    # 2. False-positive concentration (identity_group, density_tier, bbox_area)
    sb_real = sb[sb["true_label"] == 0].copy()
    conc_rows = []
    for m in MODELS:
        # natural_clean per-image FPR
        nc_img_fpr = nc.groupby("image_id")[f"{m}_prob"].apply(lambda s: float((s >= 0.50).mean())).to_dict()
        # synthetic_base real per-identity_group FPR
        sb_grp_fpr = sb_real.groupby("identity_group")[f"{m}_prob"].apply(lambda s: float((s >= 0.50).mean()))
        r_area_sb, p_area_sb = stats.spearmanr(sb_real["bbox_area"], sb_real[f"{m}_prob"])
        r_area_nc, p_area_nc = stats.spearmanr(nc["bbox_area"], nc[f"{m}_prob"])
        conc_rows.append({
            "model": m,
            "sb_real_fp_count": int((sb_real[f"{m}_prob"] >= 0.50).sum()),
            "sb_groups_with_fp": int((sb_grp_fpr > 0).sum()),
            "sb_groups_total": int(len(sb_grp_fpr)),
            "sb_max_group_fpr": float(sb_grp_fpr.max()),
            "sb_real_spearman_area_r": float(r_area_sb),
            "sb_real_spearman_area_p": float(p_area_sb),
            "nc_fp_count": int((nc[f"{m}_prob"] >= 0.50).sum()),
            "nc_spearman_area_r": float(r_area_nc),
            "nc_spearman_area_p": float(p_area_nc),
            "nc_min_img_fpr": float(min(nc_img_fpr.values())),
            "nc_max_img_fpr": float(max(nc_img_fpr.values())),
        })
    pd.DataFrame(conc_rows).to_csv(AUDIT_DIR / "stage33d1_fp_concentration.csv", index=False)

    # 3. Hypothetical diagnostic aggregation rules (NO selection/deployment)
    scene_df = pd.read_csv(RESULTS_33D / "stage33d_scene_predictions.csv")
    rules = ["any_1", "min_2", "prop_30", "majority_gt50"]
    agg_rows = []
    for cohort_k in ["synthetic_base", "synthetic_degraded", "natural_clean"]:
        sub_scenes = scene_df[scene_df["cohort"] == cohort_k]
        for m in MODELS:
            for rule in rules:
                verdicts = []
                for _, sr in sub_scenes.iterrows():
                    sf = face_df[face_df["image_id"] == sr["image_id"]]
                    n_pos = int((sf[f"{m}_prob"] >= FIXED_THRESHOLD).sum())
                    n_tot = len(sf)
                    if n_tot == 0:
                        verdicts.append("INDETERMINATE")
                    elif rule == "any_1":
                        verdicts.append("DEEPFAKE" if n_pos >= 1 else "REAL")
                    elif rule == "min_2":
                        verdicts.append("DEEPFAKE" if n_pos >= 2 else "REAL")
                    elif rule == "prop_30":
                        verdicts.append("DEEPFAKE" if (n_pos / n_tot) >= 0.30 else "REAL")
                    elif rule == "majority_gt50":
                        verdicts.append("DEEPFAKE" if (n_pos / n_tot) > 0.50 else "REAL")
                v_arr = np.array(verdicts)
                gt_arr = np.where(sub_scenes["scene_type"].isin(["synthetic_all_real", "natural_all_real"]), "REAL", "DEEPFAKE")
                all_r = sub_scenes["scene_type"].isin(["synthetic_all_real", "natural_all_real"]).to_numpy()
                all_f = (sub_scenes["scene_type"] == "synthetic_all_fake").to_numpy()
                mix = (sub_scenes["scene_type"] == "synthetic_mixed").to_numpy()
                agg_rows.append({
                    "cohort": cohort_k,
                    "model": m,
                    "hypothetical_rule": rule,
                    "scene_accuracy": float((v_arr == gt_arr).mean()),
                    "all_real_fpr": float((v_arr[all_r] == "DEEPFAKE").mean()) if all_r.any() else float("nan"),
                    "all_fake_fnr": float((v_arr[all_f] == "REAL").mean()) if all_f.any() else float("nan"),
                    "mixed_scene_acc": float((v_arr[mix] == "DEEPFAKE").mean()) if mix.any() else float("nan"),
                })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(AUDIT_DIR / "stage33d1_hypothetical_aggregations.csv", index=False)

    # 4. Identity-clustered paired bootstrap comparisons on synthetic_base (G=32 clusters)
    rng = np.random.default_rng(SEED)
    clusters = list(sb.groupby("identity_group"))
    n_c = len(clusters)
    pairs_cmp = [("mild_70_30", "legacy"), ("fft_dom_vit25", "legacy"), ("mild_70_30", "improved_ln_fusion"), ("mild_70_30", "fft_dom_vit25")]
    cmp_rows = []
    for m_a, m_b in pairs_cmp:
        d_auc, d_bal = [], []
        for _ in range(2000):
            idxs = rng.integers(0, n_c, size=n_c)
            sub_b = pd.concat([clusters[i][1] for i in idxs], ignore_index=True)
            yb = sub_b["true_label"].to_numpy()
            pa = sub_b[f"{m_a}_prob"].to_numpy()
            pb = sub_b[f"{m_b}_prob"].to_numpy()
            auca, _ = fast_roc_pr(yb, pa)
            aucb, _ = fast_roc_pr(yb, pb)
            if np.isfinite(auca) and np.isfinite(aucb):
                d_auc.append(auca - aucb)
            pos = yb == 1
            def _bal(pr):
                tp = float(np.sum(pr & pos)); fn = float(np.sum((~pr) & pos))
                fp = float(np.sum(pr & (~pos))); tn = float(np.sum((~pr) & (~pos)))
                return 0.5 * (tp / max(tp + fn, 1.0) + tn / max(tn + fp, 1.0))
            d_bal.append(_bal(pa >= 0.50) - _bal(pb >= 0.50))
        cmp_rows.append({
            "comparison": f"{m_a} - {m_b}",
            "delta_auc_mean": float(np.mean(d_auc)),
            "delta_auc_ci95_low": float(np.percentile(d_auc, 2.5)),
            "delta_auc_ci95_high": float(np.percentile(d_auc, 97.5)),
            "delta_bal_mean": float(np.mean(d_bal)),
            "delta_bal_ci95_low": float(np.percentile(d_bal, 2.5)),
            "delta_bal_ci95_high": float(np.percentile(d_bal, 97.5)),
        })
    pd.DataFrame(cmp_rows).to_csv(AUDIT_DIR / "stage33d1_paired_cluster_comparisons.csv", index=False)

    # Plot: Real vs Fake score distributions on synthetic_base + natural_clean
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, m in zip(axes.flat, MODELS):
        ax.hist(sb[sb["true_label"] == 0][f"{m}_prob"], bins=bins, alpha=0.55, density=True, label="Syn Real", color="#2b6cb0")
        ax.hist(sb[sb["true_label"] == 1][f"{m}_prob"], bins=bins, alpha=0.55, density=True, label="Syn Fake", color="#c53030")
        ax.hist(nc[f"{m}_prob"], bins=bins, histtype="step", linewidth=1.6, density=True, label="Natural Real", color="#2f855a")
        ax.axvline(0.50, color="k", linestyle="--", linewidth=1)
        ax.set_title(m)
        ax.set_xlabel("Predicted Fake Prob")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("Stage 33D.1: Face Probability Distributions (Synthetic Base vs. Clean Natural Controls)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(AUDIT_DIR / "stage33d1_score_distributions.png", dpi=150)
    plt.close(fig)

    print("=== FP CONCENTRATION ===")
    print(pd.DataFrame(conc_rows).to_string(index=False))
    print("\n=== BLUR DISTRIBUTIONS (deg_blur_real & deg_blur_fake) ===")
    ddf = pd.DataFrame(dist_rows)
    print(ddf[ddf["subset"].str.startswith("deg_blur")][["subset", "model", "mean", "median", "frac_ge_050"]].to_string(index=False))
    print("\n=== HYPOTHETICAL AGGREGATION (synthetic_base & natural_clean) ===")
    print(agg_df[agg_df["cohort"].isin(["synthetic_base", "natural_clean"])].to_string(index=False))
    print("\n=== PAIRED CLUSTER COMPARISONS (G=32) ===")
    print(pd.DataFrame(cmp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
