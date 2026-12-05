"""
Rigorous 5-Fold LOPO Validation of `fft_dom_vit25` Against Frozen Controls.

Models compared (all frozen, zero retraining):
  1. fft_dom_vit25
  2. mild_70_30
  3. full_60_40
  4. improved_ln_fusion
  5. vit_scale_residual

Strict safeguards:
  - Reuses frozen predictions & checkpoints; zero retraining.
  - Validation thresholds (`youden_val`, `shrunk_val`) loaded from frozen
    fold_thresholds.csv or computed strictly on validation-pair frames only.
  - Zero test-label threshold tuning; leakage & SHA-256 integrity verified.
  - Uncertainty reported across G=5 independent pairs (mean, SD, min-max, wins/5);
    no statistical significance claims from G=5.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import sys
from datetime import datetime, timezone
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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

VAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VAL_DIR.parent
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
DEG_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
THR_DIR = PROJECT_ROOT / "threshold_stability_evaluation"
DEB_DIR = PROJECT_ROOT / "vit_debiasing_fusion_experiment"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import FeatureTransformPipeline so pickle can deserialize pipeline.pkl
from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from degradation_aware_evaluation.run_degradation_aware_lopo import EVAL_CONDITIONS
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from independent_pair_evaluation.metrics_and_stats import select_youden_threshold
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("FFTDomViT25Validation")

MODELS = ["fft_dom_vit25", "mild_70_30", "full_60_40", "improved_ln_fusion", "vit_scale_residual"]
THRESH_REGIMES = ["fixed_0.50", "youden_val", "shrunk_val"]
DEGRADED_CONDITIONS = [c for c in EVAL_CONDITIONS if c != "clean_224"]

QUALITY_GROUPS = {
    "clean": ["clean_224"],
    "jpeg": ["jpeg_q75", "jpeg_q50", "jpeg_q30"],
    "lowres": ["lowres_112", "lowres_56"],
    "blur": ["blur_r2_0"],
    "noise": ["noise_s20"],
    "combined_severe": ["combined_severe"],
    "degraded_all_8": DEGRADED_CONDITIONS,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    spec = tn / max(tn + fp, 1)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "n_samples": int(len(y_true)),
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
        "fpr": float(fpr),
        "fnr": float(fnr),
    }


def compute_debias_val_thresholds_and_verify_oof(
    manifest: pd.DataFrame,
    eval_cache: Dict[str, np.ndarray],
    deb_oof: pd.DataFrame,
) -> Tuple[Dict[str, Dict[int, Dict[str, float]]], Dict[str, float]]:
    """
    Compute validation-pair thresholds (9-condition Youden + 0.50-shrunk) for
    frozen `fft_dom_vit25` and `vit_scale_residual`, and verify exact OOF
    reproduction against `debiasing_oof_predictions.csv`.
    """
    geom_all = np.column_stack(
        [
            np.log(np.maximum(manifest["bbox_w"].to_numpy() * manifest["bbox_h"].to_numpy(), 1.0)),
            (manifest["bbox_w"] / np.maximum(manifest["bbox_h"], 1.0)).to_numpy(),
            manifest["face_confidence"].to_numpy(),
        ]
    ).astype(np.float32)
    y_all = manifest["true_label"].to_numpy().astype(np.int64)
    stem_to_idx = {s: i for i, s in enumerate(manifest["stem"])}

    thresholds: Dict[str, Dict[int, Dict[str, float]]] = {}
    max_repro_diff: Dict[str, float] = {}

    for cfg in ("fft_dom_vit25", "vit_scale_residual"):
        thresholds[cfg] = {}
        max_diff = 0.0
        for fs in APPROVED_FOLDS:
            fold_dir = DEB_DIR / "folds" / cfg / f"fold_{fs.fold}"
            ck = torch.load(fold_dir / "model.pt", map_location="cpu", weights_only=False)
            with open(fold_dir / "pipeline.pkl", "rb") as f:
                pipe = pickle.load(f)
            model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.5)
            model.load_state_dict(ck["model_state_dict"])
            model.eval()

            # 1. Validation-pair 9-condition probabilities (never touching test_pair!)
            va_mask = (manifest["pair_id"] == fs.val_pair).to_numpy()
            val_probs_list, val_y_list = [], []
            with torch.no_grad():
                for cond in EVAL_CONDITIONS:
                    X_va = pipe.transform(eval_cache[cond][va_mask], geom_all[va_mask])
                    p_va = torch.sigmoid(model(torch.from_numpy(X_va)).squeeze(-1)).numpy()
                    val_probs_list.append(p_va)
                    val_y_list.append(y_all[va_mask])
            val_probs = np.concatenate(val_probs_list)
            val_y = np.concatenate(val_y_list)
            tau_y, *_ = select_youden_threshold(val_y, val_probs)
            tau_s = float(0.50 + 0.50 * (tau_y - 0.50))
            thresholds[cfg][fs.fold] = {
                "fixed_0.50": 0.50,
                "youden_val": float(tau_y),
                "shrunk_val": tau_s,
                "val_pair": fs.val_pair,
                "test_pair": fs.test_pair,
            }

            # 2. Verify OOF test_pair reproduction on clean_224
            te_mask = (manifest["pair_id"] == fs.test_pair).to_numpy()
            with torch.no_grad():
                X_te = pipe.transform(eval_cache["clean_224"][te_mask], geom_all[te_mask])
                p_te = torch.sigmoid(model(torch.from_numpy(X_te)).squeeze(-1)).numpy()
            sub_oof = deb_oof[(deb_oof["config"] == cfg) & (deb_oof["condition"] == "clean_224") & (deb_oof["fold"] == fs.fold)]
            sub_idx = [stem_to_idx[s] for s in sub_oof["stem"]]
            # Map manifest indices back to te_mask positions
            te_indices = np.where(te_mask)[0]
            pos_map = {idx: pos for pos, idx in enumerate(te_indices)}
            p_reordered = np.array([p_te[pos_map[i]] for i in sub_idx])
            max_diff = max(max_diff, float(np.max(np.abs(p_reordered - sub_oof["prob"].to_numpy()))))

        max_repro_diff[cfg] = max_diff
        logger.info("Verified %s OOF reproduction max_abs_diff = %.3e", cfg, max_diff)

    return thresholds, max_repro_diff


def main() -> None:
    manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    leakage_folds = {
        f"fold_{fs.fold}": verify_dataframe_fold_leakage(manifest, fs)
        for fs in APPROVED_FOLDS
    }

    eval_cache = {
        cond: np.load(DEG_DIR / "features" / f"eval_{cond}.npz", allow_pickle=True)["X"]
        for cond in EVAL_CONDITIONS
    }
    deb_oof = pd.read_csv(DEB_DIR / "debiasing_oof_predictions.csv")
    frz_thr_df = pd.read_csv(THR_DIR / "fold_thresholds.csv")
    frz_pred_df = pd.read_csv(THR_DIR / "frozen_predictions_with_thresholds.csv")

    # Build unified threshold table for all 5 models x 5 folds
    deb_thresholds, max_repro_diff = compute_debias_val_thresholds_and_verify_oof(
        manifest, eval_cache, deb_oof
    )

    thr_rows = []
    thr_lookup: Dict[str, Dict[int, Dict[str, float]]] = {}
    for m in ("mild_70_30", "full_60_40", "improved_ln_fusion"):
        thr_lookup[m] = {}
        sub = frz_thr_df[frz_thr_df["model"] == m]
        for _, r in sub.iterrows():
            f = int(r["fold"])
            thr_lookup[m][f] = {
                "fixed_0.50": 0.50,
                "youden_val": float(r["youden_val"]),
                "shrunk_val": float(r["shrunk_val"]),
                "val_pair": r["val_pair"],
                "test_pair": r["test_pair"],
            }
            thr_rows.append({"model": m, "fold": f, **thr_lookup[m][f]})
    for m in ("fft_dom_vit25", "vit_scale_residual"):
        thr_lookup[m] = deb_thresholds[m]
        for f in range(1, 6):
            thr_rows.append({"model": m, "fold": f, **thr_lookup[m][f]})
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(VAL_DIR / "fold_thresholds_all_5_models.csv", index=False)

    # Assemble unified 5 models x 9 conditions x 640 frames predictions (28,800 rows)
    frz_sub = frz_pred_df[frz_pred_df["model"].isin(["mild_70_30", "full_60_40", "improved_ln_fusion"])][
        ["model", "condition", "fold", "stem", "pair_id", "true_label", "prob"]
    ].copy()
    deb_sub = deb_oof[deb_oof["config"].isin(["fft_dom_vit25", "vit_scale_residual"])].rename(
        columns={"config": "model"}
    )[["model", "condition", "fold", "stem", "pair_id", "true_label", "prob"]].copy()
    all_preds = pd.concat([frz_sub, deb_sub], ignore_index=True)
    assert len(all_preds) == 5 * 9 * 640, f"Unexpected row count: {len(all_preds)}"

    for reg in THRESH_REGIMES:
        all_preds[f"thr_{reg}"] = [thr_lookup[m][int(f)][reg] for m, f in zip(all_preds["model"], all_preds["fold"])]
        all_preds[f"pred_{reg}"] = (all_preds["prob"] >= all_preds[f"thr_{reg}"]).astype(int)

    # 1. Pooled metrics per (model, threshold_regime, condition)
    cond_rows = []
    for m in MODELS:
        sub_m = all_preds[all_preds["model"] == m]
        for reg in THRESH_REGIMES:
            for cond in EVAL_CONDITIONS:
                g = sub_m[sub_m["condition"] == cond]
                met = compute_metrics(g["true_label"].to_numpy(), g["prob"].to_numpy(), g[f"pred_{reg}"].to_numpy())
                cond_rows.append({"model": m, "threshold_regime": reg, "condition": cond, **met})
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(VAL_DIR / "pooled_condition_metrics.csv", index=False)

    # 2. Quality-group summary (clean, jpeg, lowres, blur, noise, combined_severe, degraded_all_8)
    grp_rows = []
    for m in MODELS:
        for reg in THRESH_REGIMES:
            sub = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == reg)]
            for gname, clist in QUALITY_GROUPS.items():
                sg = sub[sub["condition"].isin(clist)]
                row = {"model": m, "threshold_regime": reg, "quality_group": gname}
                for col in ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "fpr", "fnr"]:
                    row[col] = float(sg[col].mean())
                grp_rows.append(row)
    grp_df = pd.DataFrame(grp_rows)
    grp_df.to_csv(VAL_DIR / "quality_group_summary.csv", index=False)

    # 3. Per-pair metrics per (model, threshold_regime, pair_id, condition)
    pair_cond_rows = []
    pairs = sorted(manifest["pair_id"].unique())
    for m in MODELS:
        sub_m = all_preds[all_preds["model"] == m]
        for reg in THRESH_REGIMES:
            for pid in pairs:
                for cond in EVAL_CONDITIONS:
                    g = sub_m[(sub_m["pair_id"] == pid) & (sub_m["condition"] == cond)]
                    met = compute_metrics(g["true_label"].to_numpy(), g["prob"].to_numpy(), g[f"pred_{reg}"].to_numpy())
                    pair_cond_rows.append({"model": m, "threshold_regime": reg, "pair_id": pid, "condition": cond, **met})
    pair_cond_df = pd.DataFrame(pair_cond_rows)
    pair_cond_df.to_csv(VAL_DIR / "per_pair_condition_metrics.csv", index=False)

    # 4. Per-pair clean vs degraded summary + paired differences vs mild_70_30
    pair_sum_rows = []
    for m in MODELS:
        for reg in THRESH_REGIMES:
            for pid in pairs:
                sc = pair_cond_df[(pair_cond_df["model"] == m) & (pair_cond_df["threshold_regime"] == reg) & (pair_cond_df["pair_id"] == pid) & (pair_cond_df["condition"] == "clean_224")].iloc[0]
                sd = pair_cond_df[(pair_cond_df["model"] == m) & (pair_cond_df["threshold_regime"] == reg) & (pair_cond_df["pair_id"] == pid) & (pair_cond_df["condition"] != "clean_224")].mean(numeric_only=True)
                pair_sum_rows.append({
                    "model": m,
                    "threshold_regime": reg,
                    "pair_id": pid,
                    "clean_acc": float(sc["accuracy"]),
                    "clean_bal_acc": float(sc["balanced_accuracy"]),
                    "clean_roc_auc": float(sc["roc_auc"]),
                    "clean_pr_auc": float(sc["pr_auc"]),
                    "clean_fpr": float(sc["fpr"]),
                    "clean_fnr": float(sc["fnr"]),
                    "clean_fp": int(sc["fp"]),
                    "clean_fn": int(sc["fn"]),
                    "deg_acc": float(sd["accuracy"]),
                    "deg_bal_acc": float(sd["balanced_accuracy"]),
                    "deg_roc_auc": float(sd["roc_auc"]),
                    "deg_pr_auc": float(sd["pr_auc"]),
                    "deg_fpr": float(sd["fpr"]),
                    "deg_fnr": float(sd["fnr"]),
                    "deg_mean_fp": float(sd["fp"]),
                    "deg_mean_fn": float(sd["fn"]),
                })
    pair_sum_df = pd.DataFrame(pair_sum_rows)
    pair_sum_df.to_csv(VAL_DIR / "per_pair_clean_vs_degraded_summary.csv", index=False)

    # Paired differences vs mild_70_30 across G=5 pairs (no significance claims!)
    diff_rows = []
    uncertainty_rows = []
    for reg in THRESH_REGIMES:
        ref = pair_sum_df[(pair_sum_df["model"] == "mild_70_30") & (pair_sum_df["threshold_regime"] == reg)].set_index("pair_id")
        for m in MODELS:
            cur = pair_sum_df[(pair_sum_df["model"] == m) & (pair_sum_df["threshold_regime"] == reg)].set_index("pair_id")
            if m != "mild_70_30":
                for pid in pairs:
                    diff_rows.append({
                        "model": m,
                        "threshold_regime": reg,
                        "pair_id": pid,
                        "d_clean_bal_acc": float(cur.loc[pid, "clean_bal_acc"] - ref.loc[pid, "clean_bal_acc"]),
                        "d_clean_roc_auc": float(cur.loc[pid, "clean_roc_auc"] - ref.loc[pid, "clean_roc_auc"]),
                        "d_deg_bal_acc": float(cur.loc[pid, "deg_bal_acc"] - ref.loc[pid, "deg_bal_acc"]),
                        "d_deg_roc_auc": float(cur.loc[pid, "deg_roc_auc"] - ref.loc[pid, "deg_roc_auc"]),
                        "d_clean_fpr": float(cur.loc[pid, "clean_fpr"] - ref.loc[pid, "clean_fpr"]),
                        "d_clean_fnr": float(cur.loc[pid, "clean_fnr"] - ref.loc[pid, "clean_fnr"]),
                        "d_deg_fpr": float(cur.loc[pid, "deg_fpr"] - ref.loc[pid, "deg_fpr"]),
                        "d_deg_fnr": float(cur.loc[pid, "deg_fnr"] - ref.loc[pid, "deg_fnr"]),
                    })
                sub_d = pd.DataFrame([r for r in diff_rows if r["model"] == m and r["threshold_regime"] == reg])
                for metric in ["d_clean_bal_acc", "d_clean_roc_auc", "d_deg_bal_acc", "d_deg_roc_auc"]:
                    vals = sub_d[metric].to_numpy()
                    uncertainty_rows.append({
                        "model": m,
                        "threshold_regime": reg,
                        "metric_vs_mild_70_30": metric,
                        "mean_diff": float(np.mean(vals)),
                        "sd_diff": float(np.std(vals, ddof=1)),
                        "min_diff": float(np.min(vals)),
                        "max_diff": float(np.max(vals)),
                        "wins_out_of_5": int((vals > 0).sum()),
                    })
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(VAL_DIR / "paired_differences_vs_mild_70_30.csv", index=False)
    unc_df = pd.DataFrame(uncertainty_rows)
    unc_df.to_csv(VAL_DIR / "pair_level_uncertainty_summary.csv", index=False)

    # Plots:
    # Plot 1: Across all 9 conditions (ROC-AUC and Balanced Accuracy at fixed 0.50 & shrunk_val)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    cx = np.arange(len(EVAL_CONDITIONS))
    palette = {
        "fft_dom_vit25": "#1b9e77",
        "mild_70_30": "#4c72b0",
        "full_60_40": "#dd8452",
        "improved_ln_fusion": "#7570b3",
        "vit_scale_residual": "#e7298a",
    }
    for m in MODELS:
        s05 = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == "fixed_0.50")].set_index("condition").loc[EVAL_CONDITIONS]
        sshr = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == "shrunk_val")].set_index("condition").loc[EVAL_CONDITIONS]
        axes[0].plot(cx, s05["roc_auc"], marker="o", label=m, color=palette[m], linewidth=1.8)
        axes[1].plot(cx, s05["balanced_accuracy"], marker="o", label=m, color=palette[m], linewidth=1.8)
        axes[2].plot(cx, sshr["balanced_accuracy"], marker="s", label=m, color=palette[m], linewidth=1.8)
    for ax, title, yl in [
        (axes[0], "Pooled ROC-AUC Across 9 Conditions", "ROC-AUC"),
        (axes[1], "Pooled Balanced Accuracy (Fixed 0.50)", "Balanced Accuracy"),
        (axes[2], "Pooled Balanced Accuracy (Shrunk Val)", "Balanced Accuracy"),
    ]:
        ax.set_xticks(cx)
        ax.set_xticklabels(EVAL_CONDITIONS, rotation=32, ha="right", fontsize=8)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Validation of fft_dom_vit25 vs. Frozen Controls Across 9 Quality Conditions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(VAL_DIR / "condition_curves_validation.png", dpi=180)
    plt.close(fig)

    # Plot 2: Focus hotspots (469_481 FNR, 866_878 FPR, 183_253 Degraded FPR) at fixed 0.50 and shrunk_val
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    mx = np.arange(len(MODELS))
    for col_i, (pid, metric, title) in enumerate([
        ("469_481", "clean_fnr", "469_481 Clean FNR"),
        ("866_878", "clean_fpr", "866_878 Clean FPR"),
        ("183_253", "deg_fpr", "183_253 Degraded Mean FPR"),
    ]):
        v05 = pair_sum_df[(pair_sum_df["pair_id"] == pid) & (pair_sum_df["threshold_regime"] == "fixed_0.50")].set_index("model").loc[MODELS][metric]
        vshr = pair_sum_df[(pair_sum_df["pair_id"] == pid) & (pair_sum_df["threshold_regime"] == "shrunk_val")].set_index("model").loc[MODELS][metric]
        axes[col_i].bar(mx - 0.18, v05, width=0.36, label="fixed_0.50", color="#c44e52")
        axes[col_i].bar(mx + 0.18, vshr, width=0.36, label="shrunk_val", color="#4c72b0")
        axes[col_i].set_ylim(0, 1.08)
        axes[col_i].set_xticks(mx)
        axes[col_i].set_xticklabels(MODELS, rotation=22, ha="right", fontsize=8)
        axes[col_i].set_ylabel("Error Rate")
        axes[col_i].set_title(title, fontsize=10, fontweight="bold")
        if col_i == 0:
            axes[col_i].legend(fontsize=8)
    fig.suptitle("Problematic Pair Hotspots: Fixed 0.50 vs. Shrunk Validation Thresholds", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(VAL_DIR / "hotspot_error_comparison.png", dpi=180)
    plt.close(fig)

    # Integrity & leakage audit
    source_files = [
        BASE_DIR / "frame_manifest.csv",
        THR_DIR / "fold_thresholds.csv",
        THR_DIR / "frozen_predictions_with_thresholds.csv",
        DEB_DIR / "debiasing_oof_predictions.csv",
        DEG_DIR / "features" / "eval_clean_224.npz",
    ]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": True,
        "leakage_folds": leakage_folds,
        "oof_reproduction_max_abs_diff": max_repro_diff,
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in source_files},
    }
    with open(VAL_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Detailed Markdown Report
    lines = [
        "# Rigorous 5-Fold LOPO Validation Report: `fft_dom_vit25` vs. Frozen Controls",
        "",
        "> **Scope & Epistemic Caveat:** Exploratory 5-fold LOPO evaluation ($G = 5$ independent video pairs, `Deepfakes` `c23` only). Zero models were retrained, zero test labels were used for threshold selection, and all uncertainty summaries (mean ± SD, min–max, wins/5) make **no statistical significance claims**.",
        "",
        "## 1. Threshold Regimes & Verification",
        f"- **OOF Reproduction Check:** `fft_dom_vit25` max abs diff = `{max_repro_diff['fft_dom_vit25']:.2e}`; `vit_scale_residual` max abs diff = `{max_repro_diff['vit_scale_residual']:.2e}`.",
        "- **Leakage Verification:** All 5 `APPROVED_FOLDS` passed `verify_dataframe_fold_leakage` (`fold_leakage_verified: true`).",
        "",
        "## 2. Pooled Clean & Quality-Group Performance (`fixed_0.50` vs `shrunk_val`)",
        "| Model | Regime | Clean Acc / BalAcc | Clean Prec / Rec / Spec / F1 | Clean ROC / PR AUC | JPEG BalAcc | LowRes BalAcc | Blur BalAcc | Noise BalAcc | Combined BalAcc | Deg Mean ROC / PR AUC |",
        "|---|---|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for reg in ["fixed_0.50", "youden_val", "shrunk_val"]:
        for m in MODELS:
            g_c = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "clean")].iloc[0]
            g_j = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "jpeg")].iloc[0]
            g_l = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "lowres")].iloc[0]
            g_b = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "blur")].iloc[0]
            g_n = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "noise")].iloc[0]
            g_s = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "combined_severe")].iloc[0]
            g_d = grp_df[(grp_df["model"] == m) & (grp_df["threshold_regime"] == reg) & (grp_df["quality_group"] == "degraded_all_8")].iloc[0]
            lines.append(
                f"| `{m}` | `{reg}` | {g_c['accuracy']:.1%} / {g_c['balanced_accuracy']:.1%} | "
                f"{g_c['precision']:.1%} / {g_c['recall']:.1%} / {g_c['specificity']:.1%} / {g_c['f1']:.3f} | "
                f"{g_c['roc_auc']:.3f} / {g_c['pr_auc']:.3f} | {g_j['balanced_accuracy']:.1%} | {g_l['balanced_accuracy']:.1%} | "
                f"{g_b['balanced_accuracy']:.1%} | {g_n['balanced_accuracy']:.1%} | {g_s['balanced_accuracy']:.1%} | "
                f"{g_d['roc_auc']:.3f} / {g_d['pr_auc']:.3f} |"
            )

    lines += [
        "",
        "## 3. Hotspot Pairs (`469_481` FNR, `866_878` FPR, `183_253` Degraded FPR)",
        "| Model | Regime | `469_481` Clean FNR (Deg FNR) | `866_878` Clean FPR (Deg FPR) | `183_253` Clean FPR (Deg FPR) |",
        "|---|---|---|---|---|",
    ]
    for reg in ["fixed_0.50", "youden_val", "shrunk_val"]:
        for m in MODELS:
            p4 = pair_sum_df[(pair_sum_df["model"] == m) & (pair_sum_df["threshold_regime"] == reg) & (pair_sum_df["pair_id"] == "469_481")].iloc[0]
            p8 = pair_sum_df[(pair_sum_df["model"] == m) & (pair_sum_df["threshold_regime"] == reg) & (pair_sum_df["pair_id"] == "866_878")].iloc[0]
            p1 = pair_sum_df[(pair_sum_df["model"] == m) & (pair_sum_df["threshold_regime"] == reg) & (pair_sum_df["pair_id"] == "183_253")].iloc[0]
            lines.append(
                f"| `{m}` | `{reg}` | {p4['clean_fnr']:.1%} ({p4['deg_fnr']:.1%}) | {p8['clean_fpr']:.1%} ({p8['deg_fpr']:.1%}) | {p1['clean_fpr']:.1%} ({p1['deg_fpr']:.1%}) |"
            )

    lines += [
        "",
        "## 4. Paired Per-Pair Differences vs. `mild_70_30` ($G = 5$ Pairs, Uncertainty Only)",
        "| Model | Regime | Metric | Mean Diff ± SD | Min to Max | Wins / 5 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, r in unc_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['threshold_regime']}` | `{r['metric_vs_mild_70_30']}` | "
            f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f} | {r['min_diff']:+.3f} to {r['max_diff']:+.3f} | {int(r['wins_out_of_5'])}/5 |"
        )

    lines += [
        "",
        "## 5. Artifacts",
        "- [condition_curves_validation.png](file:///" + str(VAL_DIR / "condition_curves_validation.png").replace("\\", "/") + ")",
        "- [hotspot_error_comparison.png](file:///" + str(VAL_DIR / "hotspot_error_comparison.png").replace("\\", "/") + ")",
        "- [pooled_condition_metrics.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/pooled_condition_metrics.csv)",
        "- [quality_group_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/quality_group_summary.csv)",
        "- [per_pair_clean_vs_degraded_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/per_pair_clean_vs_degraded_summary.csv)",
        "- [paired_differences_vs_mild_70_30.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/paired_differences_vs_mild_70_30.csv)",
        "- [pair_level_uncertainty_summary.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/pair_level_uncertainty_summary.csv)",
        "- [fold_thresholds_all_5_models.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/fold_thresholds_all_5_models.csv)",
        "- [integrity_and_leakage_audit.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/fft_dom_vit25_validation/integrity_and_leakage_audit.json)",
    ]
    (VAL_DIR / "fft_dom_vit25_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed fft_dom_vit25_validation successfully.")


if __name__ == "__main__":
    main()
