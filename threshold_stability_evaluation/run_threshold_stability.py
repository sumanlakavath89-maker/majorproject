"""
Threshold Stability Evaluation Across 5-Fold LOPO Frozen Predictions.

Compares ONLY:
  1. mild_70_30
  2. full_60_40
  3. improved_ln_fusion

Requirements enforced:
- Reuses existing frozen 5-fold OOF test probabilities and validation-only thresholds.
- Zero retraining; zero test-label usage in threshold selection.
- Evaluates fixed 0.50, validation-selected Youden (tau_y), and shrunk validation (tau_s).
- Reports clean_224 and all 8 degraded conditions separately + clean vs degraded recall trade-offs.
- Reports per-fold threshold variation, FP/FN error counts & hotspots, leakage/integrity checks,
  CSVs, plots, and threshold_stability_report.md.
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

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BASE_LOPO_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_LOPO_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
DEG_LOPO_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
BAL_LOPO_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.run_degradation_aware_lopo import EVAL_CONDITIONS
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from independent_pair_evaluation.metrics_and_stats import compute_classification_metrics

DEGRADED_CONDITIONS = [c for c in EVAL_CONDITIONS if c != "clean_224"]
TARGET_MODELS = ["improved_ln_fusion", "mild_70_30", "full_60_40"]
THRESH_REGIMES = ["fixed_0.50", "youden_val", "shrunk_val"]


def sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_validation_thresholds() -> Dict[str, Dict[int, Dict[str, float]]]:
    """Load exact saved validation-only thresholds for all 3 models across Folds 1..5."""
    thresholds: Dict[str, Dict[int, Dict[str, float]]] = {m: {} for m in TARGET_MODELS}

    for f in APPROVED_FOLDS:
        # 1. improved_ln_fusion (from 9-condition validation in degradation_aware_evaluation)
        deg_fs = json.loads((DEG_LOPO_DIR / "folds" / f"fold_{f.fold}" / "fold_summary.json").read_text(encoding="utf-8"))
        tau_s_imp = float(deg_fs["shrunk_val_thresholds"]["improved_ln_fusion"])
        tau_y_imp = float(2.0 * tau_s_imp - 0.50)  # Exact algebraic inverse of tau_s = 0.5 + 0.5*(tau_y - 0.5)
        thresholds["improved_ln_fusion"][f.fold] = {
            "fixed_0.50": 0.50,
            "youden_val": tau_y_imp,
            "shrunk_val": tau_s_imp,
            "val_pair": f.val_pair,
            "test_pair": f.test_pair,
        }

        # 2. mild_70_30 & full_60_40 (from clean_degradation_balanced_evaluation)
        for cfg in ("mild_70_30", "full_60_40"):
            fs = json.loads((BAL_LOPO_DIR / "folds" / cfg / f"fold_{f.fold}" / "fold_summary.json").read_text(encoding="utf-8"))
            thresholds[cfg][f.fold] = {
                "fixed_0.50": 0.50,
                "youden_val": float(fs["tau_y"]),
                "shrunk_val": float(fs["tau_s"]),
                "val_pair": f.val_pair,
                "test_pair": f.test_pair,
            }

    return thresholds


def run_evaluation() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(BASE_LOPO_DIR / "frame_manifest.csv")

    # 1. Integrity & leakage checks on frozen source artifacts
    integrity_files = {
        "frame_manifest.csv": BASE_LOPO_DIR / "frame_manifest.csv",
        "best_checkpoint.pt": PROJECT_ROOT / "outputs/fusion/checkpoints/best_checkpoint.pt",
        "deg_oof_predictions.csv": DEG_LOPO_DIR / "oof_degradation_predictions.csv",
        "bal_oof_predictions.csv": BAL_LOPO_DIR / "oof_predictions_all_configs.csv",
    }
    leakage_folds = {
        f"fold_{f.fold}": verify_dataframe_fold_leakage(manifest_df, f)
        for f in APPROVED_FOLDS
    }

    thresholds = load_frozen_validation_thresholds()

    # Load frozen probabilities and align strictly by (condition, stem, fold, pair_id, true_label)
    deg_oof = pd.read_csv(DEG_LOPO_DIR / "oof_degradation_predictions.csv")
    bal_oof = pd.read_csv(BAL_LOPO_DIR / "oof_predictions_all_configs.csv")

    imp_df = deg_oof[["stem", "pair_id", "source_video_id", "class_label", "true_label", "fold", "condition", "improved_ln_fusion_prob"]].rename(
        columns={"improved_ln_fusion_prob": "prob"}
    )
    imp_df["model"] = "improved_ln_fusion"

    mild_df = bal_oof[bal_oof["model"] == "mild_70_30"][["stem", "pair_id", "source_video_id", "class_label", "true_label", "fold", "condition", "prob"]].copy()
    mild_df["model"] = "mild_70_30"

    full_df = bal_oof[bal_oof["model"] == "full_60_40"][["stem", "pair_id", "source_video_id", "class_label", "true_label", "fold", "condition", "prob"]].copy()
    full_df["model"] = "full_60_40"

    all_preds = pd.concat([imp_df, mild_df, full_df], axis=0, ignore_index=True)

    # Verify exact row counts (3 models * 9 conditions * 640 frames = 17,280 rows)
    assert len(all_preds) == 3 * len(EVAL_CONDITIONS) * 640, f"Unexpected row count: {len(all_preds)}"

    # Apply fold-specific thresholds without touching test labels
    for regime in THRESH_REGIMES:
        thr_col = [thresholds[m][int(fd)][regime] for m, fd in zip(all_preds["model"], all_preds["fold"])]
        all_preds[f"thr_{regime}"] = thr_col
        all_preds[f"pred_{regime}"] = (all_preds["prob"] >= all_preds[f"thr_{regime}"]).astype(int)

    all_preds.to_csv(EVAL_DIR / "frozen_predictions_with_thresholds.csv", index=False)

    # 2. Threshold variation across folds CSV
    fold_thr_rows: List[Dict] = []
    thr_summary_rows: List[Dict] = []
    for m in TARGET_MODELS:
        y_vals, s_vals = [], []
        for f in APPROVED_FOLDS:
            t_y = thresholds[m][f.fold]["youden_val"]
            t_s = thresholds[m][f.fold]["shrunk_val"]
            y_vals.append(t_y)
            s_vals.append(t_s)
            fold_thr_rows.append({
                "model": m,
                "fold": f.fold,
                "val_pair": f.val_pair,
                "test_pair": f.test_pair,
                "fixed_0.50": 0.50,
                "youden_val": t_y,
                "shrunk_val": t_s,
            })
        for reg, vals in [("youden_val", y_vals), ("shrunk_val", s_vals)]:
            thr_summary_rows.append({
                "model": m,
                "threshold_regime": reg,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "range": float(np.max(vals) - np.min(vals)),
            })

    fold_thr_df = pd.DataFrame(fold_thr_rows)
    fold_thr_df.to_csv(EVAL_DIR / "fold_thresholds.csv", index=False)
    thr_summary_df = pd.DataFrame(thr_summary_rows)
    thr_summary_df.to_csv(EVAL_DIR / "threshold_variation_summary.csv", index=False)

    # 3. Per-condition & per-pair metrics across all 3 threshold regimes
    cond_rows: List[Dict] = []
    pair_rows: List[Dict] = []
    for m in TARGET_MODELS:
        sub_m = all_preds[all_preds["model"] == m]
        for cond in EVAL_CONDITIONS:
            sub_c = sub_m[sub_m["condition"] == cond]
            yc = sub_c["true_label"].to_numpy(dtype=int)
            pc = sub_c["prob"].to_numpy(dtype=float)

            for regime in THRESH_REGIMES:
                preds = sub_c[f"pred_{regime}"].to_numpy(dtype=int)
                # Compute metrics directly from binary decisions + raw probs for AUC/PR-AUC
                from sklearn.metrics import (
                    accuracy_score,
                    average_precision_score,
                    balanced_accuracy_score,
                    confusion_matrix,
                    f1_score,
                    precision_score,
                    recall_score,
                    roc_auc_score,
                )
                cm = confusion_matrix(yc, preds, labels=[0, 1])
                tn, fp, fn, tp = [int(v) for v in cm.ravel()]
                cond_rows.append({
                    "model": m,
                    "condition": cond,
                    "is_clean": cond == "clean_224",
                    "threshold_regime": regime,
                    "n_samples": int(len(yc)),
                    "accuracy": float(accuracy_score(yc, preds)),
                    "precision": float(precision_score(yc, preds, zero_division=0)),
                    "recall": float(recall_score(yc, preds, zero_division=0)),
                    "specificity": float(tn / (tn + fp)),
                    "f1_score": float(f1_score(yc, preds, zero_division=0)),
                    "balanced_accuracy": float(balanced_accuracy_score(yc, preds)),
                    "roc_auc": float(roc_auc_score(yc, pc)),
                    "pr_auc": float(average_precision_score(yc, pc)),
                    "fpr": float(fp / (fp + tn)),
                    "fnr": float(fn / (fn + tp)),
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                })

                # Per-pair metrics inside this condition
                for f in APPROVED_FOLDS:
                    sub_p = sub_c[sub_c["pair_id"] == f.test_pair]
                    yp = sub_p["true_label"].to_numpy(dtype=int)
                    pp = sub_p["prob"].to_numpy(dtype=float)
                    thr_v = thresholds[m][f.fold][regime]
                    pm = compute_classification_metrics(yp, pp, thr_v)
                    pair_rows.append({
                        "model": m, "condition": cond, "is_clean": cond == "clean_224",
                        "threshold_regime": regime, "fold": f.fold, "pair_id": f.test_pair,
                        **pm,
                    })

    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(EVAL_DIR / "condition_threshold_metrics.csv", index=False)
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(EVAL_DIR / "per_pair_threshold_metrics.csv", index=False)

    # 4. Clean vs Degraded Recall Trade-off Summary
    tradeoff_rows: List[Dict] = []
    for m in TARGET_MODELS:
        for regime in THRESH_REGIMES:
            cl = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == regime) & (cond_df["is_clean"])].iloc[0]
            dg = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == regime) & (~cond_df["is_clean"])]
            ov = cond_df[(cond_df["model"] == m) & (cond_df["threshold_regime"] == regime)]
            tradeoff_rows.append({
                "model": m,
                "threshold_regime": regime,
                "clean_acc": float(cl["accuracy"]),
                "clean_precision": float(cl["precision"]),
                "clean_recall": float(cl["recall"]),
                "clean_specificity": float(cl["specificity"]),
                "clean_f1": float(cl["f1_score"]),
                "clean_bal_acc": float(cl["balanced_accuracy"]),
                "clean_roc_auc": float(cl["roc_auc"]),
                "clean_pr_auc": float(cl["pr_auc"]),
                "clean_fp": int(cl["fp"]),
                "clean_fn": int(cl["fn"]),
                "deg_mean_acc": float(dg["accuracy"].mean()),
                "deg_mean_precision": float(dg["precision"].mean()),
                "deg_mean_recall": float(dg["recall"].mean()),
                "deg_mean_specificity": float(dg["specificity"].mean()),
                "deg_mean_f1": float(dg["f1_score"].mean()),
                "deg_mean_bal_acc": float(dg["balanced_accuracy"].mean()),
                "deg_mean_roc_auc": float(dg["roc_auc"].mean()),
                "deg_mean_pr_auc": float(dg["pr_auc"].mean()),
                "deg_total_fp": int(dg["fp"].sum()),
                "deg_total_fn": int(dg["fn"].sum()),
                "overall_mean_acc": float(ov["accuracy"].mean()),
                "overall_mean_f1": float(ov["f1_score"].mean()),
                "overall_mean_bal_acc": float(ov["balanced_accuracy"].mean()),
                "clean_minus_deg_recall_gap": float(cl["recall"] - dg["recall"].mean()),
                "clean_minus_deg_spec_gap": float(cl["specificity"] - dg["specificity"].mean()),
            })
    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_df.to_csv(EVAL_DIR / "clean_vs_degraded_tradeoffs.csv", index=False)

    # 5. Per-pair FP / FN hotspot breakdown across all 9 conditions
    fp_fn_rows = []
    for m in TARGET_MODELS:
        for regime in THRESH_REGIMES:
            sub = pair_df[(pair_df["model"] == m) & (pair_df["threshold_regime"] == regime)]
            grp = sub.groupby("pair_id").agg(
                clean_fp=("fp", lambda s: int(s.iloc[0]) if len(s) else 0),
                total_fp=("fp", "sum"),
                total_fn=("fn", "sum"),
                mean_acc=("accuracy", "mean"),
                mean_recall=("recall", "mean"),
                mean_spec=("specificity", "mean"),
            ).reset_index()
            for _, r in grp.iterrows():
                fp_fn_rows.append({"model": m, "threshold_regime": regime, **r.to_dict()})
    pd.DataFrame(fp_fn_rows).to_csv(EVAL_DIR / "per_pair_fp_fn_hotspots.csv", index=False)

    # Save integrity & leakage audit
    audit_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "zero_retraining_confirmed": True,
        "test_labels_used_in_thresholds": False,
        "artifact_sha256": {k: sha256_prefix(p) for k, p in integrity_files.items()},
        "fold_leakage_checks": leakage_folds,
        "frozen_thresholds_used": thresholds,
    }
    with open(EVAL_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as af:
        json.dump(audit_payload, af, indent=2)

    # 6. Plots
    plot_threshold_variation(fold_thr_df, EVAL_DIR / "threshold_variation_across_folds.png")
    plot_recall_tradeoffs(tradeoff_df, EVAL_DIR / "clean_vs_degraded_recall_tradeoff.png")
    plot_fp_fn_breakdown(cond_df, EVAL_DIR / "fp_fn_error_breakdown.png")

    # 7. Markdown Report
    write_markdown_report(fold_thr_df, thr_summary_df, tradeoff_df, cond_df, EVAL_DIR / "threshold_stability_report.md")


def plot_threshold_variation(fold_thr_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300, sharey=True)
    colors = {"improved_ln_fusion": "#1f77b4", "mild_70_30": "#bcbd22", "full_60_40": "#2ca02c"}
    for ax, col, title in [
        (axes[0], "youden_val", "Validation-Selected Youden Threshold (tau_y)"),
        (axes[1], "shrunk_val", "Shrunk Validation Threshold (tau_s = 0.5 + 0.5*(tau_y - 0.5))"),
    ]:
        for m in TARGET_MODELS:
            sub = fold_thr_df[fold_thr_df["model"] == m].sort_values("fold")
            ax.plot(sub["fold"], sub[col], marker="o", linewidth=2.2, label=m, color=colors[m])
        ax.axhline(0.50, color="black", linestyle="--", linewidth=1.0, alpha=0.7, label="fixed_0.50")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xticklabels([f"F{f.fold}\n(Val:{f.val_pair})" for f in APPROVED_FOLDS], fontsize=8.5)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Decision Threshold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_recall_tradeoffs(tradeoff_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    markers = {"fixed_0.50": "s", "youden_val": "^", "shrunk_val": "o"}
    colors = {"improved_ln_fusion": "#1f77b4", "mild_70_30": "#bcbd22", "full_60_40": "#2ca02c"}

    for ax, x_col, y_col, title, xl, yl in [
        (axes[0], "clean_recall", "deg_mean_recall", "Clean vs. Degraded Mean Recall", "Clean Recall (clean_224)", "Degraded Mean Recall (8 conds)"),
        (axes[1], "clean_bal_acc", "deg_mean_bal_acc", "Clean vs. Degraded Mean Balanced Accuracy", "Clean Balanced Accuracy", "Degraded Mean Balanced Accuracy"),
    ]:
        for _, r in tradeoff_df.iterrows():
            m, reg = r["model"], r["threshold_regime"]
            ax.scatter(r[x_col], r[y_col], marker=markers[reg], color=colors[m], s=110, edgecolor="black", linewidth=0.8)
            ax.annotate(f"{m.split('_')[0]}:{reg.split('_')[0]}", (r[x_col], r[y_col]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fp_fn_breakdown(cond_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300, sharey=True)
    x = np.arange(len(EVAL_CONDITIONS))
    w = 0.27
    for ax, reg in zip(axes, THRESH_REGIMES):
        sub = cond_df[cond_df["threshold_regime"] == reg]
        for i, (m, col) in enumerate([("improved_ln_fusion", "#1f77b4"), ("mild_70_30", "#bcbd22"), ("full_60_40", "#2ca02c")]):
            sm = sub[sub["model"] == m]
            fns = [int(sm[sm["condition"] == c]["fn"].iloc[0]) for c in EVAL_CONDITIONS]
            fps = [int(sm[sm["condition"] == c]["fp"].iloc[0]) for c in EVAL_CONDITIONS]
            ax.bar(x + (i - 1) * w, fns, w, color=col, alpha=0.9, label=f"{m} FN" if reg == "fixed_0.50" else "")
            ax.bar(x + (i - 1) * w, fps, w, bottom=fns, color=col, alpha=0.35, hatch="//")
        ax.set_xticks(x)
        ax.set_xticklabels(EVAL_CONDITIONS, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(f"{reg} (Solid=FN, Hatched=FP)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Total Errors out of 640 Frames")
    axes[0].legend(loc="upper left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def write_markdown_report(
    fold_thr_df: pd.DataFrame,
    thr_summary_df: pd.DataFrame,
    tradeoff_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "# Threshold Stability Evaluation Report (Frozen 5-Fold LOPO Models)",
        "",
        "**Evaluated Models:** `improved_ln_fusion`, `mild_70_30`, `full_60_40` (zero retraining, zero test-label peeking)",
        "**Note:** All findings are based on `G = 5` independent video pairs (`df = 4`); no asymptotic statistical significance is claimed.",
        "",
        "## 1. Threshold Variation Across All 5 Folds",
        "",
        "| Model | Regime | Mean | SD | Min | Max | Range |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in thr_summary_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['threshold_regime']}` | {r['mean']:.4f} | {r['std']:.4f} | {r['min']:.4f} | {r['max']:.4f} | {r['range']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Clean vs. Degraded Mean Trade-Offs (N = 640 / condition)",
        "",
        "| Model | Regime | Clean BalAcc | Clean Prec/Rec/Spec | Clean F1 | Clean FP / FN | Deg Mean BalAcc | Deg Mean Rec / Spec | Deg Mean F1 | Deg Total FP / FN |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in tradeoff_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['threshold_regime']}` | {r['clean_bal_acc']:.4f} | "
            f"{r['clean_precision']:.3f}/{r['clean_recall']:.3f}/{r['clean_specificity']:.3f} | {r['clean_f1']:.4f} | "
            f"{int(r['clean_fp'])} / {int(r['clean_fn'])} | {r['deg_mean_bal_acc']:.4f} | "
            f"{r['deg_mean_recall']:.3f} / {r['deg_mean_specificity']:.3f} | {r['deg_mean_f1']:.4f} | "
            f"{int(r['deg_total_fp'])} / {int(r['deg_total_fn'])} |"
        )

    lines.extend([
        "",
        "## 3. All 9 Conditions Breakdown (`fixed_0.50` vs `youden_val` vs `shrunk_val`)",
        "",
        "| Condition | Model | Regime | Prec | Rec | Spec | F1 | BalAcc | ROC-AUC | PR-AUC | FP / FN |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in cond_df.iterrows():
        lines.append(
            f"| `{r['condition']}` | `{r['model']}` | `{r['threshold_regime']}` | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['specificity']:.4f} | {r['f1_score']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {int(r['fp'])} / {int(r['fn'])} |"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_evaluation()
