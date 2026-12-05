"""
Clean-Degradation Balanced 5-Fold LOPO Experiment Runner.

Evaluates 6 configurations (3 clean:degraded ratios x 2 augmentation strengths):
  - mild_50_50, mild_60_40, mild_70_30
  - full_50_50, full_60_40, full_70_30
against frozen baselines:
  - baseline_fusion, improved_ln_fusion, degradation_aware_ln_fusion

Strict Safeguards:
- Exact 5-fold LOPO split (APPROVED_FOLDS) & leakage audit per fold.
- Balanced 50:50 Real/Fake and exact 50:50 / 60:40 / 70:30 clean:degraded training pools.
- Training-only StandardScaler fit & isolation verification.
- Validation-only balanced checkpoint selection (0.5*clean + 0.5*mean_degraded loss).
- Fixed threshold 0.50 primary comparison; shrunk_val reported separately.
"""

from __future__ import annotations

import json
import logging
import pickle
import platform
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
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BASE_LOPO_DIR = PROJECT_ROOT / "independent_pair_evaluation"
DEG_LOPO_DIR = PROJECT_ROOT / "degradation_aware_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.run_degradation_aware_lopo import (
    EVAL_CONDITIONS,
    prepare_balanced_matrix,
)
from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
)
from independent_pair_evaluation.run_lopo_evaluation import verify_scaler_isolation
from independent_pair_evaluation.fold_config import (
    APPROVED_FOLDS,
    verify_dataframe_fold_leakage,
)
from independent_pair_evaluation.metrics_and_stats import (
    compute_classification_metrics,
    delong_paired_test,
    select_youden_threshold,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("BalancedLOPO")

SEED = 42
DEGRADED_CONDITIONS = [c for c in EVAL_CONDITIONS if c != "clean_224"]

CONFIG_SPECS = [
    ("mild_50_50", "mild", (1, 1)),
    ("mild_60_40", "mild", (3, 2)),
    ("mild_70_30", "mild", (7, 3)),
    ("full_50_50", "full", (1, 1)),
    ("full_60_40", "full", (3, 2)),
    ("full_70_30", "full", (7, 3)),
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_ratio_training_pool(
    X_clean_tr: np.ndarray,
    aug_views_tr: List[np.ndarray],
    y_tr: np.ndarray,
    ratio_tuple: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Construct an exact balanced Real/Fake training pool with clean:degraded = c_mult:d_mult.
    Uses stratified half-view splits across the 2 augmentation views so both aug views
    contribute equally and Real == Fake exactly.
    """
    c_mult, d_mult = ratio_tuple
    n_base = len(y_tr)  # 384 (192 real, 192 fake)
    real_idx = np.where(y_tr == 0)[0]
    fake_idx = np.where(y_tr == 1)[0]
    assert len(real_idx) == len(fake_idx), "Training fold must be Real/Fake balanced!"

    # Clean block: repeat clean c_mult times
    X_clean_block = np.concatenate([X_clean_tr] * c_mult, axis=0)
    y_clean_block = np.concatenate([y_tr] * c_mult, axis=0)

    # Degraded block: build d_mult * n_base samples equally from aug_views_tr[0] and aug_views_tr[1]
    # Note: for odd d_mult (1 or 3), split indices evenly (half real + half fake from view 0, other half from view 1)
    deg_x_parts, deg_y_parts = [], []
    for rep in range(d_mult):
        if d_mult % 2 == 0:
            v_idx = rep % 2
            deg_x_parts.append(aug_views_tr[v_idx])
            deg_y_parts.append(y_tr)
        else:
            if rep < d_mult - 1:
                v_idx = rep % 2
                deg_x_parts.append(aug_views_tr[v_idx])
                deg_y_parts.append(y_tr)
            else:
                # Split last repetition evenly across view 0 and view 1 while preserving Real/Fake balance
                half_r = len(real_idx) // 2
                half_f = len(fake_idx) // 2
                idx_v0 = np.concatenate([real_idx[:half_r], fake_idx[:half_f]])
                idx_v1 = np.concatenate([real_idx[half_r:], fake_idx[half_f:]])
                deg_x_parts.append(aug_views_tr[0][idx_v0])
                deg_y_parts.append(y_tr[idx_v0])
                deg_x_parts.append(aug_views_tr[1][idx_v1])
                deg_y_parts.append(y_tr[idx_v1])

    X_deg_block = np.concatenate(deg_x_parts, axis=0)
    y_deg_block = np.concatenate(deg_y_parts, axis=0)

    X_pool = np.concatenate([X_clean_block, X_deg_block], axis=0).astype(np.float32)
    y_pool = np.concatenate([y_clean_block, y_deg_block], axis=0).astype(np.int64)

    n_clean = len(y_clean_block)
    n_deg = len(y_deg_block)
    n_tot = len(y_pool)
    n_real = int((y_pool == 0).sum())
    n_fake = int((y_pool == 1).sum())
    assert n_real == n_fake, f"Imbalanced Real/Fake pool: {n_real} vs {n_fake}"
    expected_frac = c_mult / (c_mult + d_mult)
    actual_frac = n_clean / n_tot
    assert abs(actual_frac - expected_frac) < 1e-9, f"Ratio mismatch: {actual_frac} vs {expected_frac}"

    audit = {
        "n_total": int(n_tot),
        "n_clean": int(n_clean),
        "n_degraded": int(n_deg),
        "clean_fraction": float(actual_frac),
        "degraded_fraction": float(n_deg / n_tot),
        "n_real": n_real,
        "n_fake": n_fake,
    }
    return X_pool, y_pool, audit


def train_balanced_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    val_clean: np.ndarray,
    val_degraded_list: List[np.ndarray],
    y_va: np.ndarray,
    ckpt_path: Path,
) -> Tuple[BalancedLayerNormFusionMLP, int, Dict]:
    """
    Train BalancedLayerNormFusionMLP and select checkpoint strictly via:
      val_bal_loss = 0.5 * val_clean_loss + 0.5 * mean(val_degraded_losses)
    """
    set_seed(SEED)
    model = BalancedLayerNormFusionMLP(in_features=926, hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    crit = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float())
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    t_vclean = torch.from_numpy(val_clean).float()
    t_vdeg = [torch.from_numpy(vx).float() for vx in val_degraded_list]
    t_yva = torch.from_numpy(y_va).float()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_imp = 0
    patience = 12
    history = {"epoch": [], "train_loss": [], "val_bal_loss": [], "val_clean_loss": [], "val_deg_loss": []}

    for ep in range(1, 51):
        model.train()
        tr_losses = []
        for bx, by in dl:
            opt.zero_grad()
            loss = crit(model(bx).squeeze(-1), by)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            v_clean_loss = float(crit(model(t_vclean).squeeze(-1), t_yva).item())
            v_deg_losses = [float(crit(model(tv).squeeze(-1), t_yva).item()) for tv in t_vdeg]
            v_deg_mean = float(np.mean(v_deg_losses))
            v_bal_loss = 0.5 * v_clean_loss + 0.5 * v_deg_mean

        sched.step(v_bal_loss)
        history["epoch"].append(ep)
        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_bal_loss"].append(v_bal_loss)
        history["val_clean_loss"].append(v_clean_loss)
        history["val_deg_loss"].append(v_deg_mean)

        if v_bal_loss < best_val_loss:
            best_val_loss = v_bal_loss
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if no_imp >= patience:
            break

    torch.save({
        "epoch": best_epoch,
        "model_state_dict": best_state,
        "in_features": 926,
        "hidden_dims": (128, 32),
        "best_val_bal_loss": best_val_loss,
    }, ckpt_path)

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history


def plot_clean_vs_degraded_tradeoff(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Pareto trade-off between Clean (clean_224) and Degraded Mean (8 corruptions) at tau=0.50."""
    sub = summary_df[(summary_df["aggregation"] == "pooled_oof_N640") & (summary_df["threshold_type"] == "default_0.5")]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)

    markers = {
        "baseline_fusion": ("s", "#7f7f7f", "Baseline Fusion"),
        "improved_ln_fusion": ("D", "#1f77b4", "Improved LN-Fusion (Clean)"),
        "degradation_aware_ln_fusion": ("v", "#d62728", "Deg-Aware LN-Fusion (33:67)"),
        "mild_50_50": ("o", "#ff9896", "Mild 50:50"),
        "mild_60_40": ("o", "#ff7f0e", "Mild 60:40"),
        "mild_70_30": ("o", "#bcbd22", "Mild 70:30"),
        "full_50_50": ("^", "#98df8a", "Full 50:50"),
        "full_60_40": ("^", "#2ca02c", "Full 60:40"),
        "full_70_30": ("^", "#17becf", "Full 70:30"),
    }

    for ax, x_col, y_col, title, xlabel, ylabel in [
        (axes[0], "clean_accuracy", "degraded_mean_accuracy", "Clean vs. Degraded Mean Accuracy (tau = 0.50)", "Clean Accuracy (clean_224)", "Mean Degraded Accuracy (8 conditions)"),
        (axes[1], "clean_roc_auc", "degraded_mean_roc_auc", "Clean vs. Degraded Mean ROC-AUC", "Clean ROC-AUC (clean_224)", "Mean Degraded ROC-AUC (8 conditions)"),
    ]:
        for _, r in sub.iterrows():
            m_k = r["model"]
            mk, col, lbl = markers[m_k]
            ax.scatter(r[x_col], r[y_col], marker=mk, color=col, s=110, edgecolor="black", linewidth=0.8, label=lbl, zorder=3)
            ax.annotate(lbl, (r[x_col], r[y_col]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def run_all() -> None:
    folds_dir = EVAL_DIR / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(BASE_LOPO_DIR / "frame_manifest.csv")
    base_deg_oof = pd.read_csv(DEG_LOPO_DIR / "oof_degradation_predictions.csv")

    with np.load(BASE_LOPO_DIR / "features" / "feature_matrix.npz", allow_pickle=False) as d:
        y_all = d["y"].astype(np.int64)
        pairs_all = d["pair_ids"].astype(str)
        stems_all = d["stems"].astype(str)

    # Load 9 deterministic evaluation views
    eval_mats: Dict[str, np.ndarray] = {}
    for cond in EVAL_CONDITIONS:
        with np.load(DEG_LOPO_DIR / "features" / f"eval_{cond}.npz", allow_pickle=False) as d:
            eval_mats[cond] = d["X"].astype(np.float32)

    # Load training augmentation pools (mild & full)
    aug_pools: Dict[str, List[np.ndarray]] = {"mild": [], "full": []}
    for v_idx in range(2):
        with np.load(EVAL_DIR / "features" / f"train_mild_{v_idx}.npz", allow_pickle=False) as d:
            aug_pools["mild"].append(d["X"].astype(np.float32))
        with np.load(DEG_LOPO_DIR / "features" / f"train_aug_{v_idx}.npz", allow_pickle=False) as d:
            aug_pools["full"].append(d["X"].astype(np.float32))

    # Leakage & sampling audits
    leakage_audit = {"folds": {}}
    sampling_audit = {}
    for fold_spec in APPROVED_FOLDS:
        leakage_audit["folds"][f"fold_{fold_spec.fold}"] = verify_dataframe_fold_leakage(manifest_df, fold_spec)

    all_new_oof: List[pd.DataFrame] = []
    per_pair_rows: List[Dict] = []

    # Pre-populate baseline per-pair metrics from degradation_aware_evaluation/per_pair_condition_metrics.csv
    base_pp_df = pd.read_csv(DEG_LOPO_DIR / "per_pair_condition_metrics.csv")
    for _, r in base_pp_df.iterrows():
        per_pair_rows.append(r.to_dict())

    for cfg_name, strength, ratio_tuple in CONFIG_SPECS:
        logger.info("=== Running Configuration: %s (strength=%s, ratio=%s) ===", cfg_name, strength, ratio_tuple)
        sampling_audit[cfg_name] = {}

        cfg_oof_chunks: List[pd.DataFrame] = []
        for fold_spec in APPROVED_FOLDS:
            fdir = folds_dir / cfg_name / f"fold_{fold_spec.fold}"
            ckpt_dir = fdir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            tr = np.isin(pairs_all, fold_spec.train_pairs)
            va = pairs_all == fold_spec.val_pair
            te = pairs_all == fold_spec.test_pair

            X_pool_raw, y_pool, s_aud = build_ratio_training_pool(
                eval_mats["clean_224"][tr],
                [m[tr] for m in aug_pools[strength]],
                y_all[tr],
                ratio_tuple,
            )
            sampling_audit[cfg_name][f"fold_{fold_spec.fold}"] = s_aud

            # Fit scalers strictly on training pool
            X_fn, X_vn = normalize_sample_modalities(X_pool_raw)
            sc_fft = StandardScaler().fit(X_fn)
            sc_vit = StandardScaler().fit(X_vn)
            verify_scaler_isolation(sc_fft, X_fn)
            verify_scaler_isolation(sc_vit, X_vn)

            with open(ckpt_dir / "scalers.pkl", "wb") as spf:
                pickle.dump({"sc_fft": sc_fft, "sc_vit": sc_vit}, spf)

            X_tr_bal = prepare_balanced_matrix(X_pool_raw, sc_fft, sc_vit)
            val_clean_bal = prepare_balanced_matrix(eval_mats["clean_224"][va], sc_fft, sc_vit)
            val_deg_bal = [prepare_balanced_matrix(eval_mats[c][va], sc_fft, sc_vit) for c in DEGRADED_CONDITIONS]

            model, best_ep, hist = train_balanced_fold(
                X_tr_bal, y_pool, val_clean_bal, val_deg_bal, y_all[va], ckpt_dir / "model.pt"
            )
            with open(fdir / "training_history.json", "w", encoding="utf-8") as hf:
                json.dump(hist, hf, indent=2)

            # Validation-only shrunk threshold across validation suite
            val_probs_all = [model.predict_proba(val_clean_bal)] + [model.predict_proba(vx) for vx in val_deg_bal]
            y_va_rep = np.concatenate([y_all[va]] * len(EVAL_CONDITIONS))
            tau_y, _, _, _ = select_youden_threshold(y_va_rep, np.concatenate(val_probs_all))
            tau_s = 0.50 + 0.50 * (tau_y - 0.50)

            with open(fdir / "fold_summary.json", "w", encoding="utf-8") as fsf:
                json.dump({"fold": fold_spec.fold, "best_epoch": best_ep, "tau_y": tau_y, "tau_s": tau_s}, fsf, indent=2)

            test_meta = manifest_df[manifest_df["pair_id"] == fold_spec.test_pair].copy().reset_index(drop=True)
            assert np.array_equal(test_meta["stem"].astype(str).to_numpy(), stems_all[te])

            for cond in EVAL_CONDITIONS:
                Xte_bal = prepare_balanced_matrix(eval_mats[cond][te], sc_fft, sc_vit)
                yte = y_all[te]
                p_te = model.predict_proba(Xte_bal)

                df_c = test_meta[["stem", "pair_id", "source_video_id", "class_label", "true_label"]].copy()
                df_c["fold"] = fold_spec.fold
                df_c["condition"] = cond
                df_c["model"] = cfg_name
                df_c["prob"] = p_te
                df_c["pred_05"] = (p_te >= 0.50).astype(int)
                df_c["pred_shrunk"] = (p_te >= tau_s).astype(int)
                cfg_oof_chunks.append(df_c)

                for thr_type, thr_val in [("default_0.5", 0.50), ("shrunk_val", tau_s)]:
                    m = compute_classification_metrics(yte, p_te, thr_val)
                    per_pair_rows.append({
                        "fold": fold_spec.fold, "pair_id": fold_spec.test_pair,
                        "condition": cond, "model": cfg_name, "threshold_type": thr_type, **m,
                    })

        all_new_oof.append(pd.concat(cfg_oof_chunks, axis=0, ignore_index=True))

    with open(EVAL_DIR / "leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)
    with open(EVAL_DIR / "sampling_audit.json", "w", encoding="utf-8") as f:
        json.dump(sampling_audit, f, indent=2)

    new_oof_df = pd.concat(all_new_oof, axis=0, ignore_index=True)
    new_oof_df.to_csv(EVAL_DIR / "oof_predictions_all_configs.csv", index=False)

    per_pair_df = pd.DataFrame(per_pair_rows)
    per_pair_df.to_csv(EVAL_DIR / "per_pair_metrics.csv", index=False)

    # Combine condition comparison across 3 frozen baselines + 6 new configs
    base_comp_df = pd.read_csv(DEG_LOPO_DIR / "condition_comparison.csv")
    comp_rows = base_comp_df.to_dict("records")

    metric_cols = ["accuracy", "precision", "recall", "specificity", "f1_score", "balanced_accuracy", "roc_auc", "pr_auc", "fpr", "fnr"]
    for cfg_name, _, _ in CONFIG_SPECS:
        sub_m = new_oof_df[new_oof_df["model"] == cfg_name]
        for cond in EVAL_CONDITIONS:
            sub_c = sub_m[sub_m["condition"] == cond]
            yc = sub_c["true_label"].to_numpy(dtype=int)
            pc = sub_c["prob"].to_numpy(dtype=float)
            for thr_type, col_pred in [("default_0.5", "pred_05"), ("shrunk_val", "pred_shrunk")]:
                preds = sub_c[col_pred].to_numpy(dtype=int)
                cm = confusion_matrix(yc, preds, labels=[0, 1])
                tn, fp, fn, tp = [int(v) for v in cm.ravel()]
                comp_rows.append({
                    "aggregation": "pooled_oof_N640",
                    "condition": cond,
                    "model": cfg_name,
                    "threshold_type": thr_type,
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
                    "accuracy_std": np.nan, "roc_auc_std": np.nan,
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                })

                sub_p = per_pair_df[(per_pair_df["condition"] == cond) & (per_pair_df["model"] == cfg_name) & (per_pair_df["threshold_type"] == thr_type)]
                comp_rows.append({
                    "aggregation": "macro_per_pair_G5",
                    "condition": cond,
                    "model": cfg_name,
                    "threshold_type": thr_type,
                    **{k: float(sub_p[k].mean()) for k in metric_cols},
                    "accuracy_std": float(sub_p["accuracy"].std(ddof=1)),
                    "roc_auc_std": float(sub_p["roc_auc"].std(ddof=1)),
                    "tp": int(sub_p["tp"].sum()), "fp": int(sub_p["fp"].sum()),
                    "tn": int(sub_p["tn"].sum()), "fn": int(sub_p["fn"].sum()),
                })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(EVAL_DIR / "condition_comparison.csv", index=False)

    # Build Clean vs Degraded Mean vs Overall Mean summary CSV
    all_models = [
        "baseline_fusion", "improved_ln_fusion", "degradation_aware_ln_fusion",
        "mild_50_50", "mild_60_40", "mild_70_30", "full_50_50", "full_60_40", "full_70_30",
    ]
    summary_rows = []
    for agg in ("pooled_oof_N640", "macro_per_pair_G5"):
        for thr in ("default_0.5", "shrunk_val"):
            for m_k in all_models:
                sub = comp_df[(comp_df["aggregation"] == agg) & (comp_df["threshold_type"] == thr) & (comp_df["model"] == m_k)]
                cl = sub[sub["condition"] == "clean_224"].iloc[0]
                dg = sub[sub["condition"].isin(DEGRADED_CONDITIONS)]
                summary_rows.append({
                    "aggregation": agg,
                    "threshold_type": thr,
                    "model": m_k,
                    "clean_accuracy": float(cl["accuracy"]),
                    "clean_precision": float(cl["precision"]),
                    "clean_recall": float(cl["recall"]),
                    "clean_specificity": float(cl["specificity"]),
                    "clean_f1": float(cl["f1_score"]),
                    "clean_roc_auc": float(cl["roc_auc"]),
                    "clean_pr_auc": float(cl["pr_auc"]),
                    "degraded_mean_accuracy": float(dg["accuracy"].mean()),
                    "degraded_mean_f1": float(dg["f1_score"].mean()),
                    "degraded_mean_roc_auc": float(dg["roc_auc"].mean()),
                    "degraded_mean_pr_auc": float(dg["pr_auc"].mean()),
                    "overall_mean_accuracy": float(sub["accuracy"].mean()),
                    "overall_mean_f1": float(sub["f1_score"].mean()),
                    "overall_mean_roc_auc": float(sub["roc_auc"].mean()),
                    "overall_mean_pr_auc": float(sub["pr_auc"].mean()),
                })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(EVAL_DIR / "config_summary_clean_vs_degraded.csv", index=False)

    plot_clean_vs_degraded_tradeoff(summary_df, EVAL_DIR / "clean_vs_degraded_tradeoff_plot.png")

    # Statistical comparison vs improved_ln_fusion and degradation_aware_ln_fusion on clean & combined_severe
    stats_out = {"environment": {"python": platform.python_version(), "torch": torch.__version__, "seed": SEED, "timestamp_utc": datetime.now(timezone.utc).isoformat()}, "comparisons": {}}
    for cfg_name, _, _ in CONFIG_SPECS:
        stats_out["comparisons"][cfg_name] = {}
        for cond in ("clean_224", "combined_severe", "jpeg_q30", "lowres_56"):
            b_sub = base_deg_oof[base_deg_oof["condition"] == cond][["stem", "true_label", "improved_ln_fusion_prob", "degradation_aware_ln_fusion_prob"]]
            c_sub = new_oof_df[(new_oof_df["model"] == cfg_name) & (new_oof_df["condition"] == cond)][["stem", "prob"]]
            mg = b_sub.merge(c_sub, on="stem", validate="one_to_one")
            ym = mg["true_label"].to_numpy(dtype=int)
            stats_out["comparisons"][cfg_name][cond] = {
                "delong_vs_improved_ln": delong_paired_test(ym, mg["prob"].to_numpy(), mg["improved_ln_fusion_prob"].to_numpy()),
                "delong_vs_deg_aware": delong_paired_test(ym, mg["prob"].to_numpy(), mg["degradation_aware_ln_fusion_prob"].to_numpy()),
            }

    with open(EVAL_DIR / "statistical_analysis.json", "w", encoding="utf-8") as sf:
        json.dump(stats_out, sf, indent=2)

    # Write final report
    p05 = summary_df[(summary_df["aggregation"] == "pooled_oof_N640") & (summary_df["threshold_type"] == "default_0.5")]
    lines = [
        "# Clean-Degradation Balanced 5-Fold LOPO Report",
        "",
        f"**Execution Timestamp (UTC):** `{stats_out['environment']['timestamp_utc']}`",
        "",
        "## 1. Clean vs. Degraded vs. Overall Summary (`tau = 0.50`, Pooled OOF `N = 640` / condition)",
        "",
        "| Model | Clean Acc | Clean F1 | Clean AUC | Clean PR | Deg Mean Acc | Deg Mean F1 | Deg Mean AUC | Deg Mean PR | Overall Acc | Overall AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in p05.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['clean_accuracy']:.4f} | {r['clean_f1']:.4f} | {r['clean_roc_auc']:.4f} | {r['clean_pr_auc']:.4f} | "
            f"{r['degraded_mean_accuracy']:.4f} | {r['degraded_mean_f1']:.4f} | {r['degraded_mean_roc_auc']:.4f} | {r['degraded_mean_pr_auc']:.4f} | "
            f"{r['overall_mean_accuracy']:.4f} | {r['overall_mean_roc_auc']:.4f} |"
        )
    with open(EVAL_DIR / "clean_degradation_balanced_report.md", "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines) + "\n")

    logger.info("Clean-degradation balanced LOPO evaluation complete!")


if __name__ == "__main__":
    run_all()
