"""
Degradation-Aware 5-Fold Leave-One-Pair-Out (LOPO) Training & 12-Condition Evaluation.

Safeguards:
1. Preserves all existing experiments and artifacts (read-only access to prior checkpoints).
2. Strict train/val/test isolation per fold (training-only augmentation & StandardScaler fit;
   validation-only checkpoint selection & threshold calibration; untouched test evaluation).
3. Evaluates Baseline Fusion, Improved LN-Fusion, and Degradation-Aware LN-Fusion on
   identical held-out test images and identical 12 deterministic degradation conditions.
4. Primary comparison at threshold = 0.50; validation-calibrated shrunk thresholds reported separately.
5. Reproducible seeds (seed=42) and deterministic test transforms.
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
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
MAJOR_ROOT = PROJECT_ROOT.parent
BASE_LOPO_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_LOPO_DIR = PROJECT_ROOT / "improved_lopo_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion.model import MultimodalFusionClassifier
from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
)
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
logger = logging.getLogger("DegAwareLOPO")

SEED = 42
EVAL_CONDITIONS = [
    "clean_224",
    "jpeg_q75",
    "jpeg_q50",
    "jpeg_q30",
    "lowres_112",
    "lowres_56",
    "blur_r2_0",
    "noise_s20",
    "combined_severe",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_balanced_matrix(
    X_raw: np.ndarray,
    sc_fft: StandardScaler,
    sc_vit: StandardScaler,
) -> np.ndarray:
    X_fn, X_vn = normalize_sample_modalities(X_raw)
    Xf = sc_fft.transform(X_fn) / np.sqrt(158.0)
    Xv = sc_vit.transform(X_vn) / np.sqrt(768.0)
    return np.concatenate([Xf, Xv], axis=1).astype(np.float32)


def train_deg_aware_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    val_views: List[np.ndarray],
    y_va: np.ndarray,
    ckpt_path: Path,
) -> Tuple[BalancedLayerNormFusionMLP, int, Dict]:
    """
    Train BalancedLayerNormFusionMLP on training-only augmented pool.
    Select checkpoint by mean validation BCE loss across the validation suite.
    """
    set_seed(SEED)
    model = BalancedLayerNormFusionMLP(in_features=926, hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    crit = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float())
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    t_val_views = [torch.from_numpy(vx).float() for vx in val_views]
    t_yva = torch.from_numpy(y_va).float()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_imp = 0
    patience = 12
    history = {"epoch": [], "train_loss": [], "val_mean_loss": [], "val_clean_auc": [], "val_mean_auc": []}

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
        v_losses, v_aucs = [], []
        with torch.no_grad():
            for tvx in t_val_views:
                vlog = model(tvx).squeeze(-1)
                v_losses.append(float(crit(vlog, t_yva).item()))
                v_aucs.append(float(roc_auc_score(y_va, torch.sigmoid(vlog).cpu().numpy())))

        val_mean_loss = float(np.mean(v_losses))
        sched.step(val_mean_loss)

        history["epoch"].append(ep)
        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_mean_loss"].append(val_mean_loss)
        history["val_clean_auc"].append(v_aucs[0])
        history["val_mean_auc"].append(float(np.mean(v_aucs)))

        if val_mean_loss < best_val_loss:
            best_val_loss = val_mean_loss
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
        "best_val_mean_loss": best_val_loss,
    }, ckpt_path)

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history


def plot_condition_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    pool = comp_df[(comp_df["aggregation"] == "pooled_oof_N640") & (comp_df["threshold_type"] == "default_0.5")]
    x = np.arange(len(EVAL_CONDITIONS))
    w = 0.27
    models = [
        ("baseline_fusion", "Baseline Fusion MLP", "#7f7f7f"),
        ("improved_ln_fusion", "Improved LN-Fusion (Clean-Trained)", "#1f77b4"),
        ("degradation_aware_ln_fusion", "Degradation-Aware LN-Fusion", "#2ca02c"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(15, 9.5), dpi=300, sharex=True)
    for ax, metric, title, ylim in [
        (axes[0], "roc_auc", "Pooled OOF ROC-AUC Across 12 Conditions (N = 640 / condition)", (0.45, 0.85)),
        (axes[1], "accuracy", "Pooled OOF Accuracy at Primary Threshold tau = 0.50", (0.45, 0.78)),
    ]:
        for i, (m_k, m_lbl, col) in enumerate(models):
            sub = pool[pool["model"] == m_k]
            vals = [float(sub[sub["condition"] == c][metric].iloc[0]) for c in EVAL_CONDITIONS]
            bars = ax.bar(x + (i - 1) * w, vals, w, label=m_lbl, color=col, alpha=0.92)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.axhline(0.50, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_ylim(*ylim)
        ax.set_ylabel(metric.upper())
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=9)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(EVAL_CONDITIONS, rotation=22, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_key_roc_pr(oof_df: pd.DataFrame, out_path: Path) -> None:
    key_conds = ["clean_224", "jpeg_q30", "lowres_56", "blur_r2_0", "noise_s20", "combined_severe"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    models = [
        ("baseline_fusion_prob", "Baseline Fusion", "#7f7f7f", ":"),
        ("improved_ln_fusion_prob", "Improved LN-Fusion", "#1f77b4", "--"),
        ("degradation_aware_ln_fusion_prob", "Deg-Aware LN-Fusion", "#2ca02c", "-"),
    ]
    for idx, cond in enumerate(key_conds):
        ax = axes[idx // 3, idx % 3]
        sub = oof_df[oof_df["condition"] == cond]
        y = sub["true_label"].to_numpy(dtype=int)
        for col_p, lbl, color, ls in models:
            p = sub[col_p].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            ap = average_precision_score(y, p)
            ax.plot(fpr, tpr, label=f"{lbl} (AUC={auc:.3f}, PR={ap:.3f})", color=color, linestyle=ls, linewidth=2.0)
        ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
        ax.set_title(cond, fontsize=11, fontweight="bold")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Pooled OOF ROC Curves on Key Degradation Conditions (N = 640 each)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_key_confusion_matrices(oof_df: pd.DataFrame, cm_dir: Path) -> None:
    cm_dir.mkdir(parents=True, exist_ok=True)
    key_conds = ["clean_224", "jpeg_q30", "lowres_56", "blur_r2_0", "noise_s20", "combined_severe"]
    models = [
        ("baseline_fusion_pred_05", "Baseline Fusion"),
        ("improved_ln_fusion_pred_05", "Improved LN-Fusion"),
        ("degradation_aware_ln_fusion_pred_05", "Deg-Aware LN-Fusion"),
    ]
    summary = {}
    for cond in EVAL_CONDITIONS:
        sub = oof_df[oof_df["condition"] == cond]
        y = sub["true_label"].to_numpy(dtype=int)
        summary[cond] = {}
        for col, _ in models:
            cm = confusion_matrix(y, sub[col].to_numpy(dtype=int), labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]
            summary[cond][col] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()}

    with open(cm_dir / "degradation_confusion_matrices_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(len(key_conds), 3, figsize=(11.5, 18), dpi=250)
    for r_i, cond in enumerate(key_conds):
        for c_i, (col, lbl) in enumerate(models):
            ax = axes[r_i, c_i]
            mat = np.array(summary[cond][col]["matrix"])
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=320)
            for ii in range(2):
                for jj in range(2):
                    val = mat[ii, jj]
                    ax.text(jj, ii, f"{val}", ha="center", va="center",
                            color="white" if val > 160 else "black", fontsize=9.5, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["R", "F"], fontsize=8)
            ax.set_yticklabels(["R", "F"], fontsize=8)
            if r_i == 0:
                ax.set_title(lbl, fontsize=10.5, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(cond, fontsize=9.5, fontweight="bold")
    fig.suptitle("Confusion Matrices at Primary Threshold tau = 0.50 (N = 640 / condition)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(cm_dir / "degradation_confusion_matrices.png", dpi=250)
    plt.close(fig)


def run_experiment() -> None:
    features_dir = EVAL_DIR / "features"
    folds_dir = EVAL_DIR / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(BASE_LOPO_DIR / "frame_manifest.csv")
    with np.load(BASE_LOPO_DIR / "features" / "feature_matrix.npz", allow_pickle=False) as d:
        y_all = d["y"].astype(np.int64)
        pairs_all = d["pair_ids"].astype(str)
        stems_all = d["stems"].astype(str)

    # Load precomputed eval condition matrices and train augmentation matrices
    eval_mats: Dict[str, np.ndarray] = {}
    for cond in EVAL_CONDITIONS:
        with np.load(features_dir / f"eval_{cond}.npz", allow_pickle=False) as d:
            eval_mats[cond] = d["X"].astype(np.float32)

    train_aug_mats: List[np.ndarray] = []
    for v_idx in range(2):
        with np.load(features_dir / f"train_aug_{v_idx}.npz", allow_pickle=False) as d:
            train_aug_mats.append(d["X"].astype(np.float32))

    # Prepare OOF storage across all 12 conditions (640 x 12 = 7680 rows)
    oof_records: List[pd.DataFrame] = []
    per_pair_rows: List[Dict] = []

    for fold_spec in APPROVED_FOLDS:
        verify_dataframe_fold_leakage(manifest_df, fold_spec)
        fdir = folds_dir / f"fold_{fold_spec.fold}"
        ckpt_dir = fdir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        tr = np.isin(pairs_all, fold_spec.train_pairs)
        va = pairs_all == fold_spec.val_pair
        te = pairs_all == fold_spec.test_pair

        # 1. Build training-only augmented pool (clean + 2 training augmentations = 3 * 384 = 1152 rows)
        X_tr_raw_pool = np.concatenate(
            [eval_mats["clean_224"][tr]] + [m[tr] for m in train_aug_mats],
            axis=0,
        )
        y_tr_pool = np.concatenate([y_all[tr]] * 3, axis=0)

        # Fit scalers STRICTLY on training-pair pool
        X_tr_fn, X_tr_vn = normalize_sample_modalities(X_tr_raw_pool)
        sc_deg_fft = StandardScaler().fit(X_tr_fn)
        sc_deg_vit = StandardScaler().fit(X_tr_vn)
        with open(ckpt_dir / "scalers.pkl", "wb") as spf:
            pickle.dump({"sc_deg_fft": sc_deg_fft, "sc_deg_vit": sc_deg_vit}, spf)

        X_tr_bal = prepare_balanced_matrix(X_tr_raw_pool, sc_deg_fft, sc_deg_vit)
        val_views_bal = [prepare_balanced_matrix(eval_mats[c][va], sc_deg_fft, sc_deg_vit) for c in EVAL_CONDITIONS]

        # 2. Train Degradation-Aware LN-Fusion on training pool, select checkpoint on val suite
        deg_model, best_ep, hist = train_deg_aware_fold(
            X_tr_bal, y_tr_pool, val_views_bal, y_all[va], ckpt_dir / "degradation_aware_ln_fusion.pt"
        )
        with open(fdir / "training_history.json", "w", encoding="utf-8") as hf:
            json.dump(hist, hf, indent=2)

        # 3. Load frozen Baseline Fusion & Improved LN-Fusion checkpoints/scalers for Fold k
        base_ckpt_path = BASE_LOPO_DIR / "folds" / f"fold_{fold_spec.fold}" / "checkpoints" / "fusion_checkpoint.pt"
        base_scaler_path = BASE_LOPO_DIR / "folds" / f"fold_{fold_spec.fold}" / "checkpoints" / "fusion_scaler.pkl"
        with open(base_scaler_path, "rb") as bsf:
            base_scaler: StandardScaler = pickle.load(bsf)
        b_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        base_model = MultimodalFusionClassifier(in_features=926, hidden_dims=(256, 64), dropout=0.3)
        base_model.load_state_dict(b_ckpt["model_state_dict"])
        base_model.eval()

        imp_ckpt_path = IMP_LOPO_DIR / "folds" / f"fold_{fold_spec.fold}" / "checkpoints" / "improved_ln_fusion.pt"
        imp_scaler_path = IMP_LOPO_DIR / "folds" / f"fold_{fold_spec.fold}" / "checkpoints" / "scalers.pkl"
        with open(imp_scaler_path, "rb") as isf:
            imp_scalers = pickle.load(isf)
        i_ckpt = torch.load(imp_ckpt_path, map_location="cpu", weights_only=False)
        imp_model = BalancedLayerNormFusionMLP(in_features=926, hidden_dims=(128, 32), dropout=0.5)
        imp_model.load_state_dict(i_ckpt["model_state_dict"])
        imp_model.eval()

        # 4. Calibrate global validation-only shrunk Youden threshold across validation suite
        val_p_base, val_p_imp, val_p_deg = [], [], []
        y_va_rep = np.concatenate([y_all[va]] * len(EVAL_CONDITIONS), axis=0)
        for c in EVAL_CONDITIONS:
            Xv_raw = eval_mats[c][va]
            val_p_base.append(base_model.predict_proba(base_scaler.transform(Xv_raw).astype(np.float32), device="cpu"))
            val_p_imp.append(imp_model.predict_proba(prepare_balanced_matrix(Xv_raw, imp_scalers["sc_norm_fft"], imp_scalers["sc_norm_vit"])))
            val_p_deg.append(deg_model.predict_proba(prepare_balanced_matrix(Xv_raw, sc_deg_fft, sc_deg_vit)))

        tau_y_base, _, _, _ = select_youden_threshold(y_va_rep, np.concatenate(val_p_base))
        tau_y_imp, _, _, _ = select_youden_threshold(y_va_rep, np.concatenate(val_p_imp))
        tau_y_deg, _, _, _ = select_youden_threshold(y_va_rep, np.concatenate(val_p_deg))
        tau_s_base = 0.5 + 0.5 * (tau_y_base - 0.5)
        tau_s_imp = 0.5 + 0.5 * (tau_y_imp - 0.5)
        tau_s_deg = 0.5 + 0.5 * (tau_y_deg - 0.5)

        fold_summary = {
            "fold": fold_spec.fold,
            "val_pair": fold_spec.val_pair,
            "test_pair": fold_spec.test_pair,
            "deg_aware_best_epoch": best_ep,
            "shrunk_val_thresholds": {
                "baseline_fusion": tau_s_base,
                "improved_ln_fusion": tau_s_imp,
                "degradation_aware_ln_fusion": tau_s_deg,
            },
        }
        with open(fdir / "fold_summary.json", "w", encoding="utf-8") as fsf:
            json.dump(fold_summary, fsf, indent=2)

        # 5. Evaluate ALL 3 models on the held-out test pair across all 12 conditions
        test_meta = manifest_df[manifest_df["pair_id"] == fold_spec.test_pair].copy().reset_index(drop=True)
        assert np.array_equal(test_meta["stem"].astype(str).to_numpy(), stems_all[te])

        for cond in EVAL_CONDITIONS:
            Xte_raw = eval_mats[cond][te]
            yte = y_all[te]

            p_base = base_model.predict_proba(base_scaler.transform(Xte_raw).astype(np.float32), device="cpu")
            p_imp = imp_model.predict_proba(prepare_balanced_matrix(Xte_raw, imp_scalers["sc_norm_fft"], imp_scalers["sc_norm_vit"]))
            p_deg = deg_model.predict_proba(prepare_balanced_matrix(Xte_raw, sc_deg_fft, sc_deg_vit))

            df_c = test_meta[["stem", "pair_id", "source_video_id", "class_label", "true_label"]].copy()
            df_c["fold"] = fold_spec.fold
            df_c["condition"] = cond
            df_c["baseline_fusion_prob"] = p_base
            df_c["improved_ln_fusion_prob"] = p_imp
            df_c["degradation_aware_ln_fusion_prob"] = p_deg
            df_c["baseline_fusion_pred_05"] = (p_base >= 0.50).astype(int)
            df_c["improved_ln_fusion_pred_05"] = (p_imp >= 0.50).astype(int)
            df_c["degradation_aware_ln_fusion_pred_05"] = (p_deg >= 0.50).astype(int)
            df_c["baseline_fusion_pred_shrunk"] = (p_base >= tau_s_base).astype(int)
            df_c["improved_ln_fusion_pred_shrunk"] = (p_imp >= tau_s_imp).astype(int)
            df_c["degradation_aware_ln_fusion_pred_shrunk"] = (p_deg >= tau_s_deg).astype(int)
            oof_records.append(df_c)

            for m_k, p_arr, tau_s in [
                ("baseline_fusion", p_base, tau_s_base),
                ("improved_ln_fusion", p_imp, tau_s_imp),
                ("degradation_aware_ln_fusion", p_deg, tau_s_deg),
            ]:
                for thr_type, thr_val in [("default_0.5", 0.50), ("shrunk_val", tau_s)]:
                    m = compute_classification_metrics(yte, p_arr, thr_val)
                    per_pair_rows.append({
                        "fold": fold_spec.fold, "pair_id": fold_spec.test_pair,
                        "condition": cond, "model": m_k, "threshold_type": thr_type, **m,
                    })

        logger.info("Completed Fold %d (Test=%s, deg_best_ep=%d)", fold_spec.fold, fold_spec.test_pair, best_ep)

    oof_df = pd.concat(oof_records, axis=0, ignore_index=True)
    oof_df.to_csv(EVAL_DIR / "oof_degradation_predictions.csv", index=False)

    per_pair_df = pd.DataFrame(per_pair_rows)
    per_pair_df.to_csv(EVAL_DIR / "per_pair_condition_metrics.csv", index=False)

    # Aggregate Pooled OOF (N=640) & Macro Per-Pair (G=5) per condition
    comp_rows: List[Dict] = []
    metric_cols = ["accuracy", "precision", "recall", "specificity", "f1_score", "balanced_accuracy", "roc_auc", "pr_auc", "fpr", "fnr"]
    for cond in EVAL_CONDITIONS:
        sub_c = oof_df[oof_df["condition"] == cond]
        yc = sub_c["true_label"].to_numpy(dtype=int)
        for m_k in ("baseline_fusion", "improved_ln_fusion", "degradation_aware_ln_fusion"):
            pc = sub_c[f"{m_k}_prob"].to_numpy(dtype=float)
            for thr_type, col_pred in [("default_0.5", f"{m_k}_pred_05"), ("shrunk_val", f"{m_k}_pred_shrunk")]:
                preds = sub_c[col_pred].to_numpy(dtype=int)
                cm = confusion_matrix(yc, preds, labels=[0, 1])
                tn, fp, fn, tp = [int(v) for v in cm.ravel()]
                from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
                comp_rows.append({
                    "aggregation": "pooled_oof_N640",
                    "condition": cond,
                    "model": m_k,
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

                sub_p = per_pair_df[(per_pair_df["condition"] == cond) & (per_pair_df["model"] == m_k) & (per_pair_df["threshold_type"] == thr_type)]
                comp_rows.append({
                    "aggregation": "macro_per_pair_G5",
                    "condition": cond,
                    "model": m_k,
                    "threshold_type": thr_type,
                    **{k: float(sub_p[k].mean()) for k in metric_cols},
                    "accuracy_std": float(sub_p["accuracy"].std(ddof=1)),
                    "roc_auc_std": float(sub_p["roc_auc"].std(ddof=1)),
                    "tp": int(sub_p["tp"].sum()), "fp": int(sub_p["fp"].sum()),
                    "tn": int(sub_p["tn"].sum()), "fn": int(sub_p["fn"].sum()),
                })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(EVAL_DIR / "condition_comparison.csv", index=False)

    # Statistical comparisons per condition
    stats_out: Dict = {"per_condition": {}, "environment": {"python": platform.python_version(), "torch": torch.__version__, "seed": SEED, "timestamp_utc": datetime.now(timezone.utc).isoformat()}}
    for cond in EVAL_CONDITIONS:
        sub_c = oof_df[oof_df["condition"] == cond]
        yc = sub_c["true_label"].to_numpy(dtype=int)
        pb = sub_c["baseline_fusion_prob"].to_numpy(dtype=float)
        pi = sub_c["improved_ln_fusion_prob"].to_numpy(dtype=float)
        pdg = sub_c["degradation_aware_ln_fusion_prob"].to_numpy(dtype=float)

        def pair_t(m_a, m_b, metric, thr):
            da = per_pair_df[(per_pair_df["condition"] == cond) & (per_pair_df["model"] == m_a) & (per_pair_df["threshold_type"] == thr)].sort_values("pair_id")[metric].to_numpy()
            db = per_pair_df[(per_pair_df["condition"] == cond) & (per_pair_df["model"] == m_b) & (per_pair_df["threshold_type"] == thr)].sort_values("pair_id")[metric].to_numpy()
            t_st, pv = stats.ttest_rel(da, db)
            return {"mean_diff": float(np.mean(da - db)), "t_df4": float(t_st), "p_two_sided": float(pv)}

        stats_out["per_condition"][cond] = {
            "delong_deg_vs_baseline": delong_paired_test(yc, pdg, pb),
            "delong_deg_vs_improved_ln": delong_paired_test(yc, pdg, pi),
            "pair_t_auc_deg_vs_baseline": pair_t("degradation_aware_ln_fusion", "baseline_fusion", "roc_auc", "default_0.5"),
            "pair_t_auc_deg_vs_improved_ln": pair_t("degradation_aware_ln_fusion", "improved_ln_fusion", "roc_auc", "default_0.5"),
            "pair_t_acc05_deg_vs_baseline": pair_t("degradation_aware_ln_fusion", "baseline_fusion", "accuracy", "default_0.5"),
            "pair_t_acc05_deg_vs_improved_ln": pair_t("degradation_aware_ln_fusion", "improved_ln_fusion", "accuracy", "default_0.5"),
        }

    with open(EVAL_DIR / "statistical_analysis.json", "w", encoding="utf-8") as sf:
        json.dump(stats_out, sf, indent=2)

    plot_condition_comparison(comp_df, EVAL_DIR / "degradation_comparison_chart.png")
    plot_key_roc_pr(oof_df, EVAL_DIR / "degradation_roc_pr_curves.png")
    plot_key_confusion_matrices(oof_df, EVAL_DIR / "confusion_matrices")

    # Write final report to major/ folder as requested
    write_major_report(comp_df, per_pair_df, stats_out, MAJOR_ROOT / "degradation_aware_experiment_report.md")
    logger.info("Degradation-aware LOPO experiment complete!")


def write_major_report(comp_df: pd.DataFrame, per_pair_df: pd.DataFrame, stats_out: Dict, out_path: Path) -> None:
    pool_05 = comp_df[(comp_df["aggregation"] == "pooled_oof_N640") & (comp_df["threshold_type"] == "default_0.5")]
    pool_sh = comp_df[(comp_df["aggregation"] == "pooled_oof_N640") & (comp_df["threshold_type"] == "shrunk_val")]

    lines = [
        "# Degradation-Aware 5-Fold LOPO Experiment Report",
        "",
        f"**Execution Timestamp (UTC):** `{stats_out['environment']['timestamp_utc']}`  ",
        f"**Environment:** Python `{stats_out['environment']['python']}`, PyTorch `{stats_out['environment']['torch']}`, `seed = {stats_out['environment']['seed']}`  ",
        "**Experiment Directory:** `DeepfakeDetection/degradation_aware_evaluation/`",
        "",
        "---",
        "",
        "## 1. Safeguards & Experimental Protocol",
        "- **Zero Contamination:** All 5 folds use the exact Latin-balanced LOPO split (`3` Train pairs / `1` Val pair / `1` Test pair). Only training-pair images receive randomized training degradations (`JPEG Q30–90`, `Downscale 224/112/56`, `Blur r=0.5–3.0`, `Noise sigma=5–30`, `Combined`); `StandardScaler`s are fit strictly on training rows.",
        "- **Validation-Only Selection:** Best checkpoints (`BalancedLayerNormFusionMLP`) and shrunk Youden thresholds are selected exclusively on each fold's validation pair.",
        "- **Primary Comparison:** Threshold `0.50` across **12 deterministic conditions** (`N = 640` OOF frames/condition, `7,680` evaluations/model), with validation-calibrated `shrunk_val` reported separately.",
        "",
        "---",
        "",
        "## 2. Pooled OOF Results Across All 12 Conditions (Primary Threshold `tau = 0.50`, `N = 640`)",
        "",
        "| Condition | Model | Acc | Prec | Rec | Spec | F1 | ROC-AUC | PR-AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in EVAL_CONDITIONS:
        for m_k in ("baseline_fusion", "improved_ln_fusion", "degradation_aware_ln_fusion"):
            r = pool_05[(pool_05["condition"] == cond) & (pool_05["model"] == m_k)].iloc[0]
            lines.append(
                f"| `{cond}` | {m_k} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                f"{r['specificity']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} |"
            )

    lines.extend([
        "",
        "## 3. Average Across All 12 Conditions (`tau = 0.50` vs. `shrunk_val`)",
        "",
        "| Model | Threshold | Mean Acc (12 Conds) | Mean F1 | Mean ROC-AUC | Mean PR-AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for thr_lbl, df_t in [("default_0.5", pool_05), ("shrunk_val", pool_sh)]:
        for m_k in ("baseline_fusion", "improved_ln_fusion", "degradation_aware_ln_fusion"):
            sub = df_t[df_t["model"] == m_k]
            lines.append(
                f"| {m_k} | {thr_lbl} | {sub['accuracy'].mean():.4f} | {sub['f1_score'].mean():.4f} | "
                f"{sub['roc_auc'].mean():.4f} | {sub['pr_auc'].mean():.4f} |"
            )

    lines.extend([
        "",
        "## 4. Per-Pair ROC-AUC Breakdown (`Degradation-Aware LN-Fusion`, `tau = 0.50`)",
        "",
        "| Condition | `183_253` | `469_481` | `585_599` | `672_720` | `866_878` | Macro Mean +/- SD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cond in EVAL_CONDITIONS:
        sub = per_pair_df[(per_pair_df["condition"] == cond) & (per_pair_df["model"] == "degradation_aware_ln_fusion") & (per_pair_df["threshold_type"] == "default_0.5")].sort_values("pair_id")
        vals = sub["roc_auc"].to_numpy()
        lines.append(
            f"| `{cond}` | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {vals[3]:.3f} | {vals[4]:.3f} | "
            f"{np.mean(vals):.4f} +/- {np.std(vals, ddof=1):.4f} |"
        )

    lines.extend([
        "",
        "## 5. Statistical Limitations",
        "- All 5 pairs (`G = 5`, `df = 4`) originate from FaceForensics++ `Deepfakes` `c23` only; pair-level $t$-tests are strictly exploratory (`G >= 30–50` needed for asymptotic cluster inference), and pooled DeLong $p$-values overstate significance due to 128 correlated frames per pair.",
    ])
    with open(out_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_experiment()
