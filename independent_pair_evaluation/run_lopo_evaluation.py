"""
5-Fold Leave-One-Pair-Out (LOPO) Training, Calibration, Evaluation, and Reporting Runner.

Strictly isolated inside DeepfakeDetection/independent_pair_evaluation/.
Preserves all existing checkpoints, scalers, manifests, and output directories untouched.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torchvision
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ablation_study.dataset import AblationSplitData, FFT_FEATURE_DIM, FUSION_FEATURE_DIM, VIT_FEATURE_DIM
from ablation_study.models import AblationClassifier
from ablation_study.trainer import AblationTrainer
from fusion.dataset import FusionDataSplit
from fusion.model import MultimodalFusionClassifier
from fusion.trainer import FusionTrainer
from independent_pair_evaluation.fold_config import (
    APPROVED_FOLDS,
    FoldSpec,
    audit_fold_schedule_completeness,
    verify_dataframe_fold_leakage,
)
from independent_pair_evaluation.metrics_and_stats import (
    compute_classification_metrics,
    compute_statistical_analysis,
    save_confusion_matrix_artifacts,
    select_youden_threshold,
)

SEED = 42
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 16
MAX_EPOCHS = 50
PATIENCE = 10
DROPOUT = 0.3


def set_reproducibility(seed: int = SEED) -> None:
    """Lock Python, NumPy, and PyTorch CPU seeds before each model run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def verify_scaler_isolation(scaler: StandardScaler, X_train_raw: np.ndarray) -> Dict[str, float]:
    """Verify StandardScaler mean_ and var_ match training split only within fp32 precision."""
    raw_mean = X_train_raw.mean(axis=0)
    raw_var = X_train_raw.var(axis=0)
    max_mean_diff = float(np.max(np.abs(scaler.mean_ - raw_mean)))
    max_var_diff = float(np.max(np.abs(scaler.var_ - raw_var)))
    if max_mean_diff > 1e-4 or max_var_diff > 1e-4:
        raise AssertionError(
            f"Scaler isolation failed: max_mean_diff={max_mean_diff}, max_var_diff={max_var_diff}"
        )
    return {"max_mean_diff": max_mean_diff, "max_var_diff": max_var_diff}


def build_fold_assignments_csv(manifest_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Export per-fold pair and sample count assignment summary."""
    rows = []
    for f in APPROVED_FOLDS:
        for role, pair_list in [
            ("train", list(f.train_pairs)),
            ("val", [f.val_pair]),
            ("test", [f.test_pair]),
        ]:
            sub = manifest_df[manifest_df["pair_id"].isin(pair_list)]
            rows.append({
                "fold": f.fold,
                "split": role,
                "pair_ids": ";".join(pair_list),
                "source_video_ids": ";".join(sorted(sub["source_video_id"].astype(str).unique())),
                "n_pairs": len(pair_list),
                "n_samples": int(len(sub)),
                "n_real": int((sub["true_label"] == 0).sum()),
                "n_deepfake": int((sub["true_label"] == 1).sum()),
            })
    df_assign = pd.DataFrame(rows)
    df_assign.to_csv(out_path, index=False)
    return df_assign


def plot_roc_and_pr_curves(oof_df: pd.DataFrame, out_path: Path) -> None:
    """Plot pooled Out-of-Fold ROC and Precision-Recall curves across all 3 architectures."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = oof_df["true_label"].to_numpy(dtype=int)

    series = [
        ("FFT-only (158-d)", oof_df["fft_prob"].to_numpy(dtype=float), "#1f77b4", "--"),
        ("ViT-only (768-d)", oof_df["vit_prob"].to_numpy(dtype=float), "#ff7f0e", "-."),
        ("FFT + ViT Fusion (926-d)", oof_df["fusion_prob"].to_numpy(dtype=float), "#2ca02c", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    # ROC curve
    ax = axes[0]
    for label, probs, color, ls in series:
        fpr, tpr, _ = roc_curve(y, probs)
        auc = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color, linestyle=ls, linewidth=2.2)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.6, label="Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Pooled OOF ROC Curves (N = 640, 5 Pairs)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9)

    # PR curve
    ax = axes[1]
    for label, probs, color, ls in series:
        prec, rec, _ = precision_recall_curve(y, probs)
        ap = average_precision_score(y, probs)
        ax.plot(rec, prec, label=f"{label} (PR-AUC = {ap:.4f})", color=color, linestyle=ls, linewidth=2.2)
    ax.axhline(0.5, color="k", linestyle=":", alpha=0.6, label="Balanced Baseline (0.5000)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Pooled OOF Precision-Recall Curves (N = 640, 5 Pairs)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_per_pair_comparison(per_pair_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-pair ROC-AUC and Calibrated Accuracy side by side across all 5 test pairs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = sorted(per_pair_df["pair_id"].unique().tolist())
    models = [("fft_only", "FFT-only", "#1f77b4"), ("vit_only", "ViT-only", "#ff7f0e"), ("fusion", "Fusion", "#2ca02c")]

    x = np.arange(len(pairs))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    for ax_idx, (metric_col, thr_type, title, ylabel) in enumerate([
        ("roc_auc", "default_0.5", "Per-Pair ROC-AUC (Threshold-Invariant)", "ROC-AUC"),
        ("accuracy", "calibrated_val", "Per-Pair Accuracy (Validation-Calibrated tau*)", "Accuracy"),
    ]):
        ax = axes[ax_idx]
        for i, (m_key, m_label, color) in enumerate(models):
            sub = per_pair_df[(per_pair_df["model"] == m_key) & (per_pair_df["threshold_type"] == thr_type)]
            vals = [float(sub[sub["pair_id"] == p][metric_col].iloc[0]) for p in pairs]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=m_label, color=color, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, fontsize=9)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Held-Out Independent Video Pair")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("5-Fold LOPO Generalization Across Independent FaceForensics++ c23 Pairs",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def run_lopo_experiment() -> None:
    """Execute complete 5-fold LOPO training, calibration, evaluation, and reporting."""
    root_logger = logging.getLogger("LOPORunner")
    root_logger.setLevel(logging.INFO)
    if not root_logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        root_logger.addHandler(h)

    manifest_csv = EVAL_DIR / "frame_manifest.csv"
    audit_json = EVAL_DIR / "extraction_audit.json"
    matrix_npz = EVAL_DIR / "features" / "feature_matrix.npz"

    if not manifest_csv.exists() or not matrix_npz.exists():
        raise FileNotFoundError("Missing frame_manifest.csv or feature_matrix.npz. Run extract_frames_and_features.py first.")

    # 1. Audit fold schedule completeness
    schedule_audit = audit_fold_schedule_completeness(APPROVED_FOLDS)
    manifest_df = pd.read_csv(manifest_csv)
    with open(audit_json, "r", encoding="utf-8") as f:
        extraction_audit = json.load(f)

    with np.load(matrix_npz, allow_pickle=False) as data:
        X_all = data["X"].astype(np.float32)
        y_all = data["y"].astype(np.int64)
        stems_all = data["stems"].astype(str)
        pairs_all = data["pair_ids"].astype(str)
        videos_all = data["source_video_ids"].astype(str)

    # Assert exact alignment between manifest_df and feature_matrix.npz
    if not np.array_equal(manifest_df["stem"].astype(str).to_numpy(), stems_all):
        raise AssertionError("Row mismatch between frame_manifest.csv and feature_matrix.npz!")
    if not np.array_equal(manifest_df["true_label"].to_numpy(dtype=np.int64), y_all):
        raise AssertionError("Label mismatch between frame_manifest.csv and feature_matrix.npz!")

    build_fold_assignments_csv(manifest_df, EVAL_DIR / "fold_assignments.csv")

    leakage_audit: Dict = {
        "schedule_completeness": schedule_audit,
        "folds": {},
        "all_folds_leak_free": True,
    }

    fold_metrics_rows: List[Dict] = []
    oof_chunks: List[pd.DataFrame] = []

    folds_root = EVAL_DIR / "folds"
    folds_root.mkdir(parents=True, exist_ok=True)

    for fold_spec in APPROVED_FOLDS:
        fold_dir = folds_root / f"fold_{fold_spec.fold}"
        ckpt_dir = fold_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Configure per-fold logger
        fold_log_path = fold_dir / "fold.log"
        fold_logger = logging.getLogger(f"LOPO_Fold_{fold_spec.fold}")
        fold_logger.setLevel(logging.INFO)
        fold_logger.handlers.clear()
        fh = logging.FileHandler(fold_log_path, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        fold_logger.addHandler(fh)
        fold_logger.propagate = True

        fold_logger.info("=" * 72)
        fold_logger.info(
            "FOLD %d START | Train=%s | Val=%s | Test=%s",
            fold_spec.fold, fold_spec.train_pairs, fold_spec.val_pair, fold_spec.test_pair,
        )

        # 2. Verify pair/source-video leakage BEFORE training this fold
        fold_leak = verify_dataframe_fold_leakage(manifest_df, fold_spec)
        fold_leak["scaler_isolation"] = {}
        fold_logger.info("Leakage audit PASSED for Fold %d: %s", fold_spec.fold, fold_leak["sample_counts"])

        train_mask = np.isin(pairs_all, fold_spec.train_pairs)
        val_mask = (pairs_all == fold_spec.val_pair)
        test_mask = (pairs_all == fold_spec.test_pair)

        y_train = y_all[train_mask]
        y_val = y_all[val_mask]
        y_test = y_all[test_mask]

        fold_histories: Dict = {}
        fold_model_summary: Dict = {}
        val_probs_by_model: Dict[str, np.ndarray] = {}
        test_probs_by_model: Dict[str, np.ndarray] = {}
        tau_val_by_model: Dict[str, Tuple[float, float, float, float]] = {}

        model_specs = [
            ("fft_only", slice(0, FFT_FEATURE_DIM), FFT_FEATURE_DIM, (128, 64)),
            ("vit_only", slice(FFT_FEATURE_DIM, FUSION_FEATURE_DIM), VIT_FEATURE_DIM, (256, 64)),
            ("fusion", slice(0, FUSION_FEATURE_DIM), FUSION_FEATURE_DIM, (256, 64)),
        ]

        for model_key, feat_slice, in_dim, hidden_dims in model_specs:
            X_sub = X_all[:, feat_slice]
            X_tr_raw = X_sub[train_mask].copy()
            X_va_raw = X_sub[val_mask].copy()
            X_te_raw = X_sub[test_mask].copy()

            # Fit StandardScaler strictly on Fold train partition only
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
            X_va = scaler.transform(X_va_raw).astype(np.float32)
            X_te = scaler.transform(X_te_raw).astype(np.float32)

            fold_leak["scaler_isolation"][model_key] = verify_scaler_isolation(scaler, X_tr_raw)
            scaler_path = ckpt_dir / f"{model_key}_scaler.pkl"
            with open(scaler_path, "wb") as sf:
                pickle.dump(scaler, sf)

            set_reproducibility(SEED)
            if model_key in ("fft_only", "vit_only"):
                tr_split = AblationSplitData(
                    name="train", X=X_tr_raw, X_scaled=X_tr, y=y_train.astype(int),
                    stems=stems_all[train_mask], pair_ids=pairs_all[train_mask],
                )
                va_split = AblationSplitData(
                    name="val", X=X_va_raw, X_scaled=X_va, y=y_val.astype(int),
                    stems=stems_all[val_mask], pair_ids=pairs_all[val_mask],
                )
                model = AblationClassifier(in_features=in_dim, hidden_dims=hidden_dims, dropout=DROPOUT)
                trainer = AblationTrainer(
                    model=model,
                    learning_rate=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY,
                    batch_size=BATCH_SIZE,
                    max_epochs=MAX_EPOCHS,
                    patience=PATIENCE,
                    device="cpu",
                    random_seed=SEED,
                )
                ckpt_path = ckpt_dir / f"{model_key}_checkpoint.pt"
                res = trainer.train(tr_split, va_split, ckpt_path, verbose=False)
                best_epoch = int(res["best_epoch"])
                best_val_meta = res["best_metrics"]
                fold_histories[model_key] = res["history"]

                ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                eval_model = AblationClassifier(in_features=in_dim, hidden_dims=hidden_dims, dropout=DROPOUT)
                eval_model.load_state_dict(ckpt_obj["model_state_dict"])
                eval_model.eval()
            else:
                tr_split = FusionDataSplit(
                    X=X_tr, y=y_train, stems=stems_all[train_mask].tolist(),
                    pair_ids=pairs_all[train_mask].tolist(),
                    source_video_ids=videos_all[train_mask].tolist(),
                    split_name="train",
                )
                va_split = FusionDataSplit(
                    X=X_va, y=y_val, stems=stems_all[val_mask].tolist(),
                    pair_ids=pairs_all[val_mask].tolist(),
                    source_video_ids=videos_all[val_mask].tolist(),
                    split_name="val",
                )
                model = MultimodalFusionClassifier(in_features=in_dim, hidden_dims=hidden_dims, dropout=DROPOUT)
                trainer = FusionTrainer(
                    model=model,
                    learning_rate=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY,
                    batch_size=BATCH_SIZE,
                    max_epochs=MAX_EPOCHS,
                    patience=PATIENCE,
                    device="cpu",
                    random_seed=SEED,
                )
                # FusionTrainer saves best_checkpoint.pt inside checkpoints_dir
                res = trainer.train(tr_split, va_split, ckpt_dir, verbose=False)
                default_saved = ckpt_dir / "best_checkpoint.pt"
                ckpt_path = ckpt_dir / "fusion_checkpoint.pt"
                if default_saved.exists():
                    default_saved.replace(ckpt_path)
                best_epoch = int(res["best_epoch"])
                best_val_meta = res["best_val_metrics"]
                fold_histories[model_key] = res["history"]

                ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                eval_model = MultimodalFusionClassifier(in_features=in_dim, hidden_dims=hidden_dims, dropout=DROPOUT)
                eval_model.load_state_dict(ckpt_obj["model_state_dict"])
                eval_model.eval()

            # Score validation pair (used ONLY for Youden threshold calibration)
            p_val = eval_model.predict_proba(X_va, device="cpu")
            tau_val, j_val, val_sens, val_spec = select_youden_threshold(y_val, p_val)
            tau_val_by_model[model_key] = (tau_val, j_val, val_sens, val_spec)
            val_probs_by_model[model_key] = p_val

            # Score held-out test pair strictly ONCE after freezing checkpoint, scaler, and tau_val
            p_test = eval_model.predict_proba(X_te, device="cpu")
            test_probs_by_model[model_key] = p_test

            # Record val + test metrics at both 0.50 and tau_val
            for eval_split_name, y_s, p_s in [("val", y_val, p_val), ("test", y_test, p_test)]:
                for thr_type, thr_val in [("default_0.5", 0.50), ("calibrated_val", tau_val)]:
                    m = compute_classification_metrics(y_s, p_s, thr_val)
                    row = {
                        "fold": fold_spec.fold,
                        "eval_split": eval_split_name,
                        "pair_id": fold_spec.val_pair if eval_split_name == "val" else fold_spec.test_pair,
                        "model": model_key,
                        "threshold_type": thr_type,
                        "best_epoch": best_epoch,
                        "val_youden_j": float(j_val),
                        **m,
                    }
                    fold_metrics_rows.append(row)

            t_05 = compute_classification_metrics(y_test, p_test, 0.50)
            t_cal = compute_classification_metrics(y_test, p_test, tau_val)
            fold_logger.info(
                "  [%s] best_epoch=%d | Val AUC=%.4f tau*=%.4f (J=%.4f) | "
                "Test@0.50 Acc=%.4f AUC=%.4f | Test@tau* Acc=%.4f F1=%.4f Rec=%.4f Spec=%.4f",
                model_key, best_epoch, best_val_meta.get("val_roc_auc", 0.0), tau_val, j_val,
                t_05["accuracy"], t_05["roc_auc"], t_cal["accuracy"], t_cal["f1_score"],
                t_cal["recall"], t_cal["specificity"],
            )
            fold_model_summary[model_key] = {
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_meta,
                "youden_calibration": {
                    "optimal_threshold": tau_val,
                    "val_youden_j": j_val,
                    "val_sensitivity": val_sens,
                    "val_specificity": val_spec,
                },
                "test_default_0.5": t_05,
                "test_calibrated_val": t_cal,
                "checkpoint_file": str(ckpt_path.relative_to(EVAL_DIR)).replace("\\", "/"),
                "scaler_file": str(scaler_path.relative_to(EVAL_DIR)).replace("\\", "/"),
            }

        leakage_audit["folds"][f"fold_{fold_spec.fold}"] = fold_leak

        with open(fold_dir / "fold_training_history.json", "w", encoding="utf-8") as hf:
            json.dump(fold_histories, hf, indent=2)
        with open(fold_dir / "fold_metrics.json", "w", encoding="utf-8") as mf:
            json.dump(fold_model_summary, mf, indent=2)

        # Build fold test prediction frame
        test_sub = manifest_df[manifest_df["pair_id"] == fold_spec.test_pair].copy().reset_index(drop=True)
        # Ensure exact alignment with test_mask order
        assert np.array_equal(test_sub["stem"].astype(str).to_numpy(), stems_all[test_mask])

        test_sub["fold"] = fold_spec.fold
        for m_key, col_p in [("fft_only", "fft"), ("vit_only", "vit"), ("fusion", "fusion")]:
            probs = test_probs_by_model[m_key]
            tau_v = tau_val_by_model[m_key][0]
            test_sub[f"{col_p}_prob"] = probs
            test_sub[f"{col_p}_tau_val"] = tau_v
            test_sub[f"{col_p}_pred_05"] = (probs >= 0.50).astype(int)
            test_sub[f"{col_p}_pred_val"] = (probs >= tau_v).astype(int)

        test_sub.to_csv(fold_dir / "fold_predictions.csv", index=False)
        oof_chunks.append(test_sub)
        fh.close()
        fold_logger.handlers.clear()

    # Save leakage_audit.json and fold_metrics.csv
    with open(EVAL_DIR / "leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)

    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    fold_metrics_df.to_csv(EVAL_DIR / "fold_metrics.csv", index=False)

    # Save out_of_fold_predictions.csv (all 640 genuine out-of-fold test samples)
    oof_df = pd.concat(oof_chunks, axis=0, ignore_index=True)
    oof_df.to_csv(EVAL_DIR / "out_of_fold_predictions.csv", index=False)

    # Per-pair metrics CSV (since each fold has 1 unique held-out pair)
    per_pair_df = fold_metrics_df[fold_metrics_df["eval_split"] == "test"].copy()
    per_pair_df = per_pair_df.sort_values(["model", "threshold_type", "pair_id"]).reset_index(drop=True)
    # Add mean real/deepfake probability diagnostics per pair
    mean_r_list, mean_f_list = [], []
    for _, row in per_pair_df.iterrows():
        m_prefix = {"fft_only": "fft", "vit_only": "vit", "fusion": "fusion"}[row["model"]]
        sub = oof_df[oof_df["pair_id"] == row["pair_id"]]
        mean_r_list.append(float(sub[sub["true_label"] == 0][f"{m_prefix}_prob"].mean()))
        mean_f_list.append(float(sub[sub["true_label"] == 1][f"{m_prefix}_prob"].mean()))
    per_pair_df["mean_prob_real"] = mean_r_list
    per_pair_df["mean_prob_deepfake"] = mean_f_list
    per_pair_df.to_csv(EVAL_DIR / "per_pair_metrics.csv", index=False)

    # Model Comparison CSV: Pooled OOF (N=640) vs Macro-Averaged Per-Pair (G=5)
    comp_rows: List[Dict] = []
    metric_cols = [
        "accuracy", "precision", "recall", "specificity", "f1_score",
        "balanced_accuracy", "roc_auc", "pr_auc", "fpr", "fnr",
    ]
    y_oof = oof_df["true_label"].to_numpy(dtype=int)

    for model_key, col_p in [("fft_only", "fft"), ("vit_only", "vit"), ("fusion", "fusion")]:
        probs_oof = oof_df[f"{col_p}_prob"].to_numpy(dtype=float)

        # A. Pooled OOF @ 0.50 (micro over all 640 out-of-fold samples)
        m_pool_05 = compute_classification_metrics(y_oof, probs_oof, 0.50)
        comp_rows.append({
            "aggregation": "pooled_oof_N640",
            "model": model_key,
            "threshold_type": "default_0.5",
            "threshold_note": "0.5000",
            **{k: m_pool_05[k] for k in metric_cols},
            "accuracy_std": np.nan, "roc_auc_std": np.nan, "f1_std": np.nan,
            "tp": m_pool_05["tp"], "fp": m_pool_05["fp"], "tn": m_pool_05["tn"], "fn": m_pool_05["fn"],
        })

        # B. Pooled OOF @ fold-specific validation-calibrated thresholds (concatenated fold decisions)
        preds_val_oof = oof_df[f"{col_p}_pred_val"].to_numpy(dtype=int)
        # Reconstruct threshold-applied metrics directly using oof_df binary decisions
        # (Equivalent to passing indicator as score at threshold 0.5 for thresholded metrics, keeping AUC on raw probs)
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
        cm_v = confusion_matrix(y_oof, preds_val_oof, labels=[0, 1])
        tn_v, fp_v, fn_v, tp_v = [int(x) for x in cm_v.ravel()]
        comp_rows.append({
            "aggregation": "pooled_oof_N640",
            "model": model_key,
            "threshold_type": "calibrated_val",
            "threshold_note": "fold_youden_val",
            "accuracy": float(accuracy_score(y_oof, preds_val_oof)),
            "precision": float(precision_score(y_oof, preds_val_oof, zero_division=0)),
            "recall": float(recall_score(y_oof, preds_val_oof, zero_division=0)),
            "specificity": float(tn_v / (tn_v + fp_v)),
            "f1_score": float(f1_score(y_oof, preds_val_oof, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_oof, preds_val_oof)),
            "roc_auc": float(roc_auc_score(y_oof, probs_oof)),
            "pr_auc": float(average_precision_score(y_oof, probs_oof)),
            "fpr": float(fp_v / (fp_v + tn_v)),
            "fnr": float(fn_v / (fn_v + tp_v)),
            "accuracy_std": np.nan, "roc_auc_std": np.nan, "f1_std": np.nan,
            "tp": tp_v, "fp": fp_v, "tn": tn_v, "fn": fn_v,
        })

        # C. Macro-Averaged Per-Pair (G=5 equal-weighted pair average +/- SD)
        for thr_type in ("default_0.5", "calibrated_val"):
            sub = per_pair_df[(per_pair_df["model"] == model_key) & (per_pair_df["threshold_type"] == thr_type)]
            comp_rows.append({
                "aggregation": "macro_per_pair_G5",
                "model": model_key,
                "threshold_type": thr_type,
                "threshold_note": "0.5000" if thr_type == "default_0.5" else "fold_youden_val",
                **{k: float(sub[k].mean()) for k in metric_cols},
                "accuracy_std": float(sub["accuracy"].std(ddof=1)),
                "roc_auc_std": float(sub["roc_auc"].std(ddof=1)),
                "f1_std": float(sub["f1_score"].std(ddof=1)),
                "tp": int(sub["tp"].sum()), "fp": int(sub["fp"].sum()),
                "tn": int(sub["tn"].sum()), "fn": int(sub["fn"].sum()),
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(EVAL_DIR / "model_comparison.csv", index=False)

    # Confusion matrices & visualizations
    save_confusion_matrix_artifacts(oof_df, EVAL_DIR / "confusion_matrices")
    plot_roc_and_pr_curves(oof_df, EVAL_DIR / "figures" / "oof_roc_and_pr_curves.png")
    plot_per_pair_comparison(per_pair_df, EVAL_DIR / "figures" / "per_pair_performance_comparison.png")

    # Statistical analysis
    stats_payload = compute_statistical_analysis(oof_df, per_pair_df, n_bootstraps=10000, seed=SEED)
    stats_payload["software_environment"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "opencv": cv2.__version__,
        "random_seed": SEED,
        "hyperparameters": {
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "dropout": DROPOUT,
            "scheduler": "ReduceLROnPlateau(mode=min, factor=0.5, patience=3)",
        },
    }
    with open(EVAL_DIR / "statistical_analysis.json", "w", encoding="utf-8") as sf:
        json.dump(stats_payload, sf, indent=2)

    # Generate final_evaluation_report.md directly from computed outputs
    write_final_markdown_report(
        extraction_audit=extraction_audit,
        leakage_audit=leakage_audit,
        comp_df=comp_df,
        per_pair_df=per_pair_df,
        fold_metrics_df=fold_metrics_df,
        oof_df=oof_df,
        stats_payload=stats_payload,
        out_path=EVAL_DIR / "final_evaluation_report.md",
    )

    root_logger.info("5-Fold LOPO evaluation complete. Outputs written to: %s", EVAL_DIR)


def write_final_markdown_report(
    extraction_audit: Dict,
    leakage_audit: Dict,
    comp_df: pd.DataFrame,
    per_pair_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    stats_payload: Dict,
    out_path: Path,
) -> None:
    """Write comprehensive final_evaluation_report.md populated strictly from computed results."""
    env = stats_payload["software_environment"]
    pool_stats = stats_payload["pooled_frame_level_bootstrap"]
    pair_stats = stats_payload["pair_cluster_level_analysis"]

    lines = [
        "# Independent 5-Fold Leave-One-Pair-Out (LOPO) Evaluation Report",
        "",
        "**Project:** Deepfake Image and Video Detection Using Fourier Transform and Vision Transformer",
        f"**Execution Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"**Environment:** Python `{env['python']}`, PyTorch `{env['torch']}`, torchvision `{env['torchvision']}`, scikit-learn `{env['scikit_learn']}`, NumPy `{env['numpy']}`, SciPy `{env['scipy']}`, OpenCV `{env['opencv']}`",
        "",
        "---",
        "",
        "## 1. Methodology & Latin-Balanced 5-Fold Split Design",
        "",
        "To eliminate single-pair evaluation bias (`Pair 866_878`, 32 frames) without downloading unverified external data or touching original checkpoints/outputs, this experiment implements a **strict, zero-leakage 5-Fold Leave-One-Pair-Out (LOPO)** design across all 5 genuine FaceForensics++ (`c23`) bidirectional video pairs available on disk.",
        "",
        "| Fold | Train Pairs (3 Pairs, 384 Frames) | Validation Pair (1 Pair, 128 Frames) | Held-Out Test Pair (1 Pair, 128 Frames) | Class Balance (Train / Val / Test) |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ]
    for f in APPROVED_FOLDS:
        lines.append(
            f"| {f.fold} | {', '.join(f.train_pairs)} | `{f.val_pair}` | **`{f.test_pair}`** | 192:192 / 64:64 / 64:64 |"
        )

    lines.extend([
        "",
        "- **Latin Balance:** Every pair appears exactly **3x in Train**, **1x in Validation** (checkpoint selection + Youden's $J$ threshold calibration), and **1x in Held-Out Test**.",
        "- **Zero Leakage:** Pair IDs, source video IDs, atomic subject IDs (`183..878`), and image stems have empty intersections across splits in every fold (`leakage_audit.json`). Independent `StandardScaler`s are fit strictly on training samples per fold (max mean/var deviation verified `< 1e-4`).",
        "- **Model Parity:** FFT-only (`158 -> 128 -> 64 -> 1`), ViT-only (`768 -> 256 -> 64 -> 1`), and Fusion (`926 -> 256 -> 64 -> 1`) trained from scratch (`seed=42`, `AdamW lr=1e-3 wd=1e-4`, `ReduceLROnPlateau`, `batch_size=16`, `max_epochs=50`, early stop `patience=10`, checkpoint selected by minimum `val_loss`).",
        "",
        "---",
        "",
        "## 2. Dataset & Extraction Audit",
        "",
        f"- **Requested:** `{extraction_audit['frames_per_video_requested']}` evenly spaced frames/video (`5%–95%` duration) across `{extraction_audit['total_videos']}` videos (`{extraction_audit['total_requested_frames']}` target frames).",
        f"- **Extracted:** `{extraction_audit['total_extracted_frames']} / {extraction_audit['total_requested_frames']}` (`{extraction_audit['total_failed_frames']}` failed frames; adjacent-offset replacement disabled).",
        "",
        "---",
        "",
        "## 3. Model Comparison: Pooled Out-of-Fold (N=640) vs. Macro Per-Pair (G=5)",
        "",
        "> [!IMPORTANT]",
        "> **Pooled OOF (`pooled_oof_N640`)** concatenates all 640 out-of-fold predictions across the 5 held-out test pairs into one global pool (`threshold = 0.50` or fold-specific `tau*_val`), whereas **Macro Per-Pair (`macro_per_pair_G5`)** averages each of the 5 held-out pairs equally (`Mean +/- SD`). Because all 5 pairs have equal size (128 frames each), accuracy/recall/specificity/FPR/FNR means agree cleanly with pooled values, while Precision, F1, ROC-AUC, and PR-AUC can differ between global pooling (across varying pair calibration scales) and per-pair evaluation.",
        "",
        "| Aggregation | Model | Threshold | Acc | Prec | Rec | Spec | F1 | Bal Acc | ROC-AUC | PR-AUC | FPR | FNR |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for _, r in comp_df.iterrows():
        acc_str = f"{r['accuracy']:.4f}" if pd.isna(r["accuracy_std"]) else f"{r['accuracy']:.4f} +/- {r['accuracy_std']:.4f}"
        auc_str = f"{r['roc_auc']:.4f}" if pd.isna(r["roc_auc_std"]) else f"{r['roc_auc']:.4f} +/- {r['roc_auc_std']:.4f}"
        f1_str = f"{r['f1_score']:.4f}" if pd.isna(r["f1_std"]) else f"{r['f1_score']:.4f} +/- {r['f1_std']:.4f}"
        lines.append(
            f"| {r['aggregation']} | {r['model']} | {r['threshold_type']} | "
            f"{acc_str} | {r['precision']:.4f} | {r['recall']:.4f} | {r['specificity']:.4f} | "
            f"{f1_str} | {r['balanced_accuracy']:.4f} | {auc_str} | {r['pr_auc']:.4f} | "
            f"{r['fpr']:.4f} | {r['fnr']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Per-Pair Generalization Breakdown (G = 5 Held-Out Pairs)",
        "",
        "| Model | Threshold | Fold / Pair | Threshold Used | Acc | Prec | Rec | Spec | F1 | ROC-AUC | PR-AUC | Mean Score (Real / DF) | CM `[TN, FP, FN, TP]` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in per_pair_df.sort_values(["model", "threshold_type", "fold"]).iterrows():
        lines.append(
            f"| {r['model']} | {r['threshold_type']} | F{int(r['fold'])} `{r['pair_id']}` | "
            f"`{r['threshold']:.4f}` | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['specificity']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | "
            f"`{r['mean_prob_real']:.3f} / {r['mean_prob_deepfake']:.3f}` | "
            f"`[{int(r['tn'])}, {int(r['fp'])}, {int(r['fn'])}, {int(r['tp'])}]` |"
        )

    lines.extend([
        "",
        "### Per-Video Failure Diagnosis Within Pairs (`Fusion`, `default_0.5` & `calibrated_val`)",
        "",
        "| Pair | Video ID (`class`) | Samples | Mean Prob | Acc @ 0.50 | Acc @ tau*_val |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for pid in sorted(oof_df["pair_id"].unique()):
        sub_p = oof_df[oof_df["pair_id"] == pid]
        for vid in sorted(sub_p["source_video_id"].astype(str).unique()):
            sv = sub_p[sub_p["source_video_id"].astype(str) == vid]
            cls_name = sv["class_label"].iloc[0]
            acc05 = float((sv["fusion_pred_05"] == sv["true_label"]).mean())
            accval = float((sv["fusion_pred_val"] == sv["true_label"]).mean())
            mp = float(sv["fusion_prob"].mean())
            lines.append(f"| `{pid}` | `{vid}` ({cls_name}) | {len(sv)} | {mp:.4f} | {acc05:.4f} | {accval:.4f} |")

    d_fft = pool_stats["paired_delta_roc_auc"]["fusion_minus_fft"]
    d_vit = pool_stats["paired_delta_roc_auc"]["fusion_minus_vit"]
    dl_fft = pool_stats["delong_paired_test"]["fusion_vs_fft"]
    dl_vit = pool_stats["delong_paired_test"]["fusion_vs_vit"]
    c_fft = pair_stats["paired_t_tests_across_5_pairs"]["roc_auc_fusion_vs_fft"]
    c_vit = pair_stats["paired_t_tests_across_5_pairs"]["roc_auc_fusion_vs_vit"]
    c_acc_fft = pair_stats["paired_t_tests_across_5_pairs"]["acc_cal_fusion_vs_fft"]
    c_acc_vit = pair_stats["paired_t_tests_across_5_pairs"]["acc_cal_fusion_vs_vit"]
    cb_fft = pair_stats["exact_pair_cluster_bootstrap_5pow5"]["delta_roc_auc_fusion_minus_fft"]
    cb_vit = pair_stats["exact_pair_cluster_bootstrap_5pow5"]["delta_roc_auc_fusion_minus_vit"]

    lines.extend([
        "",
        "---",
        "",
        "## 5. Statistical Analysis & Exploratory Limitations",
        "",
        "### A. Pooled Frame-Level Uncertainty (`N = 640`, Anti-Conservative Under Frame Autocorrelation)",
        f"- **Pooled ROC-AUC (`95%` Stratified Bootstrap CI, `B=10,000`):** Fusion = `{pool_stats['roc_auc']['fusion']['observed']:.4f}` `{pool_stats['roc_auc']['fusion']['ci_95']}`, ViT-only = `{pool_stats['roc_auc']['vit_only']['observed']:.4f}` `{pool_stats['roc_auc']['vit_only']['ci_95']}`, FFT-only = `{pool_stats['roc_auc']['fft_only']['observed']:.4f}` `{pool_stats['roc_auc']['fft_only']['ci_95']}`.",
        f"- **Pooled Paired $\\Delta$ROC-AUC (Fusion - FFT):** `{d_fft['observed']:+.4f}`, 95% Bootstrap CI `{d_fft['ci_95']}`, DeLong `z={dl_fft['z_stat']:.4f}` (`p={dl_fft['p_two_sided']:.4g}`).",
        f"- **Pooled Paired $\\Delta$ROC-AUC (Fusion - ViT):** `{d_vit['observed']:+.4f}`, 95% Bootstrap CI `{d_vit['ci_95']}`, DeLong `z={dl_vit['z_stat']:.4f}` (`p={dl_vit['p_two_sided']:.4g}`).",
        "",
        "### B. Pair-Level Exploratory Analysis (`G = 5` Independent Pairs, `df = 4`)",
        f"- **Per-Pair ROC-AUC Paired $t$-Test:** Fusion - FFT = `{c_fft['mean_diff']:+.4f}` (`t={c_fft['t_stat_df4']:.4f}`, `p={c_fft['p_two_sided']:.4f}`, 95% $t$-CI `{[round(x, 4) for x in c_fft['t_ci_95']]}`); Fusion - ViT = `{c_vit['mean_diff']:+.4f}` (`t={c_vit['t_stat_df4']:.4f}`, `p={c_vit['p_two_sided']:.4f}`, 95% $t$-CI `{[round(x, 4) for x in c_vit['t_ci_95']]}`).",
        f"- **Per-Pair Calibrated Accuracy Paired $t$-Test:** Fusion - FFT = `{c_acc_fft['mean_diff']:+.4f}` (`t={c_acc_fft['t_stat_df4']:.4f}`, `p={c_acc_fft['p_two_sided']:.4f}`); Fusion - ViT = `{c_acc_vit['mean_diff']:+.4f}` (`t={c_acc_vit['t_stat_df4']:.4f}`, `p={c_acc_vit['p_two_sided']:.4f}`).",
        f"- **Exact Pair-Cluster Bootstrap (`5^5 = 3,125` resamples):** $\\Delta$ROC-AUC(Fusion - FFT) mean `{cb_fft['mean']:+.4f}`, 95% CI `{[round(x, 4) for x in cb_fft['ci_95']]}` (`prop<=0: {cb_fft['prop_le_zero']:.4f}`); $\\Delta$ROC-AUC(Fusion - ViT) mean `{cb_vit['mean']:+.4f}`, 95% CI `{[round(x, 4) for x in cb_vit['ci_95']]}` (`prop<=0: {cb_vit['prop_le_zero']:.4f}`).",
        "",
        "> [!WARNING]",
        "> **Critical Statistical Caveat:** Although 5-fold LOPO removes single-pair cherry-picking (`G=5` vs `G=1`), **5 independent video pairs remain severely underpowered for asymptotic cluster-level inference** (`df = 4`, only `126` distinct bootstrap multisets vs. `G >= 30–50` recommended). Pair-level confidence intervals and $p$-values must be treated strictly as **exploratory**, not definitive proof of population-level generalization.",
        "",
        "### C. Visual Artifacts",
        "- Confusion Matrices: `confusion_matrices/pooled_confusion_matrices.png`",
        "- ROC & PR Curves: `figures/oof_roc_and_pr_curves.png`",
        "- Per-Pair Generalization Chart: `figures/per_pair_performance_comparison.png`",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_lopo_experiment()
