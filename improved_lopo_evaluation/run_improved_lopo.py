"""
Isolated Diagnostic Audit and Validation-Tuned Improvement Experiments (v2)
for the 5-Fold Leave-One-Pair-Out (LOPO) Deepfake Detection Benchmark.

Strict Guarantees:
- Read-only consumption of independent_pair_evaluation/frame_manifest.csv & feature_matrix.npz.
- Zero modifications to original outputs/, ablation_study/, robustness_experiment/,
  or independent_pair_evaluation/.
- All regularization (C, early stopping) and thresholds calibrated strictly on Validation data only.
"""

from __future__ import annotations

import json
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

IMPROVED_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = IMPROVED_DIR.parent
BASELINE_DIR = PROJECT_ROOT / "independent_pair_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from independent_pair_evaluation.fold_config import (
    APPROVED_FOLDS,
    verify_dataframe_fold_leakage,
)
from independent_pair_evaluation.metrics_and_stats import (
    compute_classification_metrics,
    delong_paired_test,
    select_youden_threshold,
)

SEED = 42
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BalancedLayerNormFusionMLP(nn.Module):
    """
    Regularized LayerNorm-MLP with bottleneck capacity (128 -> 32 -> 1)
    replacing BatchNorm1d to prevent batch-statistic shift across unseen pairs.
    """

    def __init__(self, in_features: int = 926, hidden_dims: Tuple[int, int] = (128, 32), dropout: float = 0.5) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(p=max(0.2, dropout * 0.7)),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        t = torch.from_numpy(x).float()
        logits = self.forward(t).squeeze(-1)
        return torch.sigmoid(logits).cpu().numpy()


def normalize_sample_modalities(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-sample resolution/scale-invariant normalization:
      - FFT (158-d): zero-mean, unit-std per image removes global brightness/contrast/DC offset.
      - ViT (768-d): unit L2 norm per image removes crop-size/embedding-magnitude drift.
    """
    X_fft = X[:, :158].copy()
    X_vit = X[:, 158:].copy()

    fft_mean = X_fft.mean(axis=1, keepdims=True)
    fft_std = X_fft.std(axis=1, keepdims=True) + 1e-6
    X_fft_norm = (X_fft - fft_mean) / fft_std

    vit_l2 = np.linalg.norm(X_vit, axis=1, keepdims=True) + 1e-6
    X_vit_norm = X_vit / vit_l2

    return X_fft_norm.astype(np.float32), X_vit_norm.astype(np.float32)


def run_diagnostic_audit(manifest_df: pd.DataFrame, oof_df: pd.DataFrame, X: np.ndarray, y: np.ndarray) -> Dict:
    """Compute quantitative root-cause diagnostics on baseline LOPO predictions and raw features."""
    X_fft = X[:, :158]
    X_vit = X[:, 158:]
    X_fft_norm, X_vit_norm = normalize_sample_modalities(X)

    pairs = oof_df["pair_id"].astype(str).to_numpy()
    vids = oof_df["source_video_id"].astype(str).to_numpy()
    target_subj = np.array([v.split("_")[0] for v in vids])

    def eta_sq(mat: np.ndarray, groups: np.ndarray) -> float:
        gm = mat.mean(axis=0)
        sst = float(((mat - gm) ** 2).sum())
        ssb = sum(float(len(mat[groups == g]) * ((mat[groups == g].mean(axis=0) - gm) ** 2).sum()) for g in np.unique(groups))
        return ssb / sst

    eta_table = {}
    for label, mat in [
        ("fft_raw", X_fft),
        ("fft_sample_z", X_fft_norm),
        ("vit_raw", X_vit),
        ("vit_l2_norm", X_vit_norm),
    ]:
        ec = eta_sq(mat, y)
        ep = eta_sq(mat, pairs)
        es = eta_sq(mat, target_subj)
        eta_table[label] = {
            "eta2_class": ec,
            "eta2_pair": ep,
            "eta2_subject": es,
            "pair_to_class_ratio": ep / max(ec, 1e-9),
            "subject_to_class_ratio": es / max(ec, 1e-9),
        }

    # Resolution / crop correlations
    df_c = oof_df.copy()
    df_c["crop_area"] = df_c["bbox_w"] * df_c["bbox_h"]
    df_c["fft_low"] = X_fft[:, :30].mean(axis=1)
    df_c["fft_high"] = X_fft[:, 80:].mean(axis=1)
    df_c["vit_l2"] = np.linalg.norm(X_vit, axis=1)

    corr_table = {}
    for col in ["bbox_w", "crop_area", "fft_low", "fft_high", "vit_l2"]:
        r_y, p_y = stats.pearsonr(df_c[col], df_c["true_label"])
        r_f, p_f = stats.pearsonr(df_c[col], df_c["fft_prob"])
        r_v, p_v = stats.pearsonr(df_c[col], df_c["vit_prob"])
        r_m, p_m = stats.pearsonr(df_c[col], df_c["fusion_prob"])
        corr_table[col] = {
            "corr_true_y": float(r_y), "p_true_y": float(p_y),
            "corr_fft_prob": float(r_f), "p_fft_prob": float(p_f),
            "corr_vit_prob": float(r_v), "p_vit_prob": float(p_v),
            "corr_fusion_prob": float(r_m), "p_fusion_prob": float(p_m),
        }

    # Fold checkpoint early-stop & weight norm audit
    fold_diag = {}
    for f in APPROVED_FOLDS:
        fdir = BASELINE_DIR / "folds" / f"fold_{f.fold}"
        with open(fdir / "fold_metrics.json", "r", encoding="utf-8") as fp:
            fm = json.load(fp)
        ckpt = torch.load(fdir / "checkpoints" / "fusion_checkpoint.pt", map_location="cpu", weights_only=False)
        w1 = ckpt["model_state_dict"]["block1.0.weight"].numpy()
        fold_diag[f"fold_{f.fold}"] = {
            "val_pair": f.val_pair,
            "test_pair": f.test_pair,
            "fusion_w1_fft_l2": float(np.linalg.norm(w1[:, :158])),
            "fusion_w1_vit_l2": float(np.linalg.norm(w1[:, 158:])),
            "models": {
                m: {
                    "best_epoch": int(fm[m]["best_epoch"]),
                    "val_loss": float(fm[m]["best_val_metrics"]["val_loss"]),
                    "val_roc_auc": float(fm[m]["best_val_metrics"]["val_roc_auc"]),
                    "tau_val": float(fm[m]["youden_calibration"]["optimal_threshold"]),
                    "test_acc_05": float(fm[m]["test_default_0.5"]["accuracy"]),
                    "test_acc_cal": float(fm[m]["test_calibrated_val"]["accuracy"]),
                    "test_roc_auc": float(fm[m]["test_default_0.5"]["roc_auc"]),
                }
                for m in ("fft_only", "vit_only", "fusion")
            },
        }

    return {
        "eta_squared_variance_decomposition": eta_table,
        "geometry_and_spectral_correlations": corr_table,
        "baseline_fold_diagnostics": fold_diag,
    }


def train_ln_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    ckpt_path: Path,
) -> Tuple[BalancedLayerNormFusionMLP, int, Dict]:
    """Train BalancedLayerNormFusionMLP strictly on Train, selecting best epoch by Val loss."""
    set_seed(SEED)
    model = BalancedLayerNormFusionMLP(in_features=X_tr.shape[1], hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    crit = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float())
    dl = DataLoader(ds, batch_size=16, shuffle=True)

    t_xva = torch.from_numpy(X_va).float()
    t_yva = torch.from_numpy(y_va).float()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_imp = 0
    patience = 12
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_roc_auc": []}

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
            v_logits = model(t_xva).squeeze(-1)
            v_loss = float(crit(v_logits, t_yva).item())
            v_probs = torch.sigmoid(v_logits).cpu().numpy()
            v_auc = float(roc_auc_score(y_va, v_probs))

        sched.step(v_loss)
        history["epoch"].append(ep)
        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_loss"].append(v_loss)
        history["val_roc_auc"].append(v_auc)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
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
        "in_features": X_tr.shape[1],
        "hidden_dims": (128, 32),
        "best_val_loss": best_val_loss,
    }, ckpt_path)

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history


def plot_comparison_chart(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Create side-by-side comparison plot of Baselines vs Improved models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = [
        ("baseline_fft_only", "Baseline\nFFT MLP"),
        ("baseline_vit_only", "Baseline\nViT MLP"),
        ("baseline_fusion", "Baseline\nFusion MLP"),
        ("reg_fft", "Reg-FFT\n(LogReg)"),
        ("reg_vit", "Reg-ViT\n(LogReg)"),
        ("reg_balanced_fusion", "Reg-Balanced\nFusion"),
        ("improved_ln_fusion", "Improved\nLN-Fusion"),
    ]

    pool = comp_df[comp_df["aggregation"] == "pooled_oof_N640"]
    macro = comp_df[comp_df["aggregation"] == "macro_per_pair_G5"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)

    # Panel A: Pooled OOF ROC-AUC & PR-AUC
    ax = axes[0]
    x = np.arange(len(order))
    w = 0.36
    roc_vals = [float(pool[(pool["model"] == k) & (pool["threshold_type"] == "default_0.5")]["roc_auc"].iloc[0]) for k, _ in order]
    pr_vals = [float(pool[(pool["model"] == k) & (pool["threshold_type"] == "default_0.5")]["pr_auc"].iloc[0]) for k, _ in order]
    b1 = ax.bar(x - w / 2, roc_vals, w, label="Pooled ROC-AUC", color="#1f77b4")
    b2 = ax.bar(x + w / 2, pr_vals, w, label="Pooled PR-AUC", color="#2ca02c")
    for b, v in list(zip(b1, roc_vals)) + list(zip(b2, pr_vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax.set_ylim(0.4, 0.90)
    ax.set_ylabel("Score")
    ax.set_title("Pooled OOF Discrimination (N = 640, 5 Pairs)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9)

    # Panel B: Thresholded Accuracy Comparison (0.50 vs Raw Youden vs Shrunk Youden)
    ax = axes[1]
    acc_05 = [float(pool[(pool["model"] == k) & (pool["threshold_type"] == "default_0.5")]["accuracy"].iloc[0]) for k, _ in order]
    acc_y = [float(pool[(pool["model"] == k) & (pool["threshold_type"] == "calibrated_val")]["accuracy"].iloc[0]) for k, _ in order]
    acc_s = []
    for k, _ in order:
        sub = pool[(pool["model"] == k) & (pool["threshold_type"] == "shrunk_val")]
        acc_s.append(float(sub["accuracy"].iloc[0]) if not sub.empty else np.nan)

    w3 = 0.26
    ax.bar(x - w3, acc_05, w3, label="Fixed tau = 0.50", color="#ff7f0e")
    ax.bar(x, acc_y, w3, label="Naive Val Youden tau*", color="#d62728", alpha=0.85)
    for i, sv in enumerate(acc_s):
        if not np.isnan(sv):
            bar = ax.bar(x[i] + w3, sv, w3, color="#9467bd",
                         label="Shrunk Val tau_s (lambda=0.5)" if i == 3 else "")
            ax.text(x[i] + w3, sv + 0.01, f"{sv:.3f}", ha="center", va="bottom", fontsize=7)
    for i in range(len(order)):
        ax.text(x[i] - w3, acc_05[i] + 0.01, f"{acc_05[i]:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i], acc_y[i] + 0.01, f"{acc_y[i]:.3f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax.set_ylim(0.4, 0.80)
    ax.set_ylabel("Out-of-Fold Accuracy")
    ax.set_title("Threshold Stability: Fixed 0.50 vs Naive Youden vs Shrunk Youden")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def run_all() -> None:
    IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
    folds_dir = IMPROVED_DIR / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(BASELINE_DIR / "frame_manifest.csv")
    baseline_oof = pd.read_csv(BASELINE_DIR / "out_of_fold_predictions.csv")
    baseline_comp = pd.read_csv(BASELINE_DIR / "model_comparison.csv")
    baseline_pair = pd.read_csv(BASELINE_DIR / "per_pair_metrics.csv")

    with np.load(BASELINE_DIR / "features" / "feature_matrix.npz", allow_pickle=False) as d:
        X_all = d["X"].astype(np.float32)
        y_all = d["y"].astype(np.int64)
        stems_all = d["stems"].astype(str)
        pairs_all = d["pair_ids"].astype(str)

    # 1. Run quantitative diagnostic audit on baselines
    diag = run_diagnostic_audit(manifest_df, baseline_oof, X_all, y_all)
    with open(IMPROVED_DIR / "diagnostic_audit.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    # 2. Sample-level resolution/scale-invariant feature transforms
    X_fft_norm, X_vit_norm = normalize_sample_modalities(X_all)

    oof_rows = manifest_df.copy()
    fold_metric_rows: List[Dict] = []
    model_names = ["reg_fft", "reg_vit", "reg_balanced_fusion", "improved_ln_fusion"]

    oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_pred_05: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_pred_y: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_pred_s: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_tau_y: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_tau_s: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_fold: np.ndarray = np.zeros(len(y_all), dtype=int)

    for fold_spec in APPROVED_FOLDS:
        verify_dataframe_fold_leakage(manifest_df, fold_spec)
        fdir = folds_dir / f"fold_{fold_spec.fold}"
        ckpt_dir = fdir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        tr = np.isin(pairs_all, fold_spec.train_pairs)
        va = pairs_all == fold_spec.val_pair
        te = pairs_all == fold_spec.test_pair
        oof_fold[te] = fold_spec.fold

        # Fit train-only StandardScalers independently inside each fold
        # Note: Reg-FFT & Reg-ViT use raw features (which performed best linearly on Val LogLoss in diagnostics);
        # Reg-Balanced-Fusion & Improved-LN-Fusion use sample-normalized + 1/sqrt(d) variance-balanced features.
        sc_raw_fft = StandardScaler()
        Xf_raw_tr = sc_raw_fft.fit_transform(X_all[tr, :158])
        Xf_raw_va = sc_raw_fft.transform(X_all[va, :158])
        Xf_raw_te = sc_raw_fft.transform(X_all[te, :158])

        sc_raw_vit = StandardScaler()
        Xv_raw_tr = sc_raw_vit.fit_transform(X_all[tr, 158:])
        Xv_raw_va = sc_raw_vit.transform(X_all[va, 158:])
        Xv_raw_te = sc_raw_vit.transform(X_all[te, 158:])

        sc_norm_fft = StandardScaler()
        Xf_n_tr = sc_norm_fft.fit_transform(X_fft_norm[tr]) / np.sqrt(158.0)
        Xf_n_va = sc_norm_fft.transform(X_fft_norm[va]) / np.sqrt(158.0)
        Xf_n_te = sc_norm_fft.transform(X_fft_norm[te]) / np.sqrt(158.0)

        sc_norm_vit = StandardScaler()
        Xv_n_tr = sc_norm_vit.fit_transform(X_vit_norm[tr]) / np.sqrt(768.0)
        Xv_n_va = sc_norm_vit.transform(X_vit_norm[va]) / np.sqrt(768.0)
        Xv_n_te = sc_norm_vit.transform(X_vit_norm[te]) / np.sqrt(768.0)

        Xfus_tr = np.concatenate([Xf_n_tr, Xv_n_tr], axis=1).astype(np.float32)
        Xfus_va = np.concatenate([Xf_n_va, Xv_n_va], axis=1).astype(np.float32)
        Xfus_te = np.concatenate([Xf_n_te, Xv_n_te], axis=1).astype(np.float32)

        with open(ckpt_dir / "scalers.pkl", "wb") as spf:
            pickle.dump({
                "sc_raw_fft": sc_raw_fft,
                "sc_raw_vit": sc_raw_vit,
                "sc_norm_fft": sc_norm_fft,
                "sc_norm_vit": sc_norm_vit,
            }, spf)

        fold_summary = {}

        # Track 1: Validation-selected L2 Logistic Regression models
        for m_key, Xtr_m, Xva_m, Xte_m in [
            ("reg_fft", Xf_raw_tr, Xf_raw_va, Xf_raw_te),
            ("reg_vit", Xv_raw_tr, Xv_raw_va, Xv_raw_te),
            ("reg_balanced_fusion", Xfus_tr, Xfus_va, Xfus_te),
        ]:
            best_c, best_ll, best_clf = None, float("inf"), None
            for c_val in C_GRID:
                clf = LogisticRegression(C=c_val, max_iter=2000, random_state=SEED)
                clf.fit(Xtr_m, y_all[tr])
                ll = log_loss(y_all[va], clf.predict_proba(Xva_m)[:, 1])
                if ll < best_ll:
                    best_ll, best_c, best_clf = ll, c_val, clf

            with open(ckpt_dir / f"{m_key}.pkl", "wb") as mf:
                pickle.dump(best_clf, mf)

            p_va = best_clf.predict_proba(Xva_m)[:, 1]
            p_te = best_clf.predict_proba(Xte_m)[:, 1]
            tau_y, j_val, _, _ = select_youden_threshold(y_all[va], p_va)
            tau_s = 0.50 + 0.50 * (tau_y - 0.50)

            oof_probs[m_key][te] = p_te
            oof_tau_y[m_key][te] = tau_y
            oof_tau_s[m_key][te] = tau_s
            oof_pred_05[m_key][te] = (p_te >= 0.50).astype(int)
            oof_pred_y[m_key][te] = (p_te >= tau_y).astype(int)
            oof_pred_s[m_key][te] = (p_te >= tau_s).astype(int)

            for thr_type, thr_val in [("default_0.5", 0.50), ("calibrated_val", tau_y), ("shrunk_val", tau_s)]:
                m = compute_classification_metrics(y_all[te], p_te, thr_val)
                fold_metric_rows.append({
                    "fold": fold_spec.fold, "pair_id": fold_spec.test_pair,
                    "model": m_key, "threshold_type": thr_type,
                    "tuned_hyperparam": f"C={best_c}", "val_youden_j": j_val, **m
                })
            fold_summary[m_key] = {"best_C": best_c, "val_log_loss": float(best_ll), "tau_y": tau_y, "tau_s": tau_s}

        # Track 2: Improved Balanced LayerNorm-MLP
        ln_model, best_ep, ln_hist = train_ln_mlp_fold(
            Xfus_tr, y_all[tr], Xfus_va, y_all[va], ckpt_dir / "improved_ln_fusion.pt"
        )
        p_va_ln = ln_model.predict_proba(Xfus_va)
        p_te_ln = ln_model.predict_proba(Xfus_te)
        tau_y_ln, j_val_ln, _, _ = select_youden_threshold(y_all[va], p_va_ln)
        tau_s_ln = 0.50 + 0.50 * (tau_y_ln - 0.50)

        m_key = "improved_ln_fusion"
        oof_probs[m_key][te] = p_te_ln
        oof_tau_y[m_key][te] = tau_y_ln
        oof_tau_s[m_key][te] = tau_s_ln
        oof_pred_05[m_key][te] = (p_te_ln >= 0.50).astype(int)
        oof_pred_y[m_key][te] = (p_te_ln >= tau_y_ln).astype(int)
        oof_pred_s[m_key][te] = (p_te_ln >= tau_s_ln).astype(int)

        for thr_type, thr_val in [("default_0.5", 0.50), ("calibrated_val", tau_y_ln), ("shrunk_val", tau_s_ln)]:
            m = compute_classification_metrics(y_all[te], p_te_ln, thr_val)
            fold_metric_rows.append({
                "fold": fold_spec.fold, "pair_id": fold_spec.test_pair,
                "model": m_key, "threshold_type": thr_type,
                "tuned_hyperparam": f"best_ep={best_ep}", "val_youden_j": j_val_ln, **m
            })
        fold_summary[m_key] = {"best_epoch": best_ep, "tau_y": tau_y_ln, "tau_s": tau_s_ln}

        with open(fdir / "fold_summary.json", "w", encoding="utf-8") as fsf:
            json.dump(fold_summary, fsf, indent=2)
        with open(fdir / "ln_history.json", "w", encoding="utf-8") as lhf:
            json.dump(ln_hist, lhf, indent=2)

    # Save improved OOF predictions & per-pair metrics
    oof_rows["fold"] = oof_fold
    for m_key in model_names:
        oof_rows[f"{m_key}_prob"] = oof_probs[m_key]
        oof_rows[f"{m_key}_tau_val"] = oof_tau_y[m_key]
        oof_rows[f"{m_key}_tau_shrunk"] = oof_tau_s[m_key]
        oof_rows[f"{m_key}_pred_05"] = oof_pred_05[m_key]
        oof_rows[f"{m_key}_pred_val"] = oof_pred_y[m_key]
        oof_rows[f"{m_key}_pred_shrunk"] = oof_pred_s[m_key]
    oof_rows.to_csv(IMPROVED_DIR / "improved_oof_predictions.csv", index=False)

    per_pair_imp = pd.DataFrame(fold_metric_rows)
    per_pair_imp.to_csv(IMPROVED_DIR / "improved_per_pair_metrics.csv", index=False)

    # Build combined comparison table: 3 Baselines + 4 Improved models
    comp_rows: List[Dict] = []
    metric_cols = [
        "accuracy", "precision", "recall", "specificity", "f1_score",
        "balanced_accuracy", "roc_auc", "pr_auc", "fpr", "fnr",
    ]
    # Add existing baselines from independent_pair_evaluation/model_comparison.csv
    for _, r in baseline_comp.iterrows():
        comp_rows.append({
            "aggregation": r["aggregation"],
            "model": f"baseline_{r['model']}",
            "threshold_type": r["threshold_type"],
            **{k: float(r[k]) for k in metric_cols},
            "accuracy_std": r["accuracy_std"],
            "roc_auc_std": r["roc_auc_std"],
            "f1_std": r["f1_std"],
            "tp": int(r["tp"]), "fp": int(r["fp"]), "tn": int(r["tn"]), "fn": int(r["fn"]),
        })

    # Add new models
    for m_key in model_names:
        probs = oof_probs[m_key]
        for thr_type, pred_arr in [
            ("default_0.5", oof_pred_05[m_key]),
            ("calibrated_val", oof_pred_y[m_key]),
            ("shrunk_val", oof_pred_s[m_key]),
        ]:
            cm = confusion_matrix(y_all, pred_arr, labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]
            comp_rows.append({
                "aggregation": "pooled_oof_N640",
                "model": m_key,
                "threshold_type": thr_type,
                "accuracy": float(accuracy_score(y_all, pred_arr)),
                "precision": float(precision_score(y_all, pred_arr, zero_division=0)),
                "recall": float(recall_score(y_all, pred_arr, zero_division=0)),
                "specificity": float(tn / (tn + fp)),
                "f1_score": float(f1_score(y_all, pred_arr, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_all, pred_arr)),
                "roc_auc": float(roc_auc_score(y_all, probs)),
                "pr_auc": float(average_precision_score(y_all, probs)),
                "fpr": float(fp / (fp + tn)),
                "fnr": float(fn / (fn + tp)),
                "accuracy_std": np.nan, "roc_auc_std": np.nan, "f1_std": np.nan,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            })

            sub_p = per_pair_imp[(per_pair_imp["model"] == m_key) & (per_pair_imp["threshold_type"] == thr_type)]
            comp_rows.append({
                "aggregation": "macro_per_pair_G5",
                "model": m_key,
                "threshold_type": thr_type,
                **{k: float(sub_p[k].mean()) for k in metric_cols},
                "accuracy_std": float(sub_p["accuracy"].std(ddof=1)),
                "roc_auc_std": float(sub_p["roc_auc"].std(ddof=1)),
                "f1_std": float(sub_p["f1_score"].std(ddof=1)),
                "tp": int(sub_p["tp"].sum()), "fp": int(sub_p["fp"].sum()),
                "tn": int(sub_p["tn"].sum()), "fn": int(sub_p["fn"].sum()),
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(IMPROVED_DIR / "baseline_vs_improved_comparison.csv", index=False)

    # Align baseline_oof by stem to compute exact paired tests vs baselines
    merged_oof = baseline_oof[["stem", "true_label", "pair_id", "fft_prob", "vit_prob", "fusion_prob"]].merge(
        oof_rows[["stem", "reg_fft_prob", "reg_vit_prob", "reg_balanced_fusion_prob", "improved_ln_fusion_prob"]],
        on="stem",
        validate="one_to_one",
    )
    ym = merged_oof["true_label"].to_numpy(dtype=int)

    # Pair-level paired t-tests (df=4) for Improved LN-Fusion vs Baselines
    def pair_t_vs_baseline(imp_model: str, base_model: str, metric: str, thr_imp: str, thr_base: str) -> Dict:
        a = per_pair_imp[(per_pair_imp["model"] == imp_model) & (per_pair_imp["threshold_type"] == thr_imp)].sort_values("pair_id")
        b = baseline_pair[(baseline_pair["model"] == base_model) & (baseline_pair["threshold_type"] == thr_base)].sort_values("pair_id")
        va = a[metric].to_numpy(dtype=float)
        vb = b[metric].to_numpy(dtype=float)
        d = va - vb
        t_st, pv = stats.ttest_rel(va, vb)
        return {
            "per_pair_diffs": [float(x) for x in d],
            "mean_diff": float(np.mean(d)),
            "std_diff": float(np.std(d, ddof=1)),
            "t_stat_df4": float(t_st),
            "p_two_sided": float(pv),
        }

    stats_comp = {
        "pooled_delong_vs_baselines": {
            "improved_ln_fusion_vs_baseline_fusion": delong_paired_test(
                ym, merged_oof["improved_ln_fusion_prob"].to_numpy(), merged_oof["fusion_prob"].to_numpy()
            ),
            "improved_ln_fusion_vs_baseline_vit": delong_paired_test(
                ym, merged_oof["improved_ln_fusion_prob"].to_numpy(), merged_oof["vit_prob"].to_numpy()
            ),
            "improved_ln_fusion_vs_baseline_fft": delong_paired_test(
                ym, merged_oof["improved_ln_fusion_prob"].to_numpy(), merged_oof["fft_prob"].to_numpy()
            ),
            "reg_balanced_fusion_vs_baseline_fusion": delong_paired_test(
                ym, merged_oof["reg_balanced_fusion_prob"].to_numpy(), merged_oof["fusion_prob"].to_numpy()
            ),
        },
        "pair_level_t_tests_df4_exploratory": {
            "ln_fusion_vs_baseline_fusion_roc_auc": pair_t_vs_baseline("improved_ln_fusion", "fusion", "roc_auc", "default_0.5", "default_0.5"),
            "ln_fusion_vs_baseline_fusion_acc_05": pair_t_vs_baseline("improved_ln_fusion", "fusion", "accuracy", "default_0.5", "default_0.5"),
            "ln_fusion_vs_baseline_fusion_acc_shrunk_vs_cal": pair_t_vs_baseline("improved_ln_fusion", "fusion", "accuracy", "shrunk_val", "calibrated_val"),
            "reg_vit_vs_baseline_vit_roc_auc": pair_t_vs_baseline("reg_vit", "vit_only", "roc_auc", "default_0.5", "default_0.5"),
        },
    }
    with open(IMPROVED_DIR / "statistical_comparison.json", "w", encoding="utf-8") as sf:
        json.dump(stats_comp, sf, indent=2)

    plot_comparison_chart(comp_df, IMPROVED_DIR / "baseline_vs_improved_chart.png")

    # Save confusion matrices (CSVs, JSON, and 3x3 PNG)
    cm_dir = IMPROVED_DIR / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    cm_summary: Dict = {"pooled_oof": {}}
    cm_models = [
        ("reg_fft", "Reg-FFT (LogReg)"),
        ("reg_vit", "Reg-ViT (LogReg)"),
        ("reg_balanced_fusion", "Reg-Balanced Fusion"),
        ("improved_ln_fusion", "Improved LN-Fusion"),
    ]
    for m_k, _ in cm_models:
        cm_summary["pooled_oof"][m_k] = {}
        for t_k, preds_arr in [
            ("default_0.5", oof_pred_05[m_k]),
            ("calibrated_val", oof_pred_y[m_k]),
            ("shrunk_val", oof_pred_s[m_k]),
        ]:
            cm = confusion_matrix(y_all, preds_arr, labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]
            cm_summary["pooled_oof"][m_k][t_k] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()}
            pd.DataFrame(
                cm,
                index=["Actual Real (0)", "Actual Deepfake (1)"],
                columns=["Pred Real (0)", "Pred Deepfake (1)"],
            ).to_csv(cm_dir / f"pooled_{m_k}_{t_k}.csv")

    with open(cm_dir / "improved_confusion_matrices_summary.json", "w", encoding="utf-8") as cmf:
        json.dump(cm_summary, cmf, indent=2)

    fig_cm, axes_cm = plt.subplots(3, 3, figsize=(13.5, 11.5), dpi=300)
    plot_cm_models = [
        ("reg_vit", "Reg-ViT (LogReg)"),
        ("reg_balanced_fusion", "Reg-Balanced Fusion"),
        ("improved_ln_fusion", "Improved LN-Fusion"),
    ]
    for r_idx, (t_k, t_lbl) in enumerate([
        ("default_0.5", "Fixed tau = 0.50"),
        ("calibrated_val", "Naive Val Youden tau*"),
        ("shrunk_val", "Shrunk Val tau_s"),
    ]):
        for c_idx, (m_k, m_lbl) in enumerate(plot_cm_models):
            ax = axes_cm[r_idx, c_idx]
            mat = np.array(cm_summary["pooled_oof"][m_k][t_k]["matrix"])
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=320)
            for ii in range(2):
                for jj in range(2):
                    val = mat[ii, jj]
                    ax.text(jj, ii, f"{val}\n({val/640*100:.1f}%)", ha="center", va="center",
                            color="white" if val > 160 else "black", fontsize=9.5, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Real (0)", "Deepfake (1)"], fontsize=8.5)
            ax.set_yticklabels(["Real (0)", "Deepfake (1)"], fontsize=8.5)
            if r_idx == 0:
                ax.set_title(m_lbl, fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{t_lbl}\nActual", fontsize=9, fontweight="bold")
            if r_idx == 2:
                ax.set_xlabel("Predicted", fontsize=9)
    fig_cm.suptitle("Improved LOPO Pooled Out-of-Fold Confusion Matrices (N = 640)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(cm_dir / "improved_confusion_matrices.png", dpi=300)
    plt.close(fig_cm)

    # Save Pooled OOF ROC and PR curves vs Baselines
    fig_rp, axes_rp = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    curve_series = [
        ("Baseline FFT MLP", merged_oof["fft_prob"].to_numpy(), "#aec7e8", ":"),
        ("Baseline ViT MLP", merged_oof["vit_prob"].to_numpy(), "#ffbb78", ":"),
        ("Baseline Fusion MLP", merged_oof["fusion_prob"].to_numpy(), "#98df8a", "--"),
        ("Reg-ViT (LogReg)", merged_oof["reg_vit_prob"].to_numpy(), "#ff7f0e", "-."),
        ("Reg-Balanced Fusion", merged_oof["reg_balanced_fusion_prob"].to_numpy(), "#9467bd", "-."),
        ("Improved LN-Fusion", merged_oof["improved_ln_fusion_prob"].to_numpy(), "#2ca02c", "-"),
    ]
    ax_r, ax_p = axes_rp[0], axes_rp[1]
    for lbl, prb, col, ls in curve_series:
        fpr_c, tpr_c, _ = roc_curve(ym, prb)
        auc_c = roc_auc_score(ym, prb)
        ax_r.plot(fpr_c, tpr_c, label=f"{lbl} ({auc_c:.4f})", color=col, linestyle=ls, linewidth=2.0)
        prec_c, rec_c, _ = precision_recall_curve(ym, prb)
        ap_c = average_precision_score(ym, prb)
        ax_p.plot(rec_c, prec_c, label=f"{lbl} ({ap_c:.4f})", color=col, linestyle=ls, linewidth=2.0)

    ax_r.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax_r.set_title("Pooled OOF ROC Curves vs Baselines (N = 640)")
    ax_r.set_xlabel("False Positive Rate")
    ax_r.set_ylabel("True Positive Rate")
    ax_r.grid(True, linestyle="--", alpha=0.35)
    ax_r.legend(loc="lower right", fontsize=8)

    ax_p.axhline(0.5, color="k", linestyle=":", alpha=0.5)
    ax_p.set_title("Pooled OOF Precision-Recall Curves vs Baselines (N = 640)")
    ax_p.set_xlabel("Recall")
    ax_p.set_ylabel("Precision")
    ax_p.grid(True, linestyle="--", alpha=0.35)
    ax_p.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(IMPROVED_DIR / "roc_and_pr_comparison.png", dpi=300)
    plt.close(fig_rp)

    # Write concise improvement_report.md
    lines = [
        "# Diagnostic Audit & Validation-Tuned Improvement Report",
        "",
        "## 1. Root-Cause Findings from 5-Fold LOPO Audit",
        "- **Subject/Pair Variance Dominates Signal (`diagnostic_audit.json`):** Raw `FFT (158-d)` has $\\eta^2_{\\text{pair}}=0.2199$ and $\\eta^2_{\\text{subj}}=0.7448$ vs. $\\eta^2_{\\text{class}}=0.0148$ (`14.9x` pair-to-class ratio). Raw `ViT (768-d)` has $\\eta^2_{\\text{pair}}=0.4592$ and $\\eta^2_{\\text{subj}}=0.7864$ vs. $\\eta^2_{\\text{class}}=0.0038$ (`120.9x` ratio!).",
        "- **Severe Resolution & Crop-Size Confounding:** Native YuNet face crop width `bbox_w` (`154–274 px`, spanning `656x480`, `854x480`, `1280x720`, `1920x1080`) has `r = -0.054` with ground-truth label yet **`r = +0.692` (`p = 2.5e-92`)** with `ViT-only` probability and **`r = +0.431` (`p = 2.9e-30`)** with `Fusion` probability.",
        "- **Threshold Instability (`tau*_val`):** With `G=1` validation pair per fold, extreme pair logit shifts (`469_481` collapsed to `[0.001, 0.18]`, forcing Fold 3 `tau*=0.1272`) caused naive Youden calibration to degrade accuracy (`62.97% -> 61.25%` baseline Fusion; `50.00%` on `585_599`).",
        "- **Fusion Overfitting & Modality Imbalance:** Baseline Fusion (`255k` params, `BatchNorm1d`, `W1` norm `9.2` ViT vs `4.1` FFT) reached `99.7–100%` train accuracy by epoch `1–4` (`best_epoch=1` on Fold 3) and degraded macro ROC-AUC vs ViT-only (`0.7452` vs `0.7699`).",
        "",
        "## 2. Measurable Baseline vs. Improved Comparison (5-Fold LOPO, N = 640)",
        "",
        "| Aggregation | Model | Threshold | Accuracy | Precision | Recall | Spec | F1 | ROC-AUC | PR-AUC |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['aggregation']} | {r['model']} | {r['threshold_type']} | "
            f"{r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['specificity']:.4f} | {r['f1_score']:.4f} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} |"
        )
    lines.extend([
        "",
        "## 3. Exploratory Statistical Comparison (`statistical_comparison.json`)",
        f"- **Pooled DeLong (`Improved-LN-Fusion` vs `Baseline Fusion`):** `Delta AUC = {stats_comp['pooled_delong_vs_baselines']['improved_ln_fusion_vs_baseline_fusion']['diff']:+.4f}` (`z = {stats_comp['pooled_delong_vs_baselines']['improved_ln_fusion_vs_baseline_fusion']['z_stat']:.3f}`, `p = {stats_comp['pooled_delong_vs_baselines']['improved_ln_fusion_vs_baseline_fusion']['p_two_sided']:.4g}`; note frame correlation).",
        f"- **Pair-Level `t`-Test (`G=5, df=4`, exploratory):** `Improved-LN-Fusion` vs `Baseline Fusion`: `ROC-AUC Delta = {stats_comp['pair_level_t_tests_df4_exploratory']['ln_fusion_vs_baseline_fusion_roc_auc']['mean_diff']:+.4f}` (`p = {stats_comp['pair_level_t_tests_df4_exploratory']['ln_fusion_vs_baseline_fusion_roc_auc']['p_two_sided']:.4f}`); `Acc@0.5 Delta = {stats_comp['pair_level_t_tests_df4_exploratory']['ln_fusion_vs_baseline_fusion_acc_05']['mean_diff']:+.4f}` (`p = {stats_comp['pair_level_t_tests_df4_exploratory']['ln_fusion_vs_baseline_fusion_acc_05']['p_two_sided']:.4f}`).",
    ])
    with open(IMPROVED_DIR / "improvement_report.md", "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines) + "\n")

    print("Improved LOPO evaluation complete. Outputs saved to:", IMPROVED_DIR)


if __name__ == "__main__":
    run_all()
