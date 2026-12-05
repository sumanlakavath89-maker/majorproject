"""
ViT Debiasing & Controlled Fusion 5-Fold LOPO Experiment.

Investigates whether reducing subject-identity and face-scale sensitivity in ViT
features improves cross-pair REAL vs DEEPFAKE generalization across clean and
8 degraded conditions, using the exact 5-fold LOPO split and mild_70_30
training pool.

Configurations evaluated:
  Frozen Controls (untouched):
    - improved_ln_fusion (clean-only)
    - mild_70_30 (clean:mild 70:30 control)
    - full_60_40 (clean:full 60:40)
    - fft_only_mlp, vit_only_mlp, reg_fft, reg_vit (clean_224 only)

  New Isolated Configurations (all transforms/scalers fit on train-fold only):
    1. fft_dom_vit25        : FFT-dominant fusion (ViT scaled by 0.25)
    2. fft_dom_vit50        : FFT-dominant fusion (ViT scaled by 0.50)
    3. vit_top_pc_drop      : Remove top-4 train-fold ViT PCA components
    4. vit_subj_nullspace   : Remove top-3 train-fold between-subject ViT directions
    5. vit_scale_residual   : OLS-residualize ViT against log(bbox_area) & aspect_ratio on train-fold
    6. quality_aware_geom   : Concatenate train-scaled [log_area, aspect_ratio, face_conf] (929-dim)

Strict safeguards:
  - Exact 5-fold LOPO split (APPROVED_FOLDS) & leakage verification.
  - All feature transformations, projections, and StandardScalers fit on training-fold only.
  - Validation-pair balanced loss for checkpoint selection.
  - Fixed threshold 0.50 primary evaluation; zero test-label tuning.
  - Findings treated strictly as exploratory (G=5 pairs, Deepfakes c23 only).
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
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
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
IMP_DIR = PROJECT_ROOT / "improved_lopo_evaluation"
DEG_DIR = PROJECT_ROOT / "degradation_aware_evaluation"
BAL_DIR = PROJECT_ROOT / "clean_degradation_balanced_evaluation"
THR_DIR = PROJECT_ROOT / "threshold_stability_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clean_degradation_balanced_evaluation.run_balanced_lopo import build_ratio_training_pool
from degradation_aware_evaluation.run_degradation_aware_lopo import EVAL_CONDITIONS
from independent_pair_evaluation.fold_config import APPROVED_FOLDS, verify_dataframe_fold_leakage
from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ViTDebiasingFusion")

SEED = 42
DEGRADED_CONDITIONS = [c for c in EVAL_CONDITIONS if c != "clean_224"]

NEW_CONFIGS = [
    "fft_dom_vit25",
    "fft_dom_vit50",
    "vit_top_pc_drop",
    "vit_subj_nullspace",
    "vit_scale_residual",
    "quality_aware_geom",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FeatureTransformPipeline:
    """
    Training-fold-only feature transformation + StandardScaler pipeline.
    Applies sample-level L2 normalization first, then optional ViT debiasing
    (fit strictly on training-fold clean/pool data), then modality StandardScalers,
    plus optional ViT scaling or geometry feature concatenation.
    """

    def __init__(self, cfg_name: str):
        self.cfg_name = cfg_name
        self.sc_fft = StandardScaler()
        self.sc_vit = StandardScaler()
        self.sc_geom = StandardScaler()
        self.proj_basis: np.ndarray | None = None
        self.ols_coef: np.ndarray | None = None  # (3, 768) for [1, log_area, aspect_ratio]

    def _geom_matrix(self, geom_raw: np.ndarray) -> np.ndarray:
        # geom_raw columns: [log_bbox_area, aspect_ratio, face_confidence]
        return geom_raw.astype(np.float32)

    def fit(
        self,
        X_pool: np.ndarray,
        geom_pool: np.ndarray,
        subj_clean: np.ndarray,
        X_clean_tr: np.ndarray,
        geom_clean_tr: np.ndarray,
    ) -> None:
        fft_p, vit_p = normalize_sample_modalities(X_pool)
        _, vit_c = normalize_sample_modalities(X_clean_tr)

        if self.cfg_name == "vit_top_pc_drop":
            # Fit top-4 PCA on training-fold clean ViT L2 features (no val/test data)
            pca = PCA(n_components=4, random_state=SEED).fit(vit_c)
            self.proj_basis = pca.components_.astype(np.float32)  # (4, 768)
            vit_p = vit_p - (vit_p @ self.proj_basis.T) @ self.proj_basis
        elif self.cfg_name == "vit_subj_nullspace":
            # Fit between-subject subspace on training-fold subjects only (6 subjects)
            unique_s = np.unique(subj_clean)
            grand = vit_c.mean(axis=0, keepdims=True)
            centered_means = np.stack(
                [vit_c[subj_clean == s].mean(axis=0) - grand[0] for s in unique_s], axis=0
            )
            _, _, vt = np.linalg.svd(centered_means, full_matrices=False)
            self.proj_basis = vt[:3].astype(np.float32)  # top-3 subject directions
            vit_p = vit_p - (vit_p @ self.proj_basis.T) @ self.proj_basis
        elif self.cfg_name == "vit_scale_residual":
            # OLS on training-fold clean: vit_c ~ [1, log_area, aspect_ratio]
            des = np.column_stack(
                [np.ones(len(geom_clean_tr), dtype=np.float32), geom_clean_tr[:, :2]]
            )
            self.ols_coef, _, _, _ = np.linalg.lstsq(des, vit_c, rcond=None)
            des_p = np.column_stack(
                [np.ones(len(geom_pool), dtype=np.float32), geom_pool[:, :2]]
            )
            vit_p = vit_p - (des_p @ self.ols_coef).astype(np.float32)

        self.sc_fft.fit(fft_p)
        self.sc_vit.fit(vit_p)
        if self.cfg_name == "quality_aware_geom":
            self.sc_geom.fit(self._geom_matrix(geom_pool))

    def transform(self, X_raw: np.ndarray, geom_raw: np.ndarray) -> np.ndarray:
        fft_n, vit_n = normalize_sample_modalities(X_raw)
        if self.proj_basis is not None:
            vit_n = vit_n - (vit_n @ self.proj_basis.T) @ self.proj_basis
        if self.ols_coef is not None:
            des = np.column_stack(
                [np.ones(len(geom_raw), dtype=np.float32), geom_raw[:, :2]]
            )
            vit_n = vit_n - (des @ self.ols_coef).astype(np.float32)

        fft_s = self.sc_fft.transform(fft_n).astype(np.float32)
        vit_s = self.sc_vit.transform(vit_n).astype(np.float32)

        if self.cfg_name == "fft_dom_vit25":
            vit_s = vit_s * 0.25
        elif self.cfg_name == "fft_dom_vit50":
            vit_s = vit_s * 0.50
        elif self.cfg_name == "quality_aware_geom":
            geom_s = self.sc_geom.transform(self._geom_matrix(geom_raw)).astype(np.float32)
            return np.concatenate([fft_s, vit_s, geom_s], axis=1).astype(np.float32)

        return np.concatenate([fft_s, vit_s], axis=1).astype(np.float32)

    def transform_vit_only(self, X_raw: np.ndarray, geom_raw: np.ndarray) -> np.ndarray:
        _, vit_n = normalize_sample_modalities(X_raw)
        if self.proj_basis is not None:
            vit_n = vit_n - (vit_n @ self.proj_basis.T) @ self.proj_basis
        if self.ols_coef is not None:
            des = np.column_stack(
                [np.ones(len(geom_raw), dtype=np.float32), geom_raw[:, :2]]
            )
            vit_n = vit_n - (des @ self.ols_coef).astype(np.float32)
        return vit_n.astype(np.float32)


def train_fold_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    val_clean: np.ndarray,
    val_deg_list: List[np.ndarray],
    y_va: np.ndarray,
    ckpt_path: Path,
) -> Tuple[BalancedLayerNormFusionMLP, int, float]:
    set_seed(SEED)
    in_dim = int(X_tr.shape[1])
    model = BalancedLayerNormFusionMLP(in_features=in_dim, hidden_dims=(128, 32), dropout=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    crit = nn.BCEWithLogitsLoss()

    dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()),
        batch_size=32,
        shuffle=True,
    )
    t_vc = torch.from_numpy(val_clean).float()
    t_vd = [torch.from_numpy(vx).float() for vx in val_deg_list]
    t_yv = torch.from_numpy(y_va).float()

    best_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(1, 51):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = crit(model(bx).squeeze(-1), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vc_l = float(crit(model(t_vc).squeeze(-1), t_yv).item())
            vd_l = float(np.mean([crit(model(tv).squeeze(-1), t_yv).item() for tv in t_vd]))
            bal_l = 0.5 * vc_l + 0.5 * vd_l

        sched.step(bal_l)
        if bal_l < best_loss:
            best_loss = bal_l
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12:
            break

    torch.save(
        {
            "epoch": best_ep,
            "model_state_dict": best_state,
            "in_features": in_dim,
            "hidden_dims": (128, 32),
            "best_val_bal_loss": best_loss,
        },
        ckpt_path,
    )
    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best_loss


def compute_metrics_row(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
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
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": ap,
        "fpr_05": float(fpr),
        "fnr_05": float(fnr),
    }


def main() -> None:
    manifest = pd.read_csv(BASE_DIR / "frame_manifest.csv")
    manifest["subject_id"] = manifest["source_video_id"].astype(str).str.split("_").str[0]
    geom_all = np.column_stack(
        [
            np.log(np.maximum(manifest["bbox_w"].to_numpy() * manifest["bbox_h"].to_numpy(), 1.0)),
            (manifest["bbox_w"] / np.maximum(manifest["bbox_h"], 1.0)).to_numpy(),
            manifest["face_confidence"].to_numpy(),
        ]
    ).astype(np.float32)

    eval_cache = {
        cond: np.load(DEG_DIR / "features" / f"eval_{cond}.npz", allow_pickle=True)["X"]
        for cond in EVAL_CONDITIONS
    }
    X_clean_all = eval_cache["clean_224"]
    mild_views_all = [
        np.load(BAL_DIR / "features" / "train_mild_0.npz", allow_pickle=True)["X"],
        np.load(BAL_DIR / "features" / "train_mild_1.npz", allow_pickle=True)["X"],
    ]
    y_all = manifest["true_label"].to_numpy().astype(np.int64)
    pair_ids_all = manifest["pair_id"].to_numpy()
    subj_all = manifest["subject_id"].to_numpy()

    # Verify 5-fold LOPO leakage upfront
    for fs in APPROVED_FOLDS:
        verify_dataframe_fold_leakage(manifest, fs)

    # Collect OOF predictions across all 9 conditions for the 6 new configs
    oof_rows = []
    vit_sil_rows = []

    for cfg_name in NEW_CONFIGS:
        logger.info("=== Training & Evaluating Configuration: %s ===", cfg_name)
        oof_probs: Dict[str, np.ndarray] = {
            cond: np.zeros(len(manifest), dtype=np.float64) for cond in EVAL_CONDITIONS
        }
        fold_col = np.zeros(len(manifest), dtype=int)
        vit_transformed_oof = np.zeros((len(manifest), 768), dtype=np.float32)

        for fs in APPROVED_FOLDS:
            tr_mask = manifest["pair_id"].isin(fs.train_pairs).to_numpy()
            va_mask = (manifest["pair_id"] == fs.val_pair).to_numpy()
            te_mask = (manifest["pair_id"] == fs.test_pair).to_numpy()
            fold_col[te_mask] = fs.fold

            # Build exact mild_70_30 training pool (7:3 clean:mild-degraded)
            X_pool, y_pool, pool_audit = build_ratio_training_pool(
                X_clean_all[tr_mask],
                [mild_views_all[0][tr_mask], mild_views_all[1][tr_mask]],
                y_all[tr_mask],
                (7, 3),
            )
            # Geometry repeats identically to build_ratio_training_pool
            geom_tr = geom_all[tr_mask]
            geom_pool, _, _ = build_ratio_training_pool(
                geom_tr, [geom_tr, geom_tr], y_all[tr_mask], (7, 3)
            )

            pipe = FeatureTransformPipeline(cfg_name)
            pipe.fit(
                X_pool,
                geom_pool,
                subj_all[tr_mask],
                X_clean_all[tr_mask],
                geom_all[tr_mask],
            )

            X_tr_feat = pipe.transform(X_pool, geom_pool)
            X_vc_feat = pipe.transform(X_clean_all[va_mask], geom_all[va_mask])
            X_vd_list = [
                pipe.transform(eval_cache[c][va_mask], geom_all[va_mask])
                for c in DEGRADED_CONDITIONS
            ]

            fold_dir = EXP_DIR / "folds" / cfg_name / f"fold_{fs.fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = fold_dir / "model.pt"
            model, best_ep, best_vloss = train_fold_model(
                X_tr_feat, y_pool, X_vc_feat, X_vd_list, y_all[va_mask], ckpt_path
            )
            with open(fold_dir / "pipeline.pkl", "wb") as f:
                pickle.dump(pipe, f)

            # Out-of-fold evaluation on held-out test pair
            with torch.no_grad():
                for cond in EVAL_CONDITIONS:
                    X_te_feat = pipe.transform(eval_cache[cond][te_mask], geom_all[te_mask])
                    p_te = torch.sigmoid(model(torch.from_numpy(X_te_feat)).squeeze(-1)).numpy()
                    oof_probs[cond][te_mask] = p_te

            vit_transformed_oof[te_mask] = pipe.transform_vit_only(
                X_clean_all[te_mask], geom_all[te_mask]
            )

        # Measure identity clustering on transformed OOF ViT space (clean_224)
        sil_pair = float(silhouette_score(vit_transformed_oof, pair_ids_all, metric="cosine"))
        sil_subj = float(silhouette_score(vit_transformed_oof, subj_all, metric="cosine"))
        sil_cls = float(silhouette_score(vit_transformed_oof, y_all, metric="cosine"))
        vit_sil_rows.append(
            {
                "config": cfg_name,
                "vit_silhouette_pair_5": sil_pair,
                "vit_silhouette_subject_10": sil_subj,
                "vit_silhouette_class_2": sil_cls,
            }
        )

        for cond in EVAL_CONDITIONS:
            for i in range(len(manifest)):
                oof_rows.append(
                    {
                        "config": cfg_name,
                        "condition": cond,
                        "fold": int(fold_col[i]),
                        "stem": manifest.loc[i, "stem"],
                        "pair_id": pair_ids_all[i],
                        "true_label": int(y_all[i]),
                        "prob": float(oof_probs[cond][i]),
                    }
                )

    oof_new_df = pd.DataFrame(oof_rows)
    oof_new_df.to_csv(EXP_DIR / "debiasing_oof_predictions.csv", index=False)
    vit_sil_df = pd.DataFrame(vit_sil_rows)
    vit_sil_df.to_csv(EXP_DIR / "vit_identity_clustering_check.csv", index=False)

    # Load frozen controls across all 9 conditions
    df_frz = pd.read_csv(THR_DIR / "frozen_predictions_with_thresholds.csv")[
        ["model", "condition", "fold", "stem", "pair_id", "true_label", "prob"]
    ].rename(columns={"model": "config"})
    all_9cond_df = pd.concat([df_frz, oof_new_df], ignore_index=True)

    # Also load frozen single-modality references (clean_224 only)
    df_ind = pd.read_csv(BASE_DIR / "out_of_fold_predictions.csv")
    df_imp = pd.read_csv(IMP_DIR / "improved_oof_predictions.csv")
    single_mod_rows = []
    for mname, col, src_df in [
        ("fft_only_mlp", "fft_prob", df_ind),
        ("vit_only_mlp", "vit_prob", df_ind),
        ("reg_fft", "reg_fft_prob", df_imp),
        ("reg_vit", "reg_vit_prob", df_imp),
    ]:
        for _, r in src_df.iterrows():
            single_mod_rows.append(
                {
                    "config": mname,
                    "condition": "clean_224",
                    "fold": int(r["fold"]),
                    "stem": r["stem"],
                    "pair_id": r["pair_id"],
                    "true_label": int(r["true_label"]),
                    "prob": float(r[col]),
                }
            )
    single_mod_df = pd.DataFrame(single_mod_rows)

    # Compute condition-level & clean vs degraded summary metrics
    cond_rows = []
    for cfg in ["improved_ln_fusion", "mild_70_30", "full_60_40"] + NEW_CONFIGS + [
        "fft_only_mlp",
        "vit_only_mlp",
        "reg_fft",
        "reg_vit",
    ]:
        src = single_mod_df if cfg in ("fft_only_mlp", "vit_only_mlp", "reg_fft", "reg_vit") else all_9cond_df
        sub_cfg = src[src["config"] == cfg]
        for cond, grp in sub_cfg.groupby("condition"):
            m = compute_metrics_row(grp["true_label"].to_numpy(), grp["prob"].to_numpy())
            cond_rows.append({"config": cfg, "condition": cond, **m})
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(EXP_DIR / "condition_metrics_all_configs.csv", index=False)

    # Summary: clean_224 vs degraded_mean (8 conditions)
    sum_rows = []
    for cfg in ["improved_ln_fusion", "mild_70_30", "full_60_40"] + NEW_CONFIGS:
        c_clean = cond_df[(cond_df["config"] == cfg) & (cond_df["condition"] == "clean_224")].iloc[0]
        c_deg = cond_df[(cond_df["config"] == cfg) & (cond_df["condition"] != "clean_224")].mean(numeric_only=True)
        row = {"config": cfg}
        for k in ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]:
            row[f"clean_{k}"] = float(c_clean[k])
            row[f"deg_{k}"] = float(c_deg[k])
        sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(EXP_DIR / "clean_vs_degraded_summary.csv", index=False)

    # Per-pair summary (clean_224, degraded_mean, and 469_481 FNR / 866_878 FPR)
    pair_rows = []
    for cfg in ["improved_ln_fusion", "mild_70_30", "full_60_40"] + NEW_CONFIGS:
        sub_cfg = all_9cond_df[all_9cond_df["config"] == cfg]
        for pid in sorted(manifest["pair_id"].unique()):
            p_clean = sub_cfg[(sub_cfg["pair_id"] == pid) & (sub_cfg["condition"] == "clean_224")]
            mc = compute_metrics_row(p_clean["true_label"].to_numpy(), p_clean["prob"].to_numpy())
            deg_list = []
            for cond in DEGRADED_CONDITIONS:
                pd_sub = sub_cfg[(sub_cfg["pair_id"] == pid) & (sub_cfg["condition"] == cond)]
                deg_list.append(compute_metrics_row(pd_sub["true_label"].to_numpy(), pd_sub["prob"].to_numpy()))
            md = pd.DataFrame(deg_list).mean(numeric_only=True)
            pair_rows.append(
                {
                    "config": cfg,
                    "pair_id": pid,
                    "clean_acc": mc["accuracy"],
                    "clean_bal_acc": mc["balanced_accuracy"],
                    "clean_auc": mc["roc_auc"],
                    "clean_fpr": mc["fpr_05"],
                    "clean_fnr": mc["fnr_05"],
                    "deg_acc": float(md["accuracy"]),
                    "deg_bal_acc": float(md["balanced_accuracy"]),
                    "deg_auc": float(md["roc_auc"]),
                    "deg_fpr": float(md["fpr_05"]),
                    "deg_fnr": float(md["fnr_05"]),
                }
            )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(EXP_DIR / "per_pair_clean_vs_degraded.csv", index=False)

    # Plot: Clean vs Degraded Bal Acc + 469_481 FNR & 866_878 FPR
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    cfgs_plot = ["improved_ln_fusion", "mild_70_30", "full_60_40"] + NEW_CONFIGS
    x = np.arange(len(cfgs_plot))

    s_idx = sum_df.set_index("config").loc[cfgs_plot]
    axes[0].bar(x - 0.18, s_idx["clean_balanced_accuracy"], width=0.36, label="Clean_224", color="#4C72B0")
    axes[0].bar(x + 0.18, s_idx["deg_balanced_accuracy"], width=0.36, label="Degraded Mean (8)", color="#DD8452")
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_ylim(0.35, 0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cfgs_plot, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Balanced Accuracy (tau=0.50)")
    axes[0].set_title("Overall Clean vs Degraded Bal Acc", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8)

    p469 = pair_df[pair_df["pair_id"] == "469_481"].set_index("config").loc[cfgs_plot]
    axes[1].bar(x - 0.18, p469["clean_fnr"], width=0.36, label="Clean FNR", color="#c44e52")
    axes[1].bar(x + 0.18, p469["deg_fnr"], width=0.36, label="Degraded Mean FNR", color="#e07b7e")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cfgs_plot, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("False Negative Rate")
    axes[1].set_title("Pair 469_481 FNR (Target: Lower)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)

    p866 = pair_df[pair_df["pair_id"] == "866_878"].set_index("config").loc[cfgs_plot]
    axes[2].bar(x - 0.18, p866["clean_fpr"], width=0.36, label="Clean FPR", color="#2b5c8f")
    axes[2].bar(x + 0.18, p866["deg_fpr"], width=0.36, label="Degraded Mean FPR", color="#759ec9")
    axes[2].set_ylim(0, 1.08)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cfgs_plot, rotation=30, ha="right", fontsize=8)
    axes[2].set_ylabel("False Positive Rate")
    axes[2].set_title("Pair 866_878 FPR (Target: Lower)", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        "ViT Debiasing & Controlled Fusion vs. Frozen Controls (5-Fold LOPO, tau=0.50)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(EXP_DIR / "debiasing_comparison_overview.png", dpi=180)
    plt.close(fig)

    # Audit & Markdown Report
    source_files = [
        BASE_DIR / "frame_manifest.csv",
        THR_DIR / "frozen_predictions_with_thresholds.csv",
        DEG_DIR / "features" / "eval_clean_224.npz",
        BAL_DIR / "features" / "train_mild_0.npz",
        BAL_DIR / "features" / "train_mild_1.npz",
        BAL_DIR / "folds" / "mild_70_30" / "fold_1" / "checkpoints" / "model.pt",
    ]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fold_leakage_verified": True,
        "n_frames": int(len(manifest)),
        "n_pairs": int(manifest["pair_id"].nunique()),
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in source_files},
    }
    with open(EXP_DIR / "integrity_and_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    lines = [
        "# ViT Debiasing & Controlled Fusion 5-Fold LOPO Report",
        "",
        "> **Scope & Epistemic Caveat:** Exploratory 5-fold LOPO evaluation ($G = 5$ independent video pairs, `Deepfakes` `c23` only). All feature projections, residualizations, and `StandardScaler` fits used training-fold data only; checkpoints were selected on validation pairs only; threshold `0.50` was fixed without test-label tuning.",
        "",
        "## 1. Clean vs. Degraded Overall Performance (`tau = 0.50`)",
        "| Config | Clean Acc | Clean BalAcc | Clean Prec / Rec / Spec | Clean F1 | Clean ROC / PR AUC | Deg Acc | Deg BalAcc | Deg F1 | Deg ROC / PR AUC |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|---|",
    ]
    for _, r in sum_df.iterrows():
        lines.append(
            f"| `{r['config']}` | {r['clean_accuracy']:.1%} | {r['clean_balanced_accuracy']:.1%} | "
            f"{r['clean_precision']:.1%} / {r['clean_recall']:.1%} / {r['clean_specificity']:.1%} | {r['clean_f1']:.3f} | "
            f"{r['clean_roc_auc']:.3f} / {r['clean_pr_auc']:.3f} | {r['deg_accuracy']:.1%} | {r['deg_balanced_accuracy']:.1%} | "
            f"{r['deg_f1']:.3f} | {r['deg_roc_auc']:.3f} / {r['deg_pr_auc']:.3f} |"
        )

    lines += [
        "",
        "## 2. Problematic Pairs: `469_481` (FNR) & `866_878` (FPR)",
        "| Config | `469_481` Clean FNR (AUC) | `469_481` Deg FNR (AUC) | `866_878` Clean FPR (AUC) | `866_878` Deg FPR (AUC) |",
        "|---|---|---|---|---|",
    ]
    for cfg in cfgs_plot:
        r4 = pair_df[(pair_df["config"] == cfg) & (pair_df["pair_id"] == "469_481")].iloc[0]
        r8 = pair_df[(pair_df["config"] == cfg) & (pair_df["pair_id"] == "866_878")].iloc[0]
        lines.append(
            f"| `{cfg}` | {r4['clean_fnr']:.1%} ({r4['clean_auc']:.3f}) | {r4['deg_fnr']:.1%} ({r4['deg_auc']:.3f}) | "
            f"{r8['clean_fpr']:.1%} ({r8['clean_auc']:.3f}) | {r8['deg_fpr']:.1%} ({r8['deg_auc']:.3f}) |"
        )

    lines += [
        "",
        "## 3. ViT Identity-Clustering Check (OOF `clean_224`)",
        "| Config | Silhouette Pair (5) | Silhouette Subject (10) | Silhouette Class (2) |",
        "|---|---:|---:|---:|",
    ]
    for _, r in vit_sil_df.iterrows():
        lines.append(
            f"| `{r['config']}` | {r['vit_silhouette_pair_5']:.4f} | {r['vit_silhouette_subject_10']:.4f} | {r['vit_silhouette_class_2']:.4f} |"
        )

    lines += [
        "",
        "## 4. Artifacts",
        "- [debiasing_comparison_overview.png](file:///" + str(EXP_DIR / "debiasing_comparison_overview.png").replace("\\", "/") + ")",
        "- [clean_vs_degraded_summary.csv](file:///" + str(EXP_DIR / "clean_vs_degraded_summary.csv").replace("\\", "/") + ")",
        "- [per_pair_clean_vs_degraded.csv](file:///" + str(EXP_DIR / "per_pair_clean_vs_degraded.csv").replace("\\", "/") + ")",
        "- [condition_metrics_all_configs.csv](file:///" + str(EXP_DIR / "condition_metrics_all_configs.csv").replace("\\", "/") + ")",
        "- [integrity_and_leakage_audit.json](file:///" + str(EXP_DIR / "integrity_and_leakage_audit.json").replace("\\", "/") + ")",
    ]
    (EXP_DIR / "vit_debiasing_fusion_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed vit_debiasing_fusion_experiment successfully.")


if __name__ == "__main__":
    main()
