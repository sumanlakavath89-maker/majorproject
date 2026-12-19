"""
Seven-Group Identity-Disjoint Leave-One-Pair-Out (LOPO) Evaluation Runner.

Combines the existing 5-pair FF++ c23 Deepfakes cache (640 frames) and the
Stage 17 2-pair pilot cache (256 frames) strictly in memory, yielding 896 frames
across 7 mutually disjoint 128-frame identity groups.

Safeguards:
- Read-only consumption of both source caches; never modifies historical caches,
  checkpoints, or evaluation directories.
- Writes outputs exclusively under `pilot_2pair_evaluation/lopo_7group_results/`
  (or an explicit temporary directory in tests).
- Normalizes missing `target_id` on original videos before fold leakage verification.
- Fits all StandardScalers, hyperparameters, and thresholds strictly on Train/Val.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

PILOT_EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PILOT_EVAL_DIR.parent
BASELINE_DIR = PROJECT_ROOT / "independent_pair_evaluation"
PILOT_FEATURES_DIR = PILOT_EVAL_DIR / "features"
DEFAULT_OUTPUT_DIR = PILOT_EVAL_DIR / "lopo_7group_results"

FORBIDDEN_OUTPUT_DIRS = (
    PROJECT_ROOT / "independent_pair_evaluation",
    PROJECT_ROOT / "improved_lopo_evaluation",
    PROJECT_ROOT / "outputs",
    PROJECT_ROOT / "ablation_study",
    PROJECT_ROOT / "dataset",
    PROJECT_ROOT / "checkpoints",
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from improved_lopo_evaluation.run_improved_lopo import (
    C_GRID,
    SEED,
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
    set_seed,
    train_ln_mlp_fold,
)
from independent_pair_evaluation.metrics_and_stats import (
    compute_classification_metrics,
    select_youden_threshold,
)
from preprocessing.ffpp_manifest import (
    build_identity_disjoint_folds,
    verify_identity_disjoint_folds,
)


def validate_output_dir(output_dir: Path) -> Path:
    """Ensure outputs cannot overwrite historical experiments or datasets."""
    resolved = Path(output_dir).resolve()
    for forbidden in FORBIDDEN_OUTPUT_DIRS:
        f_res = forbidden.resolve()
        if resolved == f_res or f_res in resolved.parents:
            raise ValueError(
                f"Refusing to write 7-group LOPO outputs to protected directory: {resolved}"
            )
    return resolved


def normalize_target_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Safely fill missing/empty/'nan' target_id values on original videos with source_id."""
    out = df.copy()
    src = out["source_id"].astype(str)
    tgt_raw = out["target_id"].where(out["target_id"].notna(), "").astype(str).str.strip()
    is_missing = tgt_raw.isin(["", "nan", "None", "NA"])
    out["target_id"] = tgt_raw.where(~is_missing, src)
    return out


def load_combined_seven_group_data(
    baseline_dir: Path = BASELINE_DIR,
    pilot_features_dir: Path = PILOT_FEATURES_DIR,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load and combine the 5-pair and 2-pair 926D caches strictly in memory.

    Returns:
        (manifest_df, X_all) where manifest_df has 896 rows and X_all has shape (896, 926).
    """
    base_npz = baseline_dir / "features" / "feature_matrix.npz"
    base_csv = baseline_dir / "frame_manifest.csv"
    pilot_npz = pilot_features_dir / "ffpp_features.npz"
    pilot_csv = pilot_features_dir / "ffpp_frames.csv"

    with np.load(base_npz, allow_pickle=False) as d5:
        X5 = d5["X"].astype(np.float32)
        y5 = d5["y"].astype(np.int64)
        p5 = d5["pair_ids"].astype(str)
        v5 = d5["source_video_ids"].astype(str)
        stems5 = d5["stems"].astype(str)

    fm5 = pd.read_csv(base_csv)
    if len(fm5) != len(y5):
        raise ValueError(f"5-pair manifest/matrix length mismatch: {len(fm5)} vs {len(y5)}")

    rows5: List[Dict] = []
    for i in range(len(y5)):
        a, b = p5[i].split("_")
        vid = v5[i]
        if "_" in vid:
            src, tgt = vid.split("_")
        else:
            src, tgt = vid, vid
        rows5.append(
            {
                "dataset_source": "ffpp_legacy_5pair",
                "compression": "c23",
                "manipulation_type": "Deepfakes" if int(y5[i]) == 1 else "original",
                "label_int": int(y5[i]),
                "video_id": vid,
                "source_id": src,
                "target_id": tgt,
                "pair_id": p5[i],
                "identity_group": f"grp_{min(a, b)}",
                "frame_index": int(fm5["frame_index"].iloc[i]),
                "stem": stems5[i],
            }
        )
    df5 = pd.DataFrame(rows5)

    with np.load(pilot_npz, allow_pickle=False) as d2:
        X2 = d2["X"].astype(np.float32)
    df2 = pd.read_csv(pilot_csv)
    if len(df2) != len(X2):
        raise ValueError(f"2-pair manifest/matrix length mismatch: {len(df2)} vs {len(X2)}")

    df2 = normalize_target_ids(df2)
    df2["dataset_source"] = "ffpp_pilot_2pair"
    df2["video_id"] = df2["video_id"].astype(str)
    df2["source_id"] = df2["source_id"].astype(str)
    df2["pair_id"] = df2["pair_id"].astype(str)
    df2["identity_group"] = df2["identity_group"].astype(str)
    df2["label_int"] = df2["label_int"].astype(int)
    df2["frame_index"] = df2["frame_index"].astype(int)
    df2["stem"] = df2["video_id"] + "_f" + df2["frame_index"].astype(str).str.zfill(4)

    cols = list(df5.columns)
    manifest_df = pd.concat([df5[cols], df2[cols]], ignore_index=True)
    X_all = np.vstack([X5, X2]).astype(np.float32)

    if X_all.ndim != 2 or X_all.shape[1] != 926:
        raise ValueError(f"Expected 926D feature matrix, got {X_all.shape}")
    if not np.isfinite(X_all).all():
        raise ValueError("Combined feature matrix contains NaN or Inf values.")

    return manifest_df, X_all


def build_and_verify_seven_folds(
    manifest_df: pd.DataFrame,
    seed: int = SEED,
) -> Tuple[Dict[int, Dict], Dict]:
    """
    Build 7 identity-disjoint folds and enforce strict actor, pair, video,
    and frame-level disjointness across train/val/test splits.
    """
    norm_df = normalize_target_ids(manifest_df)
    folds = build_identity_disjoint_folds(norm_df, n_folds=7, seed=seed)
    audit = verify_identity_disjoint_folds(folds, norm_df)

    test_groups_seen: List[str] = []
    val_groups_seen: List[str] = []
    for f_num, f_info in folds.items():
        tr = norm_df[f_info["train_mask"]]
        va = norm_df[f_info["val_mask"]]
        te = norm_df[f_info["test_mask"]]

        def _frame_keys(sub: pd.DataFrame) -> set:
            return set(zip(sub["video_id"].astype(str), sub["frame_index"].astype(int)))

        tr_fk, va_fk, te_fk = _frame_keys(tr), _frame_keys(va), _frame_keys(te)
        if (tr_fk & va_fk) or (tr_fk & te_fk) or (va_fk & te_fk):
            raise AssertionError(f"Frame-level overlap detected in fold {f_num}.")

        test_groups_seen.extend(f_info["test_groups"])
        val_groups_seen.extend(f_info["val_groups"])

    if len(set(test_groups_seen)) != 7 or len(set(val_groups_seen)) != 7:
        raise AssertionError("Not all 7 identity groups appeared once in val and once in test.")

    return folds, audit


def prepare_fold_features(
    X_all: np.ndarray,
    X_fft_norm: np.ndarray,
    X_vit_norm: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
) -> Dict[str, object]:
    """Fit StandardScalers strictly on train_mask and transform train/val/test."""
    sc_raw_fft = StandardScaler()
    Xf_raw_tr = sc_raw_fft.fit_transform(X_all[train_mask, :158])
    Xf_raw_va = sc_raw_fft.transform(X_all[val_mask, :158])
    Xf_raw_te = sc_raw_fft.transform(X_all[test_mask, :158])

    sc_raw_vit = StandardScaler()
    Xv_raw_tr = sc_raw_vit.fit_transform(X_all[train_mask, 158:])
    Xv_raw_va = sc_raw_vit.transform(X_all[val_mask, 158:])
    Xv_raw_te = sc_raw_vit.transform(X_all[test_mask, 158:])

    sc_norm_fft = StandardScaler()
    Xf_n_tr = sc_norm_fft.fit_transform(X_fft_norm[train_mask]) / np.sqrt(158.0)
    Xf_n_va = sc_norm_fft.transform(X_fft_norm[val_mask]) / np.sqrt(158.0)
    Xf_n_te = sc_norm_fft.transform(X_fft_norm[test_mask]) / np.sqrt(158.0)

    sc_norm_vit = StandardScaler()
    Xv_n_tr = sc_norm_vit.fit_transform(X_vit_norm[train_mask]) / np.sqrt(768.0)
    Xv_n_va = sc_norm_vit.transform(X_vit_norm[val_mask]) / np.sqrt(768.0)
    Xv_n_te = sc_norm_vit.transform(X_vit_norm[test_mask]) / np.sqrt(768.0)

    Xfus_tr = np.concatenate([Xf_n_tr, Xv_n_tr], axis=1).astype(np.float32)
    Xfus_va = np.concatenate([Xf_n_va, Xv_n_va], axis=1).astype(np.float32)
    Xfus_te = np.concatenate([Xf_n_te, Xv_n_te], axis=1).astype(np.float32)

    return {
        "Xf_raw": (Xf_raw_tr, Xf_raw_va, Xf_raw_te),
        "Xv_raw": (Xv_raw_tr, Xv_raw_va, Xv_raw_te),
        "Xfus": (Xfus_tr, Xfus_va, Xfus_te),
        "scalers": {
            "sc_raw_fft": sc_raw_fft,
            "sc_raw_vit": sc_raw_vit,
            "sc_norm_fft": sc_norm_fft,
            "sc_norm_vit": sc_norm_vit,
        },
    }


def run_seven_group_lopo(
    output_dir: Optional[Path] = None,
    seed: int = SEED,
) -> Dict:
    """Execute the 7-group identity-disjoint LOPO evaluation into an isolated directory."""
    set_seed(seed)
    out_dir = validate_output_dir(output_dir or DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest_df, X_all = load_combined_seven_group_data()
    y_all = manifest_df["label_int"].to_numpy(dtype=np.int64)
    folds, leakage_audit = build_and_verify_seven_folds(manifest_df, seed=seed)

    X_fft_norm, X_vit_norm = normalize_sample_modalities(X_all)

    model_names = ["reg_fft", "reg_vit", "reg_balanced_fusion", "improved_ln_fusion"]
    oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_pred_05: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_pred_y: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_pred_s: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=int) for m in model_names}
    oof_tau_y: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_tau_s: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in model_names}
    oof_fold = np.zeros(len(y_all), dtype=int)

    fold_metric_rows: List[Dict] = []

    for f_num, f_info in folds.items():
        fdir = folds_dir / f"fold_{f_num}"
        ckpt_dir = fdir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        tr = f_info["train_mask"]
        va = f_info["val_mask"]
        te = f_info["test_mask"]
        oof_fold[te] = f_num
        test_grp = ",".join(f_info["test_groups"])

        prep = prepare_fold_features(X_all, X_fft_norm, X_vit_norm, tr, va, te)
        Xf_raw_tr, Xf_raw_va, Xf_raw_te = prep["Xf_raw"]
        Xv_raw_tr, Xv_raw_va, Xv_raw_te = prep["Xv_raw"]
        Xfus_tr, Xfus_va, Xfus_te = prep["Xfus"]

        with open(ckpt_dir / "scalers.pkl", "wb") as spf:
            pickle.dump(prep["scalers"], spf)

        fold_summary: Dict = {
            "fold": f_num,
            "train_groups": f_info["train_groups"],
            "val_groups": f_info["val_groups"],
            "test_groups": f_info["test_groups"],
        }

        for m_key, Xtr_m, Xva_m, Xte_m in [
            ("reg_fft", Xf_raw_tr, Xf_raw_va, Xf_raw_te),
            ("reg_vit", Xv_raw_tr, Xv_raw_va, Xv_raw_te),
            ("reg_balanced_fusion", Xfus_tr, Xfus_va, Xfus_te),
        ]:
            best_c, best_ll, best_clf = None, float("inf"), None
            for c_val in C_GRID:
                clf = LogisticRegression(C=c_val, max_iter=2000, random_state=seed)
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
                fold_metric_rows.append(
                    {
                        "fold": f_num,
                        "identity_group": test_grp,
                        "model": m_key,
                        "threshold_type": thr_type,
                        "tuned_hyperparam": f"C={best_c}",
                        "val_youden_j": j_val,
                        **m,
                    }
                )
            fold_summary[m_key] = {"best_C": best_c, "val_log_loss": float(best_ll), "tau_y": tau_y, "tau_s": tau_s}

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
            fold_metric_rows.append(
                {
                    "fold": f_num,
                    "identity_group": test_grp,
                    "model": m_key,
                    "threshold_type": thr_type,
                    "tuned_hyperparam": f"best_ep={best_ep}",
                    "val_youden_j": j_val_ln,
                    **m,
                }
            )
        fold_summary[m_key] = {"best_epoch": best_ep, "tau_y": tau_y_ln, "tau_s": tau_s_ln}

        with open(fdir / "fold_summary.json", "w", encoding="utf-8") as fsf:
            json.dump(fold_summary, fsf, indent=2)
        with open(fdir / "ln_history.json", "w", encoding="utf-8") as lhf:
            json.dump(ln_hist, lhf, indent=2)

    oof_df = manifest_df.copy()
    oof_df["fold"] = oof_fold
    for m_key in model_names:
        oof_df[f"{m_key}_prob"] = oof_probs[m_key]
        oof_df[f"{m_key}_tau_val"] = oof_tau_y[m_key]
        oof_df[f"{m_key}_tau_shrunk"] = oof_tau_s[m_key]
        oof_df[f"{m_key}_pred_05"] = oof_pred_05[m_key]
        oof_df[f"{m_key}_pred_val"] = oof_pred_y[m_key]
        oof_df[f"{m_key}_pred_shrunk"] = oof_pred_s[m_key]
    oof_df.to_csv(out_dir / "seven_group_oof_predictions.csv", index=False)

    per_fold_df = pd.DataFrame(fold_metric_rows)
    per_fold_df.to_csv(out_dir / "seven_group_per_fold_metrics.csv", index=False)

    summary = {
        "n_frames": int(len(manifest_df)),
        "n_groups": 7,
        "leakage_audit": leakage_audit,
        "pooled_oof_default_05": {
            m: compute_classification_metrics(y_all, oof_probs[m], 0.50) for m in model_names
        },
    }
    with open(out_dir / "seven_group_summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)

    return summary


if __name__ == "__main__":
    run_seven_group_lopo()
