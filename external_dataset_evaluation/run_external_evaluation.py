"""
Frozen External Dataset Evaluation Pipeline (Zero Retraining, Fixed tau = 0.50).

Evaluates existing frozen models on external benchmarks (Celeb-DF, DFDC, DeeperForensics-1.0):
  - legacy               : Phase 4 MultimodalFusionClassifier (best_checkpoint.pt + scaler.pkl)
  - mild_70_30           : 5-fold BalancedLayerNormFusionMLP ensemble (mean sigmoid probability)
  - fft_dom_vit25        : 5-fold BalancedLayerNormFusionMLP ensemble (mean sigmoid probability)
  - improved_ln_fusion   : 5-fold BalancedLayerNormFusionMLP ensemble (mean sigmoid probability)
  - full_60_40           : 5-fold BalancedLayerNormFusionMLP ensemble (mean sigmoid probability)
  - vit_scale_residual   : 5-fold BalancedLayerNormFusionMLP ensemble (mean sigmoid probability)

Generates standardized CSV reports in `external_dataset_evaluation/results/`:
  - external_frame_predictions.csv
  - external_video_predictions.csv
  - external_summary_metrics.csv
  - external_perturbation_breakdown.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import trim_mean
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

EXT_EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXT_EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.run_degradation_aware_lopo import prepare_balanced_matrix
from external_dataset_evaluation.dataset_adapters import ADAPTER_REGISTRY, verify_external_integrity
from external_dataset_evaluation.extract_external_features import extract_external_dataset_features
from fusion.model import MultimodalFusionClassifier
from improved_lopo_evaluation.run_improved_lopo import BalancedLayerNormFusionMLP
from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ExternalEvaluation")

DEFAULT_MODELS = ["legacy", "mild_70_30", "fft_dom_vit25", "improved_ln_fusion"]
ALL_SUPPORTED_MODELS = ["legacy", "mild_70_30", "fft_dom_vit25", "improved_ln_fusion", "full_60_40", "vit_scale_residual"]
AGG_METHODS = ["mean", "median", "trimmed_mean"]
FIXED_THRESHOLD = 0.50


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc_bin = float(np.mean(y_true[mask]))
        conf_bin = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = FIXED_THRESHOLD,
    detection_coverage: float = 1.0,
) -> Dict[str, float]:
    """Compute complete classification, AUC, error-rate, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    spec = tn / max(tn + fp, 1)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    has_both = len(np.unique(y_true)) == 2
    auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    ap = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")

    return {
        "n_videos": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "detection_coverage": round(float(detection_coverage), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": ap,
        "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) > 0 else float("nan"),
        "ece_10bin": compute_ece(y_true, y_prob, n_bins=10),
    }


def prepare_vit_scale_residual_geometry(
    geom_raw: np.ndarray,
    is_log_area: Optional[bool] = None,
) -> np.ndarray:
    """
    Convert raw [bbox_area, bbox_aspect] to training-time [log_bbox_area, bbox_aspect]
    matching `run_vit_debiasing_fusion.py`, without double-logging already-logged inputs.
    """
    geom = np.asarray(geom_raw, dtype=np.float32).copy()
    if geom.ndim != 2 or geom.shape[1] < 2:
        raise ValueError(f"Expected geom_raw shape (N, >=2), got {geom.shape}")
    if is_log_area is True:
        return geom
    if is_log_area is False or (len(geom) > 0 and np.any(geom[:, 0] > 25.0)):
        geom[:, 0] = np.log(np.maximum(geom[:, 0], 1.0))
    return geom


def predict_frozen_model(
    model_name: str,
    X_raw: np.ndarray,
    geom_raw: np.ndarray,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, np.ndarray]:
    """Run frozen inference on (N, 926) features without retraining or threshold tuning."""
    if model_name == "legacy":
        ckpt_path = project_root / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        scaler_path = project_root / "outputs" / "fusion" / "checkpoints" / "scaler.pkl"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        model = MultimodalFusionClassifier(
            in_features=int(ck.get("in_features", 926)),
            hidden_dims=tuple(ck.get("hidden_dims", (256, 64))),
            dropout=float(ck.get("dropout", 0.3)),
        )
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        X_in = scaler.transform(X_raw).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.from_numpy(X_in)).squeeze(-1).numpy()
            probs = 1.0 / (1.0 + np.exp(-logits))
        return {"prob": probs.astype(np.float64), "logit": logits.astype(np.float64), "fold_std": np.zeros_like(probs)}

    fold_probs: List[np.ndarray] = []
    fold_logits: List[np.ndarray] = []

    for fold in range(1, 6):
        if model_name in ("mild_70_30", "full_60_40"):
            base = project_root / "clean_degradation_balanced_evaluation" / "folds" / model_name / f"fold_{fold}" / "checkpoints"
            ckpt_path = base / "model.pt"
            with open(base / "scalers.pkl", "rb") as f:
                sc = pickle.load(f)
            X_in = prepare_balanced_matrix(X_raw, sc["sc_fft"], sc["sc_vit"])
        elif model_name == "improved_ln_fusion":
            base = project_root / "improved_lopo_evaluation" / "folds" / f"fold_{fold}" / "checkpoints"
            ckpt_path = base / "improved_ln_fusion.pt"
            with open(base / "scalers.pkl", "rb") as f:
                sc = pickle.load(f)
            X_in = prepare_balanced_matrix(X_raw, sc["sc_norm_fft"], sc["sc_norm_vit"])
        elif model_name in ("fft_dom_vit25", "vit_scale_residual"):
            base = project_root / "vit_debiasing_fusion_experiment" / "folds" / model_name / f"fold_{fold}"
            ckpt_path = base / "model.pt"

            class _PipelineUnpickler(pickle.Unpickler):
                def find_class(self, module: str, name: str):
                    if module == "__main__" and name == "FeatureTransformPipeline":
                        return FeatureTransformPipeline
                    return super().find_class(module, name)

            with open(base / "pipeline.pkl", "rb") as f:
                pipe = _PipelineUnpickler(f).load()
            geom_in = prepare_vit_scale_residual_geometry(geom_raw) if model_name == "vit_scale_residual" else geom_raw
            X_in = pipe.transform(X_raw, geom_in)
        else:
            raise ValueError(f"Unsupported model '{model_name}'. Expected one of {ALL_SUPPORTED_MODELS}.")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = BalancedLayerNormFusionMLP(ck["in_features"], ck["hidden_dims"], dropout=0.35)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        with torch.no_grad():
            lg = model(torch.from_numpy(X_in)).squeeze(-1).numpy()
            pr = 1.0 / (1.0 + np.exp(-lg))
        fold_logits.append(lg.astype(np.float64))
        fold_probs.append(pr.astype(np.float64))

    stacked_probs = np.vstack(fold_probs)
    stacked_logits = np.vstack(fold_logits)
    return {
        "prob": np.mean(stacked_probs, axis=0),
        "logit": np.mean(stacked_logits, axis=0),
        "fold_std": np.std(stacked_probs, axis=0),
    }


def aggregate_video_predictions(
    frame_preds_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    models: List[str],
    threshold: float = FIXED_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate frame probabilities to video-level predictions and compute summary tables."""
    video_rows: List[Dict] = []
    group_cols = ["dataset_name", "subset_split", "video_id", "pair_or_subject_id", "label_int", "class_label", "perturbation_tag"]

    for keys, grp in frame_preds_df.groupby(group_cols, sort=False):
        ds_name, split_name, vid_id, subj_id, y_int, cls_lbl, pert_tag = keys
        for model_name in models:
            probs = grp[f"prob_{model_name}"].to_numpy(dtype=np.float64)
            agg_vals = {
                "mean": float(np.mean(probs)),
                "median": float(np.median(probs)),
                "trimmed_mean": float(trim_mean(probs, proportiontocut=0.10)) if len(probs) >= 5 else float(np.mean(probs)),
            }
            for agg_name, vprob in agg_vals.items():
                video_rows.append({
                    "dataset_name": ds_name,
                    "subset_split": split_name,
                    "video_id": vid_id,
                    "pair_or_subject_id": subj_id,
                    "label_int": int(y_int),
                    "class_label": cls_lbl,
                    "perturbation_tag": pert_tag,
                    "n_frames_detected": int(len(probs)),
                    "model": model_name,
                    "aggregation": agg_name,
                    "video_prob": vprob,
                    "video_pred": int(vprob >= threshold),
                })

    video_df = pd.DataFrame(video_rows)
    summary_rows: List[Dict] = []
    pert_rows: List[Dict] = []

    for (ds_name, model_name, agg_name), sub in video_df.groupby(["dataset_name", "model", "aggregation"]):
        ds_audit = audit_df[audit_df["dataset_name"] == ds_name]
        cov = float((ds_audit["frames_detected"] > 0).mean()) if not ds_audit.empty else 1.0
        m = compute_binary_metrics(sub["label_int"].to_numpy(), sub["video_prob"].to_numpy(), threshold, cov)
        summary_rows.append({"dataset_name": ds_name, "model": model_name, "aggregation": agg_name, **m})

    for (ds_name, pert_tag, model_name, agg_name), sub in video_df.groupby(
        ["dataset_name", "perturbation_tag", "model", "aggregation"]
    ):
        ds_audit = audit_df[(audit_df["dataset_name"] == ds_name) & (audit_df["perturbation_tag"] == pert_tag)]
        cov = float((ds_audit["frames_detected"] > 0).mean()) if not ds_audit.empty else 1.0
        m = compute_binary_metrics(sub["label_int"].to_numpy(), sub["video_prob"].to_numpy(), threshold, cov)
        pert_rows.append({
            "dataset_name": ds_name,
            "perturbation_tag": pert_tag,
            "model": model_name,
            "aggregation": agg_name,
            **m,
        })

    return video_df, pd.DataFrame(summary_rows), pd.DataFrame(pert_rows)


def run_evaluation_pipeline(
    dataset_specs: List[tuple[str, Path]],
    models: Optional[List[str]] = None,
    max_videos: Optional[int] = None,
    output_dir: Optional[Path] = None,
    force_recompute: bool = False,
) -> Dict[str, Path]:
    """Run the full frozen external dataset evaluation pipeline end-to-end."""
    out_dir = Path(output_dir) if output_dir else EXT_EVAL_DIR
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    selected_models = models or DEFAULT_MODELS

    manifests: List[pd.DataFrame] = []
    for ds_name, ds_root in dataset_specs:
        if ds_name not in ADAPTER_REGISTRY:
            raise ValueError(f"Unknown external dataset '{ds_name}'. Supported: {list(ADAPTER_REGISTRY)}")
        adapter = ADAPTER_REGISTRY[ds_name](ds_root)
        manifests.append(adapter.build_manifest(max_videos=max_videos))

    manifest_df = pd.concat(manifests, ignore_index=True)
    manifest_path = res_dir / "video_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    ffpp_audit = PROJECT_ROOT / "video_level_robustness_evaluation" / "integrity_and_leakage_audit.json"
    integrity = verify_external_integrity(manifest_df, ffpp_audit_path=ffpp_audit)
    integrity_path = res_dir / "external_integrity_audit.json"
    integrity_path.write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if not integrity["is_leak_free"]:
        raise RuntimeError(f"External integrity audit failed: {integrity}")

    frames_df, X_raw, geom_raw, audit_df = extract_external_dataset_features(
        manifest_df, output_dir=out_dir, force_recompute=force_recompute
    )
    if len(frames_df) == 0:
        raise RuntimeError("Zero faces detected across all external videos; cannot evaluate.")

    frame_preds_df = frames_df.copy()
    for model_name in selected_models:
        logger.info("Running frozen inference for model=%s on %d frames", model_name, len(X_raw))
        out = predict_frozen_model(model_name, X_raw, geom_raw)
        frame_preds_df[f"prob_{model_name}"] = out["prob"]
        frame_preds_df[f"logit_{model_name}"] = out["logit"]
        frame_preds_df[f"fold_std_{model_name}"] = out["fold_std"]

    frame_path = res_dir / "external_frame_predictions.csv"
    frame_preds_df.to_csv(frame_path, index=False)

    video_df, summary_df, pert_df = aggregate_video_predictions(frame_preds_df, audit_df, selected_models)
    video_path = res_dir / "external_video_predictions.csv"
    summary_path = res_dir / "external_summary_metrics.csv"
    pert_path = res_dir / "external_perturbation_breakdown.csv"

    video_df.to_csv(video_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    pert_df.to_csv(pert_path, index=False)

    return {
        "manifest": manifest_path,
        "integrity_audit": integrity_path,
        "frame_predictions": frame_path,
        "video_predictions": video_path,
        "summary_metrics": summary_path,
        "perturbation_breakdown": pert_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen External Dataset Evaluation Pipeline")
    parser.add_argument("--celeb-df-dir", type=str, default=None, help="Path to local Celeb-DF root directory")
    parser.add_argument("--dfdc-dir", type=str, default=None, help="Path to local DFDC root directory")
    parser.add_argument("--deeperforensics-dir", type=str, default=None, help="Path to local DeeperForensics-1.0 root")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=ALL_SUPPORTED_MODELS)
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap per dataset for smoke runs")
    parser.add_argument("--force-recompute", action="store_true", help="Re-extract features even if cached")
    args = parser.parse_args()

    specs: List[tuple[str, Path]] = []
    if args.celeb_df_dir:
        specs.append(("celeb_df", Path(args.celeb_df_dir)))
    if args.dfdc_dir:
        specs.append(("dfdc", Path(args.dfdc_dir)))
    if args.deeperforensics_dir:
        specs.append(("deeperforensics", Path(args.deeperforensics_dir)))

    if not specs:
        parser.error("Provide at least one dataset path (--celeb-df-dir, --dfdc-dir, or --deeperforensics-dir).")

    outputs = run_evaluation_pipeline(
        dataset_specs=specs,
        models=args.models,
        max_videos=args.max_videos,
        force_recompute=args.force_recompute,
    )
    for k, v in outputs.items():
        logger.info("Saved %s -> %s", k, v)


if __name__ == "__main__":
    main()
