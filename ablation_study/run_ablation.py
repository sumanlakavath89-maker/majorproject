"""
=============================================================================
Ablation Study Orchestrator
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Executes the isolated ablation experiment comparing:
  1. FFT-only (158 features, Azimuthally-Averaged Radial Power Spectrum)
  2. ViT-only (768 features, Vision Transformer Base/16 CLS token embedding)
  3. FFT + ViT Fusion (926 features, Multimodal Concatenation)

Strict Scientific Guarantees:
- Original project model, scalers, and outputs remain completely untouched.
- FFT-only and ViT-only classifiers are trained strictly on training partition data.
- StandardScaler is fitted strictly on training data for each configuration.
- Model selection: lowest validation loss (val_loss) on validation split.
- Threshold calibration: Youden's J statistic computed on validation split only.
- Test split (Pair 866_878, 32 samples) is evaluated only AFTER models and thresholds are frozen.
- Complete metric logging to CSV, JSON, and publication figures.
"""

from __future__ import annotations

import json
import logging
import pickle
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Setup paths
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ablation_study.dataset import (
    FFT_FEATURE_DIM,
    FUSION_FEATURE_DIM,
    VIT_FEATURE_DIM,
    AblationSplitData,
    load_ablation_splits,
)
from ablation_study.models import AblationClassifier
from ablation_study.trainer import AblationTrainer
from ablation_study.visualizer import (
    plot_confusion_matrices_grid,
    plot_metrics_comparison_bar,
    plot_radar_comparison,
    plot_roc_curves_comparison,
    plot_training_loss_curves,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AblationStudy")


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """
    Compute full classification metrics at a specific decision threshold.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.50

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1_score": f1,
        "balanced_accuracy": bal_acc,
        "roc_auc": auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def find_youden_optimal_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Find optimal threshold on validation data using Youden's J statistic.
    J = TPR - FPR = Sensitivity + Specificity - 1
    Returns (best_threshold, best_J, best_sensitivity, best_specificity)
    """
    fpr, tpr, thresholds = roc_curve(y_val, y_val_prob)
    j_scores = tpr - fpr

    # In case of infinite threshold in sklearn, handle cleanly
    valid_mask = np.isfinite(thresholds)
    if not np.any(valid_mask):
        return 0.50, 0.0, 0.50, 0.50

    fpr_v = fpr[valid_mask]
    tpr_v = tpr[valid_mask]
    thresh_v = thresholds[valid_mask]
    j_v = j_scores[valid_mask]

    max_j = np.max(j_v)
    candidate_indices = np.where(np.isclose(j_v, max_j, atol=1e-5))[0]

    # Break ties by choosing threshold closest to 0.50
    dist_to_half = np.abs(thresh_v[candidate_indices] - 0.50)
    best_idx = candidate_indices[np.argmin(dist_to_half)]

    best_thresh = float(np.clip(thresh_v[best_idx], 0.01, 0.99))
    return best_thresh, float(j_v[best_idx]), float(tpr_v[best_idx]), float(1.0 - fpr_v[best_idx])


def run_ablation_pipeline(
    feature_matrix_path: Path,
    original_fusion_checkpoint: Path,
    output_dir: Path,
    artifacts_dir: Optional[Path] = None,
    device: str = "cpu",
    seed: int = 42,
) -> None:
    """
    Full pipeline orchestration.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    output_dir = Path(output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    csv_dir = output_dir / "csv"
    figures_dir = output_dir / "figures"

    for d in [checkpoints_dir, metrics_dir, csv_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("STARTING ABLATION STUDY: FFT vs. ViT vs. Multimodal Fusion")
    logger.info("=" * 80)

    # -------------------------------------------------------------------------
    # 1. Configuration 1: FFT-only (158 features)
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 1: FFT-only Configuration (158 features) ---")
    fft_train, fft_val, fft_test, fft_scaler = load_ablation_splits(
        feature_matrix_path=feature_matrix_path,
        config_name="fft_only",
    )
    # Save training scaler
    fft_scaler_path = checkpoints_dir / "fft_only_scaler.pkl"
    with open(fft_scaler_path, "wb") as f:
        pickle.dump(fft_scaler, f)
    logger.info(f"Saved FFT training scaler to: {fft_scaler_path.name}")

    fft_model = AblationClassifier(
        in_features=FFT_FEATURE_DIM,
        hidden_dims=(128, 64),
        dropout=0.3,
    )
    fft_trainer = AblationTrainer(
        model=fft_model,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=16,
        max_epochs=50,
        patience=10,
        device=device,
        random_seed=seed,
    )
    fft_ckpt_path = checkpoints_dir / "fft_only_checkpoint.pt"
    fft_train_res = fft_trainer.train(
        train_split=fft_train,
        val_split=fft_val,
        checkpoint_save_path=fft_ckpt_path,
        verbose=True,
    )

    # -------------------------------------------------------------------------
    # 2. Configuration 2: ViT-only (768 features)
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 2: ViT-only Configuration (768 features) ---")
    vit_train, vit_val, vit_test, vit_scaler = load_ablation_splits(
        feature_matrix_path=feature_matrix_path,
        config_name="vit_only",
    )
    # Save training scaler
    vit_scaler_path = checkpoints_dir / "vit_only_scaler.pkl"
    with open(vit_scaler_path, "wb") as f:
        pickle.dump(vit_scaler, f)
    logger.info(f"Saved ViT training scaler to: {vit_scaler_path.name}")

    vit_model = AblationClassifier(
        in_features=VIT_FEATURE_DIM,
        hidden_dims=(256, 64),
        dropout=0.3,
    )
    vit_trainer = AblationTrainer(
        model=vit_model,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=16,
        max_epochs=50,
        patience=10,
        device=device,
        random_seed=seed,
    )
    vit_ckpt_path = checkpoints_dir / "vit_only_checkpoint.pt"
    vit_train_res = vit_trainer.train(
        train_split=vit_train,
        val_split=vit_val,
        checkpoint_save_path=vit_ckpt_path,
        verbose=True,
    )

    # -------------------------------------------------------------------------
    # 3. Configuration 3: Fusion (926 features - reuse existing best model)
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 3: Multimodal Fusion Configuration (926 features) ---")
    fusion_train, fusion_val, fusion_test, fusion_scaler = load_ablation_splits(
        feature_matrix_path=feature_matrix_path,
        config_name="fusion",
    )
    logger.info(f"Loading frozen original fusion model from: {original_fusion_checkpoint}")
    fusion_ckpt = torch.load(original_fusion_checkpoint, map_location=device)
    fusion_model = AblationClassifier(
        in_features=FUSION_FEATURE_DIM,
        hidden_dims=(256, 64),
        dropout=0.3,
    )
    fusion_model.load_state_dict(fusion_ckpt["model_state_dict"])
    fusion_model.to(device)
    fusion_model.eval()
    logger.info("[OK] Original fusion model loaded and frozen (zero retraining).")

    # -------------------------------------------------------------------------
    # 4. Validation Threshold Calibration (Youden's J on Validation Split Only)
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 4: Validation-Based Threshold Calibration ---")
    val_probs_fft = fft_model.predict_proba(fft_val.X_scaled, device=device)
    val_probs_vit = vit_model.predict_proba(vit_val.X_scaled, device=device)
    val_probs_fusion = fusion_model.predict_proba(fusion_val.X_scaled, device=device)

    tau_fft, j_fft, sens_fft, spec_fft = find_youden_optimal_threshold(fft_val.y, val_probs_fft)
    tau_vit, j_vit, sens_vit, spec_vit = find_youden_optimal_threshold(vit_val.y, val_probs_vit)
    tau_fusion, j_fusion, sens_fusion, spec_fusion = find_youden_optimal_threshold(fusion_val.y, val_probs_fusion)

    val_thresholds_record = {
        "FFT-only": {
            "optimal_threshold": tau_fft,
            "youden_j": j_fft,
            "val_sensitivity": sens_fft,
            "val_specificity": spec_fft,
        },
        "ViT-only": {
            "optimal_threshold": tau_vit,
            "youden_j": j_vit,
            "val_sensitivity": sens_vit,
            "val_specificity": spec_vit,
        },
        "Fusion": {
            "optimal_threshold": tau_fusion,
            "youden_j": j_fusion,
            "val_sensitivity": sens_fusion,
            "val_specificity": spec_fusion,
        },
    }

    val_thresh_json_path = metrics_dir / "validation_thresholds.json"
    with open(val_thresh_json_path, "w") as f:
        json.dump(val_thresholds_record, f, indent=2)
    logger.info(f"Saved frozen validation thresholds to: {val_thresh_json_path.name}")
    logger.info(f"  FFT-only:  \u03c4* = {tau_fft:.4f} (Val J = {j_fft:.4f})")
    logger.info(f"  ViT-only:  \u03c4* = {tau_vit:.4f} (Val J = {j_vit:.4f})")
    logger.info(f"  Fusion:    \u03c4* = {tau_fusion:.4f} (Val J = {j_fusion:.4f})")

    # -------------------------------------------------------------------------
    # 5. Untouched Test Split Evaluation
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 5: Untouched Test Split Evaluation (Pair 866_878) ---")
    test_probs_fft = fft_model.predict_proba(fft_test.X_scaled, device=device)
    test_probs_vit = vit_model.predict_proba(vit_test.X_scaled, device=device)
    test_probs_fusion = fusion_model.predict_proba(fusion_test.X_scaled, device=device)

    y_test = fft_test.y  # Shared ground truth (32 samples, 16 Real / 16 Deepfake)

    # Evaluate at default threshold (0.50)
    m_fft_def = compute_metrics_at_threshold(y_test, test_probs_fft, threshold=0.50)
    m_vit_def = compute_metrics_at_threshold(y_test, test_probs_vit, threshold=0.50)
    m_fusion_def = compute_metrics_at_threshold(y_test, test_probs_fusion, threshold=0.50)

    # Evaluate at calibrated validation threshold
    m_fft_cal = compute_metrics_at_threshold(y_test, test_probs_fft, threshold=tau_fft)
    m_vit_cal = compute_metrics_at_threshold(y_test, test_probs_vit, threshold=tau_vit)
    m_fusion_cal = compute_metrics_at_threshold(y_test, test_probs_fusion, threshold=tau_fusion)

    # -------------------------------------------------------------------------
    # 6. Build Comparison DataFrames and Export CSVs
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 6: Compiling Records & Exporting CSVs ---")

    comparison_rows = [
        {
            "configuration": "FFT-only",
            "feature_dim": FFT_FEATURE_DIM,
            "threshold_mode": "Default (\u03c4 = 0.50)",
            "threshold": 0.50,
            **m_fft_def,
        },
        {
            "configuration": "FFT-only",
            "feature_dim": FFT_FEATURE_DIM,
            "threshold_mode": f"Calibrated (\u03c4* = {tau_fft:.4f})",
            "threshold": tau_fft,
            **m_fft_cal,
        },
        {
            "configuration": "ViT-only",
            "feature_dim": VIT_FEATURE_DIM,
            "threshold_mode": "Default (\u03c4 = 0.50)",
            "threshold": 0.50,
            **m_vit_def,
        },
        {
            "configuration": "ViT-only",
            "feature_dim": VIT_FEATURE_DIM,
            "threshold_mode": f"Calibrated (\u03c4* = {tau_vit:.4f})",
            "threshold": tau_vit,
            **m_vit_cal,
        },
        {
            "configuration": "FFT + ViT Fusion",
            "feature_dim": FUSION_FEATURE_DIM,
            "threshold_mode": "Default (\u03c4 = 0.50)",
            "threshold": 0.50,
            **m_fusion_def,
        },
        {
            "configuration": "FFT + ViT Fusion",
            "feature_dim": FUSION_FEATURE_DIM,
            "threshold_mode": f"Calibrated (\u03c4* = {tau_fusion:.4f})",
            "threshold": tau_fusion,
            **m_fusion_cal,
        },
    ]

    df_comparison = pd.DataFrame(comparison_rows)
    comparison_csv_path = csv_dir / "ablation_comparison.csv"
    df_comparison.to_csv(comparison_csv_path, index=False)
    logger.info(f"Saved ablation comparison table to: {comparison_csv_path}")

    # Per-sample predictions log
    per_sample_rows = []
    for i, stem in enumerate(fft_test.stems):
        gt = int(y_test[i])
        per_sample_rows.append({
            "stem": stem,
            "pair_id": fft_test.pair_ids[i],
            "ground_truth": gt,
            "ground_truth_label": "Deepfake" if gt == 1 else "Real",
            "fft_prob": float(test_probs_fft[i]),
            "fft_pred_default": int(test_probs_fft[i] >= 0.50),
            "fft_pred_calibrated": int(test_probs_fft[i] >= tau_fft),
            "vit_prob": float(test_probs_vit[i]),
            "vit_pred_default": int(test_probs_vit[i] >= 0.50),
            "vit_pred_calibrated": int(test_probs_vit[i] >= tau_vit),
            "fusion_prob": float(test_probs_fusion[i]),
            "fusion_pred_default": int(test_probs_fusion[i] >= 0.50),
            "fusion_pred_calibrated": int(test_probs_fusion[i] >= tau_fusion),
        })

    df_per_sample = pd.DataFrame(per_sample_rows)
    per_sample_csv_path = csv_dir / "per_sample_predictions.csv"
    df_per_sample.to_csv(per_sample_csv_path, index=False)
    logger.info(f"Saved per-sample test predictions to: {per_sample_csv_path}")

    # Export Full JSON metrics
    full_metrics_export = {
        "test_metrics_default": {
            "FFT-only (158-d)": m_fft_def,
            "ViT-only (768-d)": m_vit_def,
            "FFT + ViT Fusion (926-d)": m_fusion_def,
        },
        "test_metrics_calibrated": {
            "FFT-only (158-d)": m_fft_cal,
            "ViT-only (768-d)": m_vit_cal,
            "FFT + ViT Fusion (926-d)": m_fusion_cal,
        },
        "validation_calibration": val_thresholds_record,
        "training_epochs": {
            "fft_only_best_epoch": fft_train_res["best_epoch"],
            "vit_only_best_epoch": vit_train_res["best_epoch"],
        },
    }
    metrics_json_path = metrics_dir / "ablation_metrics.json"
    with open(metrics_json_path, "w") as f:
        json.dump(full_metrics_export, f, indent=2)
    logger.info(f"Saved complete metrics JSON to: {metrics_json_path}")

    # -------------------------------------------------------------------------
    # 7. Generate Publication Figures
    # -------------------------------------------------------------------------
    logger.info("\n--- Phase 7: Generating Publication Figures ---")

    # 7.1 Metrics bar chart (Default)
    metrics_bar_data_def = {
        "FFT-only (158-d)": m_fft_def,
        "ViT-only (768-d)": m_vit_def,
        "FFT + ViT Fusion (926-d)": m_fusion_def,
    }
    plot_metrics_comparison_bar(
        metrics_by_config=metrics_bar_data_def,
        save_path=figures_dir / "ablation_metrics_bar.png",
        title_suffix="Test Set (Default \u03c4 = 0.50)",
    )

    # 7.2 Metrics bar chart (Calibrated)
    metrics_bar_data_cal = {
        "FFT-only (158-d)": m_fft_cal,
        "ViT-only (768-d)": m_vit_cal,
        "FFT + ViT Fusion (926-d)": m_fusion_cal,
    }
    plot_metrics_comparison_bar(
        metrics_by_config=metrics_bar_data_cal,
        save_path=figures_dir / "ablation_metrics_bar_calibrated.png",
        title_suffix="Test Set (Validation-Calibrated \u03c4*)",
    )

    # 7.3 Overlaid ROC Curves
    fpr_fft, tpr_fft, _ = roc_curve(y_test, test_probs_fft)
    fpr_vit, tpr_vit, _ = roc_curve(y_test, test_probs_vit)
    fpr_fus, tpr_fus, _ = roc_curve(y_test, test_probs_fusion)

    roc_data = {
        "FFT-only (158-d)": (fpr_fft, tpr_fft, m_fft_def["roc_auc"]),
        "ViT-only (768-d)": (fpr_vit, tpr_vit, m_vit_def["roc_auc"]),
        "FFT + ViT Fusion (926-d)": (fpr_fus, tpr_fus, m_fusion_def["roc_auc"]),
    }
    plot_roc_curves_comparison(
        roc_data_by_config=roc_data,
        save_path=figures_dir / "ablation_roc_curves.png",
    )

    # 7.4 Confusion Matrices Grid (1x3 panel)
    cm_fft = confusion_matrix(y_test, (test_probs_fft >= 0.50).astype(int), labels=[0, 1])
    cm_vit = confusion_matrix(y_test, (test_probs_vit >= 0.50).astype(int), labels=[0, 1])
    cm_fus = confusion_matrix(y_test, (test_probs_fusion >= 0.50).astype(int), labels=[0, 1])

    cms = {
        "FFT-only (158-d)": cm_fft,
        "ViT-only (768-d)": cm_vit,
        "FFT + ViT Fusion (926-d)": cm_fus,
    }
    plot_confusion_matrices_grid(
        cms_by_config=cms,
        save_path=figures_dir / "confusion_matrices.png",
    )

    # 7.5 Training loss and validation accuracy curves
    train_histories = {
        "FFT-only (158-d)": fft_train_res["history"],
        "ViT-only (768-d)": vit_train_res["history"],
    }
    plot_training_loss_curves(
        histories=train_histories,
        save_path=figures_dir / "training_loss_curves.png",
    )

    # 7.6 Radar / Spider Chart
    plot_radar_comparison(
        metrics_by_config=metrics_bar_data_def,
        save_path=figures_dir / "radar_comparison.png",
    )

    logger.info("All figures successfully saved to ablation_study/results/figures/.")

    # Copy figures to artifacts directory if provided
    if artifacts_dir:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        for fig_file in figures_dir.glob("*.png"):
            dest = artifacts_dir / fig_file.name
            shutil.copy2(fig_file, dest)
            logger.info(f"Copied {fig_file.name} to artifact directory: {dest}")

    logger.info("=" * 80)
    logger.info("ABLATION STUDY PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)


if __name__ == "__main__":
    FEATURE_MATRIX = PROJECT_ROOT / "outputs" / "fusion" / "fusion_feature_matrix.npz"
    ORIGINAL_FUSION_CKPT = PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
    OUTPUT_DIR = CURRENT_DIR / "results"
    ARTIFACTS_DIR = Path(r"C:\Users\suman\.gemini\antigravity\brain\86286372-bb65-4b57-a709-d86dacd1274e")

    run_ablation_pipeline(
        feature_matrix_path=FEATURE_MATRIX,
        original_fusion_checkpoint=ORIGINAL_FUSION_CKPT,
        output_dir=OUTPUT_DIR,
        artifacts_dir=ARTIFACTS_DIR if ARTIFACTS_DIR.exists() else None,
        device="cpu",
        seed=42,
    )

