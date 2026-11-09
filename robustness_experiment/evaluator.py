"""
=============================================================================
Robustness Experiment: Evaluation Engine
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module executes systematic robustness evaluation by:
  1. Loading the 32 unseen FaceForensics++ test images from dataset/manifest.csv.
  2. Loading the existing trained checkpoint (best_checkpoint.pt) and scaler (scaler.pkl)
     via DeepfakePredictor (completely untouched, zero retraining).
  3. Applying each robustness augmentation condition to the test images.
  4. Saving all generated augmented images to disk under results/augmented_images/.
  5. Running inference through the 926-d multimodal feature extractor and MLP classifier.
  6. Calculating quantitative performance metrics:
     - Accuracy
     - Precision
     - Recall (Sensitivity)
     - Specificity
     - F1-Score
     - Area Under ROC Curve (ROC-AUC)
     - Confusion Matrix (TN, FP, FN, TP)
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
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

from inference.predictor import DeepfakePredictor
from robustness_experiment.augmentations import (
    AugmentationCondition,
    get_standard_conditions,
)

logger = logging.getLogger(__name__)


def load_test_manifest(
    manifest_path: Union[Path, str],
    project_root: Union[Path, str],
) -> List[Dict[str, Any]]:
    """
    Load test split records from the dataset manifest CSV.

    Parameters
    ----------
    manifest_path : Path or str
        Path to dataset/manifest.csv.
    project_root : Path or str
        Path to the DeepfakeDetection root directory.

    Returns
    -------
    List[Dict[str, Any]]
        List of test records with resolved absolute image paths.
    """
    manifest_path = Path(manifest_path)
    project_root = Path(project_root)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")

    records = []
    with open(manifest_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split", "").lower() == "test":
                rel_img = row["image_path"].replace("\\", "/")
                full_path = project_root / rel_img
                records.append({
                    "stem": row["stem"],
                    "class_label": row["class_label"],
                    "true_label": 1 if row["class_label"] == "deepfake" else 0,
                    "image_path": full_path,
                    "relative_path": rel_img,
                    "pair_id": row.get("pair_id", "unknown"),
                    "frame_index": int(row.get("frame_index", -1)),
                })

    if not records:
        raise ValueError(f"No test records found in {manifest_path}")

    logger.info("Loaded %d test samples from %s", len(records), manifest_path)
    return records


class RobustnessEvaluator:
    """
    Robustness evaluation runner for deepfake detection models.
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        test_records: List[Dict[str, Any]],
        results_dir: Union[Path, str],
        seed: int = 42,
    ) -> None:
        self.predictor = predictor
        self.test_records = test_records
        self.results_dir = Path(results_dir)
        self.seed = seed

        # Output sub-directories
        self.augmented_images_dir = self.results_dir / "augmented_images"
        self.metrics_dir = self.results_dir / "metrics"
        self.csv_dir = self.results_dir / "csv"
        self.graphs_dir = self.results_dir / "graphs"

        for d in (self.augmented_images_dir, self.metrics_dir, self.csv_dir, self.graphs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.conditions = get_standard_conditions(seed=self.seed)

    def evaluate_condition(
        self,
        condition: AugmentationCondition,
        save_images: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Evaluate all test samples under a specific augmentation condition.

        Parameters
        ----------
        condition : AugmentationCondition
            Robustness augmentation to test.
        save_images : bool
            Whether to save augmented images to results/augmented_images/.

        Returns
        -------
        metrics : Dict[str, Any]
            Calculated accuracy, precision, recall, specificity, F1, ROC-AUC, etc.
        sample_results : List[Dict[str, Any]]
            Per-sample predictions and metadata.
        """
        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[float] = []
        sample_results: List[Dict[str, Any]] = []

        cond_img_dir = self.augmented_images_dir / condition.name
        if save_images:
            (cond_img_dir / "real").mkdir(parents=True, exist_ok=True)
            (cond_img_dir / "deepfake").mkdir(parents=True, exist_ok=True)

        for record in self.test_records:
            img_path = record["image_path"]
            if not img_path.exists():
                raise FileNotFoundError(f"Test image not found: {img_path}")

            orig_img = Image.open(img_path).convert("RGB")

            # Apply augmentation
            aug_img = condition.func(orig_img) if condition.func is not None else orig_img

            # Save augmented image
            saved_aug_path = None
            if save_images:
                ext = "png"
                out_path = cond_img_dir / record["class_label"] / f"{record['stem']}_{condition.name}.{ext}"
                aug_img.save(out_path)
                saved_aug_path = str(out_path)

            # Predict using existing predictor (extracts 926-d vector -> scaler -> MLP)
            pred_res = self.predictor.predict_face_crop(aug_img)

            true_lbl = record["true_label"]
            prob = float(pred_res["score"])
            pred_lbl = 1 if prob >= self.predictor.threshold else 0
            correct = (pred_lbl == true_lbl)

            y_true.append(true_lbl)
            y_pred.append(pred_lbl)
            y_prob.append(prob)

            sample_results.append({
                "stem": record["stem"],
                "condition": condition.name,
                "category": condition.category,
                "severity": condition.severity,
                "true_label": true_lbl,
                "class_label": record["class_label"],
                "pred_label": pred_lbl,
                "pred_class": "DEEPFAKE" if pred_lbl == 1 else "REAL",
                "prob_deepfake": prob,
                "raw_logit": pred_res.get("raw_logit", 0.0),
                "correct": correct,
                "fft_energy_mean": pred_res.get("fft_energy_mean", 0.0),
                "vit_norm": pred_res.get("vit_norm", 0.0),
                "saved_image_path": saved_aug_path,
            })

        y_true_arr = np.array(y_true, dtype=int)
        y_pred_arr = np.array(y_pred, dtype=int)
        y_prob_arr = np.array(y_prob, dtype=float)

        # Calculate metrics
        acc = float(accuracy_score(y_true_arr, y_pred_arr))
        prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

        # Confusion Matrix: tn, fp, fn, tp
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # ROC-AUC
        try:
            auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        except Exception:
            auc = 0.50

        # ROC Curve points
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)

        metrics = {
            "condition": condition.name,
            "category": condition.category,
            "severity": condition.severity,
            "display_name": condition.display_name,
            "description": condition.description,
            "sample_count": len(y_true),
            "num_real": int(np.sum(y_true_arr == 0)),
            "num_deepfake": int(np.sum(y_true_arr == 1)),
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "specificity": spec,
            "f1_score": f1,
            "roc_auc": auc,
            "balanced_accuracy": bal_acc,
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            },
            "roc_curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist(),
            },
            "mean_score_real": float(np.mean(y_prob_arr[y_true_arr == 0])),
            "mean_score_deepfake": float(np.mean(y_prob_arr[y_true_arr == 1])),
        }

        return metrics, sample_results

    def run_all(
        self,
        save_images: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute robustness experiments over all defined conditions.

        Returns
        -------
        Dict[str, Any]
            Complete summary of all conditions, category aggregates, and file exports.
        """
        all_metrics: Dict[str, Any] = {}
        all_samples: List[Dict[str, Any]] = []

        print("\n" + "=" * 76)
        print("  ROBUSTNESS EXPERIMENT EXECUTION")
        print("  Testing FFT + ViT Model Against Visual Corruptions")
        print("=" * 76)
        print(f"  Test samples:     {len(self.test_records)} (FaceForensics++ c23 test pair)")
        print(f"  Results directory: {self.results_dir}")
        print(f"  Decision threshold: {self.predictor.threshold:.2f}")
        print(f"  Conditions to test: {len(self.conditions)}")
        print("-" * 76)

        for key, cond in self.conditions.items():
            print(f"  * Testing condition: {cond.display_name} ...", end="", flush=True)
            cond_metrics, cond_samples = self.evaluate_condition(cond, save_images=save_images)
            all_metrics[key] = cond_metrics
            all_samples.extend(cond_samples)
            print(f" -> Acc: {cond_metrics['accuracy']:.4f} | Recall: {cond_metrics['recall']:.4f} | "
                  f"F1: {cond_metrics['f1_score']:.4f} | ROC-AUC: {cond_metrics['roc_auc']:.4f}")

        # Compute Category Averages (combining mild & severe for each of the 4 requested types)
        categories = ["low_resolution", "jpeg_compression", "gaussian_noise", "blur"]
        category_summaries: Dict[str, Dict[str, float]] = {}

        for cat in categories:
            cat_metrics = [m for m in all_metrics.values() if m["category"] == cat]
            if cat_metrics:
                category_summaries[cat] = {
                    "mean_accuracy": float(np.mean([m["accuracy"] for m in cat_metrics])),
                    "mean_precision": float(np.mean([m["precision"] for m in cat_metrics])),
                    "mean_recall": float(np.mean([m["recall"] for m in cat_metrics])),
                    "mean_specificity": float(np.mean([m["specificity"] for m in cat_metrics])),
                    "mean_f1_score": float(np.mean([m["f1_score"] for m in cat_metrics])),
                    "mean_roc_auc": float(np.mean([m["roc_auc"] for m in cat_metrics])),
                }

        # Save Metrics JSON
        metrics_json_path = self.metrics_dir / "robustness_metrics.json"
        summary_payload = {
            "experiment": "Deepfake Detection Robustness Analysis (FFT + ViT)",
            "model_checkpoint": str(self.predictor.checkpoint_path),
            "scaler_path": str(self.predictor.scaler_path),
            "decision_threshold": self.predictor.threshold,
            "test_sample_count": len(self.test_records),
            "baseline_metrics": all_metrics.get("baseline", {}),
            "conditions": all_metrics,
            "category_summaries": category_summaries,
        }
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=4)

        # Save Per-Sample Predictions CSV & Full Metrics Comparison CSV
        self._export_csvs(all_metrics, all_samples)

        print("-" * 76)
        print(f"  [OK] Saved JSON metrics: {metrics_json_path}")
        print(f"  [OK] Saved CSV reports:  {self.csv_dir / 'robustness_comparison.csv'}")
        print(f"  [OK] Saved sample data:  {self.csv_dir / 'per_sample_predictions.csv'}")

        return summary_payload

    def _export_csvs(
        self,
        all_metrics: Dict[str, Any],
        all_samples: List[Dict[str, Any]],
    ) -> None:
        """Export metrics and sample predictions to formatted CSV tables."""
        # 1. Comparison table CSV
        rows = []
        for key, m in all_metrics.items():
            cm = m["confusion_matrix"]
            rows.append({
                "Condition Key": key,
                "Category": m["category"],
                "Severity": m["severity"],
                "Display Name": m["display_name"],
                "Accuracy": f"{m['accuracy']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "Specificity": f"{m['specificity']:.4f}",
                "F1-Score": f"{m['f1_score']:.4f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "Balanced Accuracy": f"{m['balanced_accuracy']:.4f}",
                "True Negatives": cm["true_negative"],
                "False Positives": cm["false_positive"],
                "False Negatives": cm["false_negative"],
                "True Positives": cm["true_positive"],
                "Mean Score Real": f"{m['mean_score_real']:.4f}",
                "Mean Score Deepfake": f"{m['mean_score_deepfake']:.4f}",
            })

        df_comp = pd.DataFrame(rows)
        df_comp.to_csv(self.csv_dir / "robustness_comparison.csv", index=False)

        # 2. Per-sample predictions CSV
        df_samples = pd.DataFrame(all_samples)
        df_samples.to_csv(self.csv_dir / "per_sample_predictions.csv", index=False)

