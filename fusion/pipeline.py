"""
=============================================================================
Phase 4: Multimodal Fusion Pipeline Orchestrator
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Pipeline Workflow:
1. Load dataset manifest (dataset/manifest.csv).
2. Validate zero source video and pair ID leakage across splits.
3. Build multimodal feature matrix of shape (160, 926).
4. Partition into Train (96), Validation (32), and Test (32) splits.
5. Fit StandardScaler strictly on the training partition only.
6. Initialize and train MultimodalFusionClassifier using AdamW and BCEWithLogitsLoss.
7. Select best checkpoint based strictly on validation performance (saved to best_checkpoint.pt).
8. Restore best checkpoint and evaluate strictly once on the held-out test split.
9. Generate forensic evaluation reports, confusion matrix, ROC curve, and convergence plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from fusion.dataset import (
    EXPECTED_TOTAL_SAMPLES,
    TOTAL_FEATURE_DIM,
    prepare_multimodal_splits,
)
from fusion.evaluator import FusionEvaluator
from fusion.model import MultimodalFusionClassifier
from fusion.trainer import FusionTrainer


def run_fusion_pipeline(
    manifest_path: Path,
    fourier_features_dir: Path,
    vit_features_dir: Path,
    output_dir: Path,
    batch_size: int = 16,
    max_epochs: int = 50,
    patience: int = 10,
    learning_rate: float = 1e-3,
    dropout: float = 0.3,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict:
    """
    Execute the end-to-end Phase 4 multimodal feature fusion pipeline.

    Parameters
    ----------
    manifest_path : Path
        Path to dataset/manifest.csv.
    fourier_features_dir : Path
        Path to outputs/fourier/features.
    vit_features_dir : Path
        Path to outputs/vit/features.
    output_dir : Path
        Path to outputs/fusion.
    batch_size : int
    max_epochs : int
    patience : int
    learning_rate : float
    dropout : float
    device : str
    verbose : bool

    Returns
    -------
    dict
        Structured summary with dataset shapes, validation checkpoint info, and test metrics.
    """
    manifest_path = Path(manifest_path)
    fourier_features_dir = Path(fourier_features_dir)
    vit_features_dir = Path(vit_features_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("\n" + "=" * 76)
        print("PHASE 4: MULTIMODAL FEATURE FUSION & CLASSIFIER TRAINING")
        print("Department of Electronics and Communication Engineering (ECE)")
        print("=" * 76)
        print(f"  Manifest:         {manifest_path}")
        print(f"  Fourier features: {fourier_features_dir}")
        print(f"  ViT features:     {vit_features_dir}")
        print(f"  Output directory: {output_dir}")
        print(f"  Compute device:   {device}")
        print("-" * 76)

    # 1. Dataset loading, matrix assembly, and leakage verification
    train_split, val_split, test_split, scaler = prepare_multimodal_splits(
        manifest_path=manifest_path,
        fourier_features_dir=fourier_features_dir,
        vit_features_dir=vit_features_dir,
        output_dir=output_dir,
        scale_features=True,
    )

    if verbose:
        print("  [OK] Zero data leakage verified (source videos and pairs disjoint across splits).")
        print(f"  [OK] Multimodal feature matrix constructed: shape ({EXPECTED_TOTAL_SAMPLES}, {TOTAL_FEATURE_DIM})")
        print(f"       - Fourier Radial Power Spectrum: 158 frequency bins")
        print(f"       - Vision Transformer [CLS] token: 768 spatial dimensions")
        print(f"       - Total feature length: 158 + 768 = 926")
        print(f"  [OK] Train split: {len(train_split)} samples ({train_split.class_counts})")
        print(f"  [OK] Val split:   {len(val_split)} samples ({val_split.class_counts})")
        print(f"  [OK] Test split:  {len(test_split)} samples ({test_split.class_counts})")
        print("  [OK] Feature scaler fitted strictly on train split only.")

    # 2. Model initialization
    model = MultimodalFusionClassifier(
        in_features=TOTAL_FEATURE_DIM,
        hidden_dims=(256, 64),
        dropout=dropout,
    )

    # 3. Model training & validation-based checkpoint selection
    # NOTE: test_split is strictly NOT passed to the trainer!
    trainer = FusionTrainer(
        model=model,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        device=device,
        random_seed=42,
    )

    training_result = trainer.train(
        train_split=train_split,
        val_split=val_split,
        checkpoints_dir=checkpoints_dir,
        verbose=verbose,
    )

    best_checkpoint_path = Path(training_result["best_checkpoint_path"])

    # 4. Strictly isolated test set evaluation (AFTER model selection is completed)
    evaluator = FusionEvaluator(
        checkpoint_path=best_checkpoint_path,
        device=device,
    )

    evaluation_result = evaluator.evaluate(
        test_split=test_split,
        output_dir=output_dir,
        training_history=training_result["history"],
        save_plots=True,
        verbose=verbose,
    )

    # 5. Compile and persist master summary
    pipeline_summary = {
        "phase": "Phase 4 - Multimodal Feature Fusion",
        "status": "COMPLETED",
        "dataset": {
            "total_samples": EXPECTED_TOTAL_SAMPLES,
            "feature_dim": TOTAL_FEATURE_DIM,
            "matrix_shape": [EXPECTED_TOTAL_SAMPLES, TOTAL_FEATURE_DIM],
            "train_samples": len(train_split),
            "val_samples": len(val_split),
            "test_samples": len(test_split),
            "split_pairs": {
                "train": sorted(list(set(train_split.pair_ids))),
                "val": sorted(list(set(val_split.pair_ids))),
                "test": sorted(list(set(test_split.pair_ids))),
            },
            "zero_leakage_verified": True,
        },
        "model_selection": {
            "best_checkpoint": str(best_checkpoint_path),
            "best_epoch": training_result["best_epoch"],
            "best_val_metrics": training_result["best_val_metrics"],
        },
        "test_evaluation": evaluation_result["metrics"],
        "artifacts": {
            "feature_matrix": str(output_dir / "fusion_feature_matrix.npz"),
            "best_checkpoint": str(best_checkpoint_path),
            "test_metrics_json": evaluation_result["metrics_path"],
            "evaluation_report_json": evaluation_result["report_path"],
            "figures": evaluation_result["plots"],
        },
    }

    summary_path = output_dir / "fusion_pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_summary, f, indent=4)

    if verbose:
        print(f"  [OK] Pipeline summary saved to: {summary_path}")

    return pipeline_summary
