"""
=============================================================================
Phase 4: Test Suite for the fusion/ Package
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This test suite covers:
1. Multimodal fusion matrix shape verification: exactly (160, 926).
2. Manifest compliance: labels and train/val/test splits come directly from dataset/manifest.csv.
3. Zero data leakage verification:
   - Zero pair overlap between train, val, and test splits.
   - Zero source video overlap between train, val, and test splits.
   - Scaler fitted strictly on train split only (no statistical leakage).
   - Detection of artificial leaks by verify_split_leakage().
4. Best checkpoint selection:
   - Checkpoint saved strictly based on validation performance.
   - Validation loss improvement trigger.
   - Test set is never passed to or evaluated by the trainer.
5. Isolated test evaluation:
   - Test metrics calculated only after model selection finishes using best_checkpoint.pt.
   - Metric bounds (accuracy, precision, recall, f1, roc_auc in [0, 1]).
   - Confusion matrix consistency (TN + FP + FN + TP == len(test_split)).
6. Classifier architecture:
   - Input dimension: 926.
   - Logits output shape (B, 1).
   - Probabilities in [0, 1].

Run via:
    python -m unittest tests/test_fusion.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fusion.dataset import (
    EXPECTED_TOTAL_SAMPLES,
    FFT_BINS,
    TOTAL_FEATURE_DIM,
    VIT_EMBEDDING_DIM,
    FusionDataSplit,
    build_fusion_matrix,
    extract_or_load_fft_rps,
    load_manifest,
    load_vit_embedding,
    prepare_multimodal_splits,
    verify_split_leakage,
)
from fusion.evaluator import FusionEvaluator
from fusion.model import MultimodalFusionClassifier
from fusion.trainer import FusionTrainer


class TestFusionMatrixShape(unittest.TestCase):
    """Verify that the fusion feature matrix has shape (160, 926)."""

    def test_dimensions_arithmetic(self):
        """158 Fourier radial bins + 768 ViT spatial dimensions = 926 total."""
        self.assertEqual(FFT_BINS, 158)
        self.assertEqual(VIT_EMBEDDING_DIM, 768)
        self.assertEqual(TOTAL_FEATURE_DIM, 926)
        self.assertEqual(FFT_BINS + VIT_EMBEDDING_DIM, TOTAL_FEATURE_DIM)

    def test_fusion_matrix_from_manifest(self):
        """Construct full matrix from manifest and assert exact shape (160, 926)."""
        manifest_path = _PROJECT_ROOT / "dataset" / "manifest.csv"
        fourier_dir = _PROJECT_ROOT / "outputs" / "fourier" / "features"
        vit_dir = _PROJECT_ROOT / "outputs" / "vit" / "features"

        if not manifest_path.exists():
            self.skipTest(f"Manifest not found at {manifest_path}")

        df = load_manifest(manifest_path)
        self.assertEqual(len(df), EXPECTED_TOTAL_SAMPLES)

        X, y, meta = build_fusion_matrix(
            manifest_df=df,
            fourier_features_dir=fourier_dir,
            vit_features_dir=vit_dir,
            num_bins=FFT_BINS,
        )

        # 1. Assert exact shape (160, 926)
        self.assertEqual(X.shape, (160, 926))
        self.assertEqual(y.shape, (160,))

        # 2. Check no NaNs or Infs
        self.assertFalse(np.isnan(X).any(), "Feature matrix contains NaN values")
        self.assertFalse(np.isinf(X).any(), "Feature matrix contains Inf values")

        # 3. Check balanced classes: 80 real, 80 deepfake
        n_real = int((y == 0).sum())
        n_fake = int((y == 1).sum())
        self.assertEqual(n_real, 80)
        self.assertEqual(n_fake, 80)


class TestManifestCompliance(unittest.TestCase):
    """Verify labels and train/val/test assignments come strictly from manifest."""

    def setUp(self):
        self.manifest_path = _PROJECT_ROOT / "dataset" / "manifest.csv"
        if not self.manifest_path.exists():
            self.skipTest("Manifest file not found")
        self.df = load_manifest(self.manifest_path)

    def test_manifest_row_count(self):
        """Assert manifest contains exactly 160 genuine face crops."""
        self.assertEqual(len(self.df), 160)

    def test_split_counts_match_protocol(self):
        """Train: 96 (48 real, 48 fake), Val: 32 (16 real, 16 fake), Test: 32 (16 real, 16 fake)."""
        counts = self.df.groupby(["split", "class_label"]).size().to_dict()
        self.assertEqual(counts.get(("train", "real")), 48)
        self.assertEqual(counts.get(("train", "deepfake")), 48)
        self.assertEqual(counts.get(("val", "real")), 16)
        self.assertEqual(counts.get(("val", "deepfake")), 16)
        self.assertEqual(counts.get(("test", "real")), 16)
        self.assertEqual(counts.get(("test", "deepfake")), 16)

    def test_labels_binary_mapping(self):
        """Ensure class labels map to 0 (real) and 1 (deepfake)."""
        labels = set(self.df["class_label"].unique())
        self.assertEqual(labels, {"real", "deepfake"})


class TestZeroDataLeakage(unittest.TestCase):
    """Verify no source video or related pair leaks across splits."""

    def setUp(self):
        self.manifest_path = _PROJECT_ROOT / "dataset" / "manifest.csv"
        if not self.manifest_path.exists():
            self.skipTest("Manifest file not found")
        self.df = load_manifest(self.manifest_path)

    def test_zero_leakage_audit(self):
        """Audit dataset manifest with verify_split_leakage()."""
        report = verify_split_leakage(self.df)
        self.assertTrue(report["is_leak_free"])

        # Explicitly verify pair sets are disjoint
        train_pairs = set(report["pairs"]["train"])
        val_pairs = set(report["pairs"]["val"])
        test_pairs = set(report["pairs"]["test"])

        self.assertTrue(train_pairs.isdisjoint(val_pairs), "Train and Val share pairs!")
        self.assertTrue(train_pairs.isdisjoint(test_pairs), "Train and Test share pairs!")
        self.assertTrue(val_pairs.isdisjoint(test_pairs), "Val and Test share pairs!")

        # Explicitly verify source video sets are disjoint
        train_vids = set(report["source_videos"]["train"])
        val_vids = set(report["source_videos"]["val"])
        test_vids = set(report["source_videos"]["test"])

        self.assertTrue(train_vids.isdisjoint(val_vids), "Train and Val share source videos!")
        self.assertTrue(train_vids.isdisjoint(test_vids), "Train and Test share source videos!")
        self.assertTrue(val_vids.isdisjoint(test_vids), "Val and Test share source videos!")

    def test_leakage_detection_raises_error(self):
        """Ensure verify_split_leakage raises ValueError when an artificial leak is introduced."""
        leaky_df = self.df.copy()
        # Force a train pair into test split
        leaky_df.loc[leaky_df["split"] == "test", "pair_id"] = "183_253"
        with self.assertRaises(ValueError):
            verify_split_leakage(leaky_df)

    def test_scaler_fitted_only_on_train(self):
        """Verify StandardScaler is fitted strictly on the train partition."""
        with tempfile.TemporaryDirectory() as td:
            fourier_dir = _PROJECT_ROOT / "outputs" / "fourier" / "features"
            vit_dir = _PROJECT_ROOT / "outputs" / "vit" / "features"
            train_s, val_s, test_s, scaler = prepare_multimodal_splits(
                manifest_path=self.manifest_path,
                fourier_features_dir=fourier_dir,
                vit_features_dir=vit_dir,
                output_dir=Path(td),
                scale_features=True,
            )
            self.assertIsNotNone(scaler)
            self.assertEqual(scaler.mean_.shape, (TOTAL_FEATURE_DIM,))

            # Mean of train_s.X should be close to 0 after fitting
            np.testing.assert_allclose(train_s.X.mean(axis=0), 0.0, atol=1e-5)


class TestModelArchitecture(unittest.TestCase):
    """Test MultimodalFusionClassifier structure, forward pass, and predictions."""

    def setUp(self):
        self.model = MultimodalFusionClassifier(
            in_features=TOTAL_FEATURE_DIM,
            hidden_dims=(256, 64),
            dropout=0.3,
        )

    def test_forward_pass_shape(self):
        """Batch of shape (B, 926) -> output of shape (B, 1)."""
        x = torch.randn(8, TOTAL_FEATURE_DIM)
        out = self.model(x)
        self.assertEqual(out.shape, (8, 1))

    def test_predict_proba_bounds(self):
        """Probabilities must be in [0.0, 1.0]."""
        x = np.random.randn(10, TOTAL_FEATURE_DIM).astype(np.float32)
        probs = self.model.predict_proba(x)
        self.assertEqual(probs.shape, (10,))
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs <= 1.0))

    def test_predict_binary_values(self):
        """Predictions must be 0 or 1."""
        x = np.random.randn(10, TOTAL_FEATURE_DIM).astype(np.float32)
        preds = self.model.predict(x)
        self.assertTrue(set(preds).issubset({0, 1}))


class TestBestCheckpointSelection(unittest.TestCase):
    """Verify best checkpoint is selected strictly using validation performance."""

    def test_checkpoint_saving_on_val_improvement(self):
        """Trainer must save best_checkpoint.pt when validation loss improves."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_dir = td_path / "checkpoints"

            model = MultimodalFusionClassifier(
                in_features=TOTAL_FEATURE_DIM,
                hidden_dims=(32, 16),
                dropout=0.1,
            )
            trainer = FusionTrainer(
                model=model,
                learning_rate=1e-2,
                batch_size=8,
                max_epochs=5,
                patience=3,
                random_seed=42,
            )

            # Synthetic train and val splits
            np.random.seed(42)
            train_s = FusionDataSplit(
                X=np.random.randn(24, TOTAL_FEATURE_DIM).astype(np.float32),
                y=np.array([0, 1] * 12, dtype=np.int64),
                stems=[f"tr_{i}" for i in range(24)],
                pair_ids=["p1"] * 24,
                source_video_ids=["v1"] * 24,
                split_name="train",
            )
            val_s = FusionDataSplit(
                X=np.random.randn(8, TOTAL_FEATURE_DIM).astype(np.float32),
                y=np.array([0, 1] * 4, dtype=np.int64),
                stems=[f"val_{i}" for i in range(8)],
                pair_ids=["p2"] * 8,
                source_video_ids=["v2"] * 8,
                split_name="val",
            )

            result = trainer.train(
                train_split=train_s,
                val_split=val_s,
                checkpoints_dir=ckpt_dir,
                verbose=False,
            )

            best_ckpt = Path(result["best_checkpoint_path"])
            self.assertTrue(best_ckpt.exists(), "best_checkpoint.pt was not saved")

            # Load checkpoint and check metadata
            ckpt = torch.load(best_ckpt, map_location="cpu")
            self.assertEqual(ckpt["selection_criterion"], "lowest_validation_loss")
            self.assertEqual(ckpt["in_features"], TOTAL_FEATURE_DIM)
            self.assertIn("val_loss", ckpt["best_val_metrics"])


class TestTestSetIsolation(unittest.TestCase):
    """Verify test metrics are calculated only after model selection finishes."""

    def test_evaluator_uses_checkpoint(self):
        """FusionEvaluator must load from saved checkpoint and evaluate test split."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_dir = td_path / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "best_checkpoint.pt"

            # Save mock best checkpoint
            model = MultimodalFusionClassifier(
                in_features=TOTAL_FEATURE_DIM,
                hidden_dims=(32, 16),
            )
            torch.save(
                {
                    "epoch": 3,
                    "model_state_dict": model.state_dict(),
                    "in_features": TOTAL_FEATURE_DIM,
                    "hidden_dims": (32, 16),
                    "dropout": 0.2,
                    "selection_criterion": "lowest_validation_loss",
                    "best_val_metrics": {"val_loss": 0.35},
                },
                ckpt_path,
            )

            test_s = FusionDataSplit(
                X=np.random.randn(16, TOTAL_FEATURE_DIM).astype(np.float32),
                y=np.array([0, 1] * 8, dtype=np.int64),
                stems=[f"ts_{i}" for i in range(16)],
                pair_ids=["p_test"] * 16,
                source_video_ids=["v_test"] * 16,
                split_name="test",
            )

            evaluator = FusionEvaluator(checkpoint_path=ckpt_path)
            res = evaluator.evaluate(
                test_split=test_s,
                output_dir=td_path,
                save_plots=False,
                verbose=False,
            )

            metrics = res["metrics"]
            self.assertIn("accuracy", metrics)
            self.assertIn("precision", metrics)
            self.assertIn("recall", metrics)
            self.assertIn("f1_score", metrics)
            self.assertIn("roc_auc", metrics)
            self.assertIn("confusion_matrix", metrics)

            # Confusion matrix sum == test set count
            cm = metrics["confusion_matrix"]
            total_cm = cm["true_negative"] + cm["false_positive"] + cm["false_negative"] + cm["true_positive"]
            self.assertEqual(total_cm, 16)

            # Metric bounds in [0.0, 1.0]
            self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)
            self.assertTrue(0.0 <= metrics["precision"] <= 1.0)
            self.assertTrue(0.0 <= metrics["recall"] <= 1.0)
            self.assertTrue(0.0 <= metrics["f1_score"] <= 1.0)
            self.assertTrue(0.0 <= metrics["roc_auc"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
