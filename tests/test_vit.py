"""
=============================================================================
Phase 3: Test Suite for the vit/ Package
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This test suite covers:
  1. ViTFeatureExtractor initialization, device selection, and eval mode.
  2. Input preprocessing (PIL, numpy, tensor shapes, normalization).
  3. Embedding dimensions: CLS (768,), patches (196, 768), spatial grid (14, 14, 768).
  4. Missing and corrupted image handling (graceful error return without crashing).
  5. Reproducibility in evaluation mode (deterministic outputs).
  6. Explicit CPU execution support.
  7. Batch vs single-image consistency.
  8. Feature storage (.npz per-image and aggregated) and retrieval.
  9. Cross-modal mapping index construction (linking FFT and ViT).
  10. End-to-end pipeline execution with synthetic demo data detection.

Run via:
    python -m pytest tests/test_vit.py -v
or:
    python tests/test_vit.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from vit.vit_extractor import (
    DEFAULT_IMAGE_SIZE,
    EMBEDDING_DIM,
    GRID_SIZE,
    NUM_PATCHES,
    ViTEmbeddingResult,
    ViTFeatureExtractor,
    get_default_vit_transform,
)
from vit.vit_storage import (
    build_cross_modal_mapping,
    load_single_embedding,
    save_aggregated_embeddings,
    save_single_embedding,
)
from vit.vit_pipeline import run_vit_pipeline


# ---------------------------------------------------------------------------
# Test Helpers: Synthetic Image Generation
# ---------------------------------------------------------------------------

def _create_synthetic_image(
    path: Path,
    size: tuple[int, int] = (224, 224),
    color: tuple[int, int, int] = (120, 80, 200),
) -> Path:
    """Create a synthetic solid RGB test image."""
    img = Image.new("RGB", size, color=color)
    img.save(path)
    return path


def _create_pattern_image(
    path: Path,
    size: tuple[int, int] = (224, 224),
) -> Path:
    """Create a synthetic gradient pattern test image."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, size[0], dtype=np.uint8)
    arr[:, :, 1] = np.linspace(255, 0, size[1], dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    img = Image.fromarray(arr, "RGB")
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# Test Group 1: Initialization & Configuration
# ---------------------------------------------------------------------------

class TestViTExtractorInitialization(unittest.TestCase):
    """Test extractor initialization, parameter freezing, and device setup."""

    def test_init_eval_mode_and_frozen_params(self):
        extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        self.assertFalse(extractor.model.training, "Model must be in eval() mode")
        for param in extractor.model.parameters():
            self.assertFalse(param.requires_grad, "Parameters must have requires_grad=False")

    def test_explicit_cpu_device(self):
        extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        self.assertEqual(extractor.device.type, "cpu")

    def test_unsupported_model_raises(self):
        with self.assertRaises(ValueError):
            ViTFeatureExtractor(model_name="unsupported_vit_model", pretrained=False)


# ---------------------------------------------------------------------------
# Test Group 2: Preprocessing
# ---------------------------------------------------------------------------

class TestPreprocessImage(unittest.TestCase):
    """Test image loading and normalization pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_preprocess_from_pil(self):
        pil_img = Image.new("RGB", (300, 200), (255, 100, 50))
        tensor = self.extractor.preprocess_image(pil_img)
        self.assertEqual(tensor.shape, (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_preprocess_from_numpy(self):
        arr = np.random.randint(0, 256, (180, 240, 3), dtype=np.uint8)
        tensor = self.extractor.preprocess_image(arr)
        self.assertEqual(tensor.shape, (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))

    def test_preprocess_from_file(self):
        p = self.tmp_path / "test_load.png"
        _create_synthetic_image(p)
        tensor = self.extractor.preprocess_image(p)
        self.assertEqual(tensor.shape, (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))

    def test_missing_file_raises_not_found(self):
        p = self.tmp_path / "nonexistent.png"
        with self.assertRaises(FileNotFoundError):
            self.extractor.preprocess_image(p)

    def test_corrupted_file_raises_value_error(self):
        corrupt_p = self.tmp_path / "corrupt.png"
        corrupt_p.write_text("NOT AN IMAGE DATA")
        with self.assertRaises(ValueError):
            self.extractor.preprocess_image(corrupt_p)


# ---------------------------------------------------------------------------
# Test Group 3: Embedding Shapes & Dimensions
# ---------------------------------------------------------------------------

class TestEmbeddingShapes(unittest.TestCase):
    """Verify exact dimensions for spatial and CLS token embeddings."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)
        cls.img_path = cls.tmp_path / "shape_test.png"
        _create_pattern_image(cls.img_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_embedding_dimensions(self):
        result = self.extractor.extract_single(self.img_path, class_label="real")

        self.assertIsNone(result.error)
        self.assertEqual(result.class_label, "real")

        # 1. CLS global token: (768,)
        self.assertIsNotNone(result.cls_token)
        self.assertEqual(result.cls_token.shape, (EMBEDDING_DIM,))
        self.assertEqual(result.cls_token.dtype, np.float32)

        # 2. Patch tokens: (196, 768)
        self.assertIsNotNone(result.patch_tokens)
        self.assertEqual(result.patch_tokens.shape, (NUM_PATCHES, EMBEDDING_DIM))
        self.assertEqual(result.patch_tokens.dtype, np.float32)

        # 3. Spatial 2D grid: (14, 14, 768)
        self.assertIsNotNone(result.spatial_grid)
        self.assertEqual(result.spatial_grid.shape, (GRID_SIZE, GRID_SIZE, EMBEDDING_DIM))
        self.assertEqual(result.spatial_grid.dtype, np.float32)

        # 4. Mean patch token: (768,)
        self.assertIsNotNone(result.mean_patch_token)
        self.assertEqual(result.mean_patch_token.shape, (EMBEDDING_DIM,))
        self.assertEqual(result.mean_patch_token.dtype, np.float32)

        # 5. Device check
        self.assertEqual(result.device_used, "cpu")


# ---------------------------------------------------------------------------
# Test Group 4: Graceful Error Handling
# ---------------------------------------------------------------------------

class TestErrorHandling(unittest.TestCase):
    """Verify extractor handles unreadable/missing files without terminating."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_missing_file_returns_error_result(self):
        missing = self.tmp_path / "does_not_exist.png"
        result = self.extractor.extract_single(missing, class_label="deepfake")

        self.assertIsNotNone(result.error)
        self.assertIsNone(result.cls_token)
        self.assertIsNone(result.patch_tokens)
        self.assertIsNone(result.spatial_grid)

    def test_corrupt_file_returns_error_result(self):
        corrupt = self.tmp_path / "bad.png"
        corrupt.write_bytes(b"\x00\x01\x02CORRUPT")
        result = self.extractor.extract_single(corrupt, class_label="real")

        self.assertIsNotNone(result.error)
        self.assertIsNone(result.cls_token)


# ---------------------------------------------------------------------------
# Test Group 5: Reproducibility in Evaluation Mode
# ---------------------------------------------------------------------------

class TestReproducibilityInEvalMode(unittest.TestCase):
    """Verify identical outputs across repeated calls in eval mode."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)
        cls.img_path = cls.tmp_path / "repro_test.png"
        _create_pattern_image(cls.img_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_deterministic_forward_pass(self):
        res1 = self.extractor.extract_single(self.img_path)
        res2 = self.extractor.extract_single(self.img_path)

        self.assertIsNone(res1.error)
        self.assertIsNone(res2.error)

        # Embeddings must be numerically identical
        np.testing.assert_allclose(res1.cls_token, res2.cls_token, atol=1e-6)
        np.testing.assert_allclose(res1.patch_tokens, res2.patch_tokens, atol=1e-6)
        np.testing.assert_allclose(res1.spatial_grid, res2.spatial_grid, atol=1e-6)


# ---------------------------------------------------------------------------
# Test Group 6: Batch Processing & Equivalence
# ---------------------------------------------------------------------------

class TestBatchProcessing(unittest.TestCase):
    """Verify batch extraction consistency with single-image extraction."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)

        cls.p1 = cls.tmp_path / "img1.png"
        cls.p2 = cls.tmp_path / "img2.png"
        cls.p_bad = cls.tmp_path / "img_bad.png"

        _create_synthetic_image(cls.p1, color=(100, 150, 200))
        _create_pattern_image(cls.p2)
        cls.p_bad.write_text("corrupt content")

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_batch_vs_single_numerical_equivalence(self):
        single_res1 = self.extractor.extract_single(self.p1)
        single_res2 = self.extractor.extract_single(self.p2)

        batch_results = self.extractor.extract_batch([self.p1, self.p2], batch_size=2)

        self.assertEqual(len(batch_results), 2)
        self.assertIsNone(batch_results[0].error)
        self.assertIsNone(batch_results[1].error)

        np.testing.assert_allclose(batch_results[0].cls_token, single_res1.cls_token, atol=1e-5)
        np.testing.assert_allclose(batch_results[1].cls_token, single_res2.cls_token, atol=1e-5)

    def test_batch_survives_corrupted_item(self):
        batch_results = self.extractor.extract_batch([self.p1, self.p_bad, self.p2], batch_size=2)

        self.assertEqual(len(batch_results), 3)
        self.assertIsNone(batch_results[0].error)
        self.assertIsNotNone(batch_results[1].error)
        self.assertIsNone(batch_results[2].error)


# ---------------------------------------------------------------------------
# Test Group 7: Storage & Retrieval
# ---------------------------------------------------------------------------

class TestStorage(unittest.TestCase):
    """Test saving and loading single and aggregated .npz files."""

    @classmethod
    def setUpClass(cls):
        cls.extractor = ViTFeatureExtractor(pretrained=False, device="cpu")
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp_dir.name)
        cls.img_path = cls.tmp_path / "store_test.png"
        _create_pattern_image(cls.img_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_single_npz_roundtrip(self):
        res = self.extractor.extract_single(self.img_path, class_label="real")
        features_dir = self.tmp_path / "features"

        npz_path = save_single_embedding(res, features_dir)
        self.assertIsNotNone(npz_path)
        self.assertTrue(npz_path.exists())

        loaded = load_single_embedding(npz_path)
        self.assertEqual(loaded["stem"], "store_test")
        self.assertEqual(loaded["class_label"], "real")
        np.testing.assert_array_equal(loaded["cls_token"], res.cls_token)
        np.testing.assert_array_equal(loaded["spatial_grid"], res.spatial_grid)

    def test_aggregated_npz(self):
        res1 = self.extractor.extract_single(self.img_path, class_label="real")
        agg_path = self.tmp_path / "features" / "real_embeddings.npz"

        save_aggregated_embeddings([res1], agg_path, class_label="real")
        self.assertTrue(agg_path.exists())

        with np.load(agg_path) as data:
            self.assertEqual(len(data["stems"]), 1)
            self.assertEqual(data["cls_tokens"].shape, (1, EMBEDDING_DIM))
            self.assertEqual(data["spatial_grids"].shape, (1, GRID_SIZE, GRID_SIZE, EMBEDDING_DIM))
            self.assertEqual(data["labels"][0], 0)  # 0 for real


# ---------------------------------------------------------------------------
# Test Group 8: Cross-Modal Mapping Index
# ---------------------------------------------------------------------------

class TestCrossModalMapping(unittest.TestCase):
    """Test reliable mapping between FFT and ViT features using image stem."""

    def test_cross_modal_mapping_builder(self):
        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_root = Path(tmp_d)
            proc_dir = tmp_root / "dataset" / "processed"
            fourier_dir = tmp_root / "outputs" / "fourier"
            vit_dir = tmp_root / "outputs" / "vit"

            # Create mock processed image
            img_p = proc_dir / "train" / "real" / "sample_01.png"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            _create_synthetic_image(img_p)

            # Create mock FFT features
            fft_logmag = fourier_dir / "features" / "real" / "sample_01_logmag.npy"
            fft_rps = fourier_dir / "features" / "real" / "sample_01_rps.npy"
            fft_logmag.parent.mkdir(parents=True, exist_ok=True)
            np.save(fft_logmag, np.zeros((224, 224), dtype=np.float32))
            np.save(fft_rps, np.zeros((158,), dtype=np.float32))

            # Create mock ViT feature
            vit_npz = vit_dir / "features" / "real" / "sample_01_vit.npz"
            vit_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                vit_npz,
                cls_token=np.zeros(768, dtype=np.float32),
                patch_tokens=np.zeros((196, 768), dtype=np.float32),
                spatial_grid=np.zeros((14, 14, 768), dtype=np.float32),
                mean_patch_token=np.zeros(768, dtype=np.float32),
                stem="sample_01",
                class_label="real",
                image_path=str(img_p),
                device_used="cpu",
            )

            index_file = vit_dir / "feature_mapping_index.json"
            mapping = build_cross_modal_mapping(
                processed_dir=proc_dir,
                fourier_dir=fourier_dir,
                vit_dir=vit_dir,
                output_index_path=index_file,
                project_root=tmp_root,
            )

            self.assertTrue(index_file.exists())
            self.assertEqual(mapping["summary"]["total_images"], 1)
            self.assertEqual(mapping["summary"]["fusion_ready"], 1)
            self.assertIn("sample_01", mapping["images"])
            rec = mapping["images"]["sample_01"]
            self.assertTrue(rec["fft_features"]["exists"])
            self.assertTrue(rec["vit_features"]["exists"])
            self.assertTrue(rec["fusion_ready"])


# ---------------------------------------------------------------------------
# Test Group 9: End-to-End ViT Pipeline & Demo Detection
# ---------------------------------------------------------------------------

class TestViTPipeline(unittest.TestCase):
    """Test full pipeline execution and demo-data warning flag."""

    def test_pipeline_on_demo_data(self):
        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_root = Path(tmp_d)
            proc_dir = tmp_root / "processed"
            out_dir = tmp_root / "outputs" / "vit"

            # Create demo real and deepfake images
            real_p = proc_dir / "train" / "real" / "demo_real_01.png"
            fake_p = proc_dir / "train" / "deepfake" / "demo_deepfake_01.png"
            real_p.parent.mkdir(parents=True, exist_ok=True)
            fake_p.parent.mkdir(parents=True, exist_ok=True)
            _create_synthetic_image(real_p)
            _create_pattern_image(fake_p)

            summary = run_vit_pipeline(
                processed_dir=proc_dir,
                output_dir=out_dir,
                fourier_dir=None,
                max_per_class=5,
                batch_size=2,
                device="cpu",
                pretrained=False,
                save_visualizations=True,
                verbose=False,
            )

            self.assertTrue(summary["is_demo_data"])
            self.assertIsNotNone(summary["warning"])
            self.assertEqual(summary["processed"]["real"], 1)
            self.assertEqual(summary["processed"]["deepfake"], 1)
            self.assertEqual(summary["errors"]["real"], 0)
            self.assertEqual(summary["errors"]["deepfake"], 0)
            self.assertTrue((out_dir / "vit_pipeline_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
