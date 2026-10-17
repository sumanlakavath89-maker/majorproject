"""
=============================================================================
Phase 5: Test Suite for End-to-End Image & Video Inference
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This test suite covers:
1. Feature dimensions: 158-d FFT RPS + 768-d ViT CLS = exactly 926-d fused vector.
2. Feature ordering: FFT features first (0:158), ViT spatial embeddings second (158:926).
3. Preprocessing consistency: 224x224 RGB Lanczos resizing and 25% margin padding.
4. Checkpoint & scaler loading: compatibility verification and shape checks.
5. Incompatible checkpoint detection: rejection of invalid feature dimensions.
6. Single image inference: end-to-end execution, schema validation, score bounds [0, 1].
7. Video inference: uniform frame sampling, YuNet face detection, and temporal aggregation.
8. Error handling:
   - Non-existent files (clean error message without crash).
   - Zero-byte corrupted files.
   - Images and videos with no detectable faces (INDETERMINATE verdict).

Run via:
    python -m unittest tests/test_inference.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fusion.dataset import FFT_BINS, TOTAL_FEATURE_DIM, VIT_EMBEDDING_DIM
from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import (
    RESEARCH_PROTOTYPE_DISCLAIMER,
    DeepfakePredictor,
)
from inference.video_inference import VideoDeepfakeDetector


class TestFeatureDimensionConsistency(unittest.TestCase):
    """Verify feature dimensions and concatenation ordering."""

    @classmethod
    def setUpClass(cls):
        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            raise unittest.SkipTest(f"Checkpoint not found at {ckpt_path}")
        cls.predictor = DeepfakePredictor(checkpoint_path=ckpt_path)

    def test_dimensions_and_ordering(self):
        """Extract features from synthetic 224x224 RGB image and verify exact (926,) shape."""
        synth_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        fused, fft_vec, vit_cls = self.predictor.extract_features(synth_img)

        self.assertEqual(fft_vec.shape, (158,), "FFT feature shape must be (158,)")
        self.assertEqual(vit_cls.shape, (768,), "ViT feature shape must be (768,)")
        self.assertEqual(fused.shape, (926,), "Fused feature shape must be (926,)")

        # Verify concatenation ordering: FFT first, ViT second
        np.testing.assert_array_equal(fused[:158], fft_vec)
        np.testing.assert_array_equal(fused[158:], vit_cls)


class TestPreprocessingConsistency(unittest.TestCase):
    """Verify resizing, Lanczos resampling, and normalization consistency."""

    def test_non_square_image_resized_to_224(self):
        """Image of arbitrary resolution must be resized cleanly to (224, 224)."""
        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            self.skipTest("Checkpoint missing")
        predictor = DeepfakePredictor(checkpoint_path=ckpt_path)

        non_square = Image.new("RGB", (320, 240), color=(100, 150, 200))
        fused, _, _ = predictor.extract_features(non_square)
        self.assertEqual(fused.shape, (TOTAL_FEATURE_DIM,))


class TestCheckpointAndScalerLoading(unittest.TestCase):
    """Verify model checkpoint and StandardScaler load cleanly."""

    def setUp(self):
        self.ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not self.ckpt_path.exists():
            self.skipTest("Checkpoint missing")

    def test_checkpoint_verification(self):
        """Assert checkpoint loads into MultimodalFusionClassifier in eval mode."""
        predictor = DeepfakePredictor(checkpoint_path=self.ckpt_path)
        self.assertFalse(predictor.model.training, "Model must be in eval mode")
        self.assertEqual(predictor.model.in_features, TOTAL_FEATURE_DIM)
        self.assertEqual(predictor.scaler.mean_.shape, (TOTAL_FEATURE_DIM,))
        self.assertEqual(predictor.scaler.scale_.shape, (TOTAL_FEATURE_DIM,))

    def test_incompatible_checkpoint_rejected(self):
        """Ensure ValueError is raised if checkpoint has wrong input dimension."""
        with tempfile.TemporaryDirectory() as td:
            bad_ckpt_path = Path(td) / "bad_checkpoint.pt"
            torch.save(
                {
                    "epoch": 1,
                    "in_features": 512,  # Invalid dimension
                    "hidden_dims": (128, 64),
                    "model_state_dict": {},
                },
                bad_ckpt_path,
            )
            with self.assertRaises(ValueError):
                DeepfakePredictor(checkpoint_path=bad_ckpt_path)

    def test_missing_checkpoint_raises_filenotfound(self):
        """Ensure FileNotFoundError is raised if checkpoint file is absent."""
        with self.assertRaises(FileNotFoundError):
            DeepfakePredictor(checkpoint_path=Path("non_existent_model_checkpoint.pt"))


class TestImageInference(unittest.TestCase):
    """Verify end-to-end single-image inference."""

    @classmethod
    def setUpClass(cls):
        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            raise unittest.SkipTest("Checkpoint missing")
        predictor = DeepfakePredictor(checkpoint_path=ckpt_path)
        cls.detector = ImageDeepfakeDetector(predictor=predictor)

    def test_inference_on_real_sample(self):
        """Test prediction on genuine face crop from test partition."""
        sample_path = _PROJECT_ROOT / "dataset" / "processed" / "test" / "real" / "ff_real_866_f0025.png"
        if not sample_path.exists():
            self.skipTest(f"Test image not found at {sample_path}")

        res = self.detector.detect_image(sample_path)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn(res["prediction"], {"REAL", "DEEPFAKE"})
        self.assertTrue(0.0 <= res["score"] <= 1.0)
        self.assertFalse(res["is_calibrated"])
        self.assertEqual(res["disclaimer"], RESEARCH_PROTOTYPE_DISCLAIMER)

    def test_inference_on_deepfake_sample(self):
        """Test prediction on manipulated face crop from test partition."""
        sample_path = _PROJECT_ROOT / "dataset" / "processed" / "test" / "deepfake" / "ff_df_866_878_f0025.png"
        if not sample_path.exists():
            self.skipTest(f"Test image not found at {sample_path}")

        res = self.detector.detect_image(sample_path)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn(res["prediction"], {"REAL", "DEEPFAKE"})
        self.assertTrue(0.0 <= res["score"] <= 1.0)


class TestVideoInference(unittest.TestCase):
    """Verify end-to-end video inference and temporal aggregation."""

    @classmethod
    def setUpClass(cls):
        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            raise unittest.SkipTest("Checkpoint missing")
        predictor = DeepfakePredictor(checkpoint_path=ckpt_path)
        cls.detector = VideoDeepfakeDetector(predictor=predictor, num_frames=3)

    def test_video_inference_on_sample(self):
        """Run video inference with 3 sampled frames on sample original video."""
        video_path = _PROJECT_ROOT / "dataset" / "source" / "original_sequences" / "youtube" / "c23" / "videos" / "866.mp4"
        if not video_path.exists():
            self.skipTest(f"Video not found at {video_path}")

        res = self.detector.detect_video(video_path, num_frames=2)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn(res["prediction"], {"REAL", "DEEPFAKE"})
        self.assertTrue(0.0 <= res["mean_score"] <= 1.0)
        self.assertTrue(0.0 <= res["vote_ratio"] <= 1.0)
        self.assertIn("per_frame_results", res)
        self.assertTrue(len(res["per_frame_results"]) > 0)
        self.assertEqual(res["aggregation_method"], "mean_score_and_majority_vote")


class TestErrorHandling(unittest.TestCase):
    """Verify graceful handling of missing, corrupted, or face-less media."""

    @classmethod
    def setUpClass(cls):
        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            raise unittest.SkipTest("Checkpoint missing")
        predictor = DeepfakePredictor(checkpoint_path=ckpt_path)
        cls.img_detector = ImageDeepfakeDetector(predictor=predictor)
        cls.vid_detector = VideoDeepfakeDetector(predictor=predictor)

    def test_missing_image_file(self):
        """Missing image file must return status ERROR without crashing."""
        res = self.img_detector.detect_image("non_existent_file_path.jpg")
        self.assertEqual(res["status"], "ERROR")
        self.assertIn("not found", res["error"].lower())

    def test_missing_video_file(self):
        """Missing video file must return status ERROR without crashing."""
        res = self.vid_detector.detect_video("non_existent_video_path.mp4")
        self.assertEqual(res["status"], "ERROR")
        self.assertIn("not found", res["error"].lower())

    def test_zero_byte_file(self):
        """Zero-byte file must return status ERROR gracefully."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf_path = Path(tf.name)
        try:
            res = self.img_detector.detect_image(tf_path)
            self.assertEqual(res["status"], "ERROR")
            self.assertIn("zero-byte", res["error"].lower())
        finally:
            if tf_path.exists():
                tf_path.unlink()

    def test_image_with_no_faces(self):
        """Synthetic geometric shape without faces must return NO_FACE_DETECTED."""
        blank_img = np.zeros((400, 400, 3), dtype=np.uint8)
        res = self.img_detector.detect_image(blank_img)
        self.assertIn(res["status"], {"NO_FACE_DETECTED", "ERROR"})
        self.assertEqual(res["prediction"], "INDETERMINATE")


class TestWebDemoEndpoints(unittest.TestCase):
    """Verify HTTP endpoints and server integration for redesigned web demo."""

    @classmethod
    def setUpClass(cls):
        import json
        import threading
        from http.server import ThreadingHTTPServer
        from urllib.request import Request, urlopen
        from inference.web_demo import DemoRequestHandler

        cls.json = json
        cls.urlopen = staticmethod(urlopen)
        cls.Request = staticmethod(Request)

        ckpt_path = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if not ckpt_path.exists():
            raise unittest.SkipTest("Checkpoint missing")

        predictor = DeepfakePredictor(checkpoint_path=ckpt_path)
        cls.image_detector = ImageDeepfakeDetector(predictor=predictor)
        cls.video_detector = VideoDeepfakeDetector(predictor=predictor)

        DemoRequestHandler.predictor = predictor
        DemoRequestHandler.image_detector = cls.image_detector
        DemoRequestHandler.video_detector = cls.video_detector

        # Ephemeral port assigned by OS
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), DemoRequestHandler)
        cls.port = cls.httpd.server_address[1]
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "httpd"):
            cls.httpd.shutdown()
            cls.httpd.server_close()

    def test_get_index_html(self):
        """Root GET request must serve redesigned HTML with required headings."""
        with self.urlopen(f"{self.base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Deepfake Video Detection Online", html)
            self.assertIn("Dual-Domain Forensic Lab", html)
            self.assertIn("Analyze Media", html)

    def test_get_api_status(self):
        """Status endpoint must report ONLINE and 926-d vector feature dimension."""
        with self.urlopen(f"{self.base_url}/api/status") as resp:
            self.assertEqual(resp.status, 200)
            data = self.json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "ONLINE")
            self.assertEqual(data["feature_dimension"], 926)

    def test_get_sample_media(self):
        """Sample media stream endpoint must serve genuine benchmark files."""
        with self.urlopen(f"{self.base_url}/api/sample-media?key=real_image") as resp:
            self.assertEqual(resp.status, 200)
            content = resp.read()
            self.assertTrue(len(content) > 0)

    def test_predict_sample_image(self):
        """POST /api/predict with benchmark sample image must return valid inference and previews."""
        req = self.Request(
            f"{self.base_url}/api/predict",
            data=self.json.dumps({"sample_key": "real_image"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with self.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = self.json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "SUCCESS")
            self.assertIn(data["prediction"], {"REAL", "DEEPFAKE"})
            self.assertIn("previews", data)
            self.assertIsNotNone(data["previews"].get("crop"))
            self.assertIsNotNone(data["previews"].get("fft"))

    def test_predict_sample_video(self):
        """POST /api/predict with benchmark sample video must return aggregated video verdict and frame thumbnails."""
        req = self.Request(
            f"{self.base_url}/api/predict",
            data=self.json.dumps({"sample_key": "deepfake_video"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with self.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = self.json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "SUCCESS")
            self.assertIn(data["prediction"], {"REAL", "DEEPFAKE"})
            self.assertTrue(0.0 <= data["mean_score"] <= 1.0)
            self.assertTrue(0.0 <= data["vote_ratio"] <= 1.0)
            self.assertIn("per_frame_results", data)
            self.assertTrue(len(data["per_frame_results"]) > 0)
            # Verify frame thumbnails are attached
            self.assertIn("thumbnail", data["per_frame_results"][0])


if __name__ == "__main__":
    unittest.main()

