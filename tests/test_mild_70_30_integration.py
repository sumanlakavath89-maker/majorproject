"""
Integration tests for backward-compatible mild_70_30 experimental inference
and active group_photo_inference.py coverage.
"""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from inference.group_photo_inference import GroupPhotoDeepfakeDetector
from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import DeepfakePredictor, normalize_sample_modalities
from inference.video_inference import VideoDeepfakeDetector
from inference.web_demo import DemoRequestHandler


class TestMild7030Integration(unittest.TestCase):
    """Verify legacy compatibility, preprocessing parity, fold pairing, and ensemble."""

    @classmethod
    def setUpClass(cls):
        cls.legacy_ckpt = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        cls.mild_dir = _PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / "mild_70_30"
        cls.oof_csv = _PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "oof_predictions_all_configs.csv"
        cls.group_dir = _PROJECT_ROOT / "dataset" / "group_samples"

    def test_legacy_checkpoint_and_scaler_compatibility(self):
        if not self.legacy_ckpt.exists():
            self.skipTest("Legacy checkpoint missing")
        pred = DeepfakePredictor(checkpoint_path=self.legacy_ckpt)
        self.assertEqual(pred.model_mode, "legacy")
        self.assertFalse(pred.model.training)
        self.assertEqual(pred.model.in_features, 926)
        self.assertEqual(pred.scaler.mean_.shape, (926,))
        self.assertEqual(pred.scaler.scale_.shape, (926,))

    def test_normalize_sample_modalities_order_and_shapes(self):
        rng = np.random.default_rng(42)
        X = rng.normal(loc=5.0, scale=2.0, size=(3, 926)).astype(np.float32)
        fft_n, vit_n = normalize_sample_modalities(X)
        self.assertEqual(fft_n.shape, (3, 158))
        self.assertEqual(vit_n.shape, (3, 768))
        np.testing.assert_allclose(fft_n.mean(axis=1), 0.0, atol=1e-5)
        np.testing.assert_allclose(fft_n.std(axis=1), 1.0, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(vit_n, axis=1), 1.0, atol=1e-5)

    def test_fold_checkpoint_and_scaler_pairing(self):
        if not (self.mild_dir / "fold_1" / "checkpoints" / "model.pt").exists():
            self.skipTest("mild_70_30 checkpoints missing")
        for fold in range(1, 6):
            ck = self.mild_dir / f"fold_{fold}" / "checkpoints" / "model.pt"
            pred = DeepfakePredictor(checkpoint_path=ck, model_mode="mild_70_30")
            self.assertEqual(len(pred.ensemble_models), 1)
            self.assertFalse(pred.model.training)
            self.assertEqual(pred.model.in_features, 926)
            _, sc_fft, sc_vit = pred.ensemble_models[0]
            self.assertEqual(sc_fft.mean_.shape, (158,))
            self.assertEqual(sc_vit.mean_.shape, (768,))

    def test_single_fold_clean_224_parity_below_1e6(self):
        """Verify DeepfakePredictor single-fold mild_70_30 matches OOF clean_224 < 1e-6."""
        if not self.oof_csv.exists():
            self.skipTest("OOF predictions CSV missing")
        df = pd.read_csv(self.oof_csv)
        man = pd.read_csv(_PROJECT_ROOT / "independent_pair_evaluation" / "frame_manifest.csv")[["stem", "image_path"]]
        sub = df[(df["model"] == "mild_70_30") & (df["condition"] == "clean_224") & (df["fold"] == 1)].head(5).merge(man, on="stem")
        ck = self.mild_dir / "fold_1" / "checkpoints" / "model.pt"
        pred = DeepfakePredictor(checkpoint_path=ck, model_mode="mild_70_30")
        for _, row in sub.iterrows():
            img_path = _PROJECT_ROOT / row["image_path"]
            res = pred.predict_face_crop(img_path)
            self.assertLess(abs(res["score"] - float(row["prob"])), 1e-6)

    def test_ensemble_loading_range_and_single_feature_extraction(self):
        if not (self.mild_dir / "fold_1" / "checkpoints" / "model.pt").exists():
            self.skipTest("mild_70_30 checkpoints missing")
        pred = DeepfakePredictor(model_mode="mild_70_30", ensemble_dir=self.mild_dir)
        self.assertEqual(len(pred.ensemble_models), 5)
        img = Image.new("RGB", (224, 224), color=(120, 130, 140))
        with patch.object(pred, "extract_features", wraps=pred.extract_features) as spy:
            res = pred.predict_face_crop(img)
            self.assertEqual(spy.call_count, 1)
        self.assertEqual(res["model_mode"], "mild_70_30")
        self.assertEqual(res["n_ensemble_folds"], 5)
        self.assertGreaterEqual(res["score"], 0.0)
        self.assertLessEqual(res["score"], 1.0)
        self.assertFalse(res["is_calibrated"])

    def test_active_group_photo_inference_samples(self):
        if not self.group_dir.exists() or not (self.mild_dir / "fold_1" / "checkpoints" / "model.pt").exists():
            self.skipTest("Group samples or mild_70_30 missing")
        predictors = [
            ("legacy", DeepfakePredictor(checkpoint_path=self.legacy_ckpt, model_mode="legacy")),
            ("mild_70_30", DeepfakePredictor(model_mode="mild_70_30", ensemble_dir=self.mild_dir)),
        ]
        for mode_name, pred in predictors:
            grp = GroupPhotoDeepfakeDetector(predictor=pred)
            self.assertTrue(hasattr(grp, "detect_group_faces"), f"Missing detect_group_faces in {mode_name}")
            for fname in [
                "group_01_all_real.png",
                "group_02_all_deepfake.png",
                "group_03_mixed_authentic_and_fake.png",
                "group_04_edge_cases_small_and_blurred.png",
                "group_05_no_faces.png",
            ]:
                out = grp.detect_group_photo(self.group_dir / fname)
                if fname == "group_05_no_faces.png":
                    self.assertEqual(out["status"], "NO_FACE_DETECTED")
                else:
                    self.assertEqual(out["status"], "SUCCESS")
                    self.assertGreater(out["faces_analyzed"], 0)

    def test_web_api_predict_compatibility_mild_70_30(self):
        if not (self.mild_dir / "fold_1" / "checkpoints" / "model.pt").exists():
            self.skipTest("mild_70_30 checkpoints missing")
        import io, os
        prev_cwd = os.getcwd()
        os.chdir(_PROJECT_ROOT)
        try:
            pred = DeepfakePredictor(model_mode="mild_70_30", ensemble_dir=self.mild_dir)
            DemoRequestHandler.predictor = pred
            DemoRequestHandler.image_detector = ImageDeepfakeDetector(predictor=pred)
            DemoRequestHandler.video_detector = VideoDeepfakeDetector(predictor=pred)
            DemoRequestHandler.group_detector = GroupPhotoDeepfakeDetector(predictor=pred)

            class _InProcessHandler(DemoRequestHandler):
                def __init__(self, method: str, path: str, body: bytes = b""):
                    self.path = path
                    self.command = method
                    self.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
                    self.rfile = io.BytesIO(body)
                    self.wfile = io.BytesIO()
                    self.request_version = "HTTP/1.1"
                    self._headers_buffer = []
                def send_response(self, code, message=None): self._status = code
                def send_header(self, keyword, value): pass
                def end_headers(self): pass

            h_get = _InProcessHandler("GET", "/api/status")
            h_get.do_GET()
            st = json.loads(h_get.wfile.getvalue().decode("utf-8"))
            self.assertEqual(st["model_mode"], "mild_70_30")
            self.assertIn("Provisional 5-Fold LOPO Ensemble", st["model_label"])

            payload = json.dumps({"sample_key": "real_image"}).encode("utf-8")
            h_post = _InProcessHandler("POST", "/api/predict", payload)
            h_post.do_POST()
            pr = json.loads(h_post.wfile.getvalue().decode("utf-8"))
            self.assertEqual(pr["status"], "SUCCESS")
            self.assertIn(pr["prediction"], ("REAL", "DEEPFAKE"))
            self.assertGreaterEqual(pr["score"], 0.0)
            self.assertLessEqual(pr["score"], 1.0)

            grp_payload = json.dumps({"sample_key": "group_sample"}).encode("utf-8")
            h_grp = _InProcessHandler("POST", "/api/predict", grp_payload)
            h_grp.do_POST()
            gpr = json.loads(h_grp.wfile.getvalue().decode("utf-8"))
            self.assertEqual(gpr["status"], "SUCCESS")
            self.assertTrue(gpr.get("group_mode"))
            self.assertGreater(gpr.get("faces_analyzed", 0), 1)
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
