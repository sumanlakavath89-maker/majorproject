"""
Stage 37.2 Regression Tests: Controlled Mixed-Scale YuNet Detection.

Verifies native-resolution mixed-scale detection (0.60 primary + 0.50
secondary + 0.35 IoU NMS + 0.45 empty-only fallback) in
inference/group_photo_inference.py without altering MIN_FACE_DIM = 20.
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference import DEFAULT_YUNET_THRESHOLDS
from inference.group_photo_inference import (
    ABSTENTION_PREDICTION,
    ABSTENTION_REASON_LOW_RES,
    FALLBACK_THRESHOLD,
    MIN_FACE_DIM,
    MIXED_SCALE_NMS_IOU,
    MIXED_SCALE_THRESHOLD,
    GroupPhotoDeepfakeDetector,
)
from inference.web_demo import DemoRequestHandler


class TestMixedScaleYuNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mock_predictor = MagicMock()
        cls.detector = GroupPhotoDeepfakeDetector(predictor=mock_predictor)
        cls.eval_dir = PROJECT_ROOT / "group_image_evaluation"
        cls.manifest_path = cls.eval_dir / "group_gt_manifest.json"
        if cls.manifest_path.exists():
            cls.manifest = json.loads(cls.manifest_path.read_text(encoding="utf-8"))
        else:
            cls.manifest = []
        cls.by_id = {s["image_id"]: s for s in cls.manifest}

    def test_constants_preserved(self):
        self.assertEqual(MIN_FACE_DIM, 20)
        self.assertAlmostEqual(MIXED_SCALE_THRESHOLD, 0.50, places=6)
        self.assertAlmostEqual(MIXED_SCALE_NMS_IOU, 0.35, places=6)
        self.assertAlmostEqual(FALLBACK_THRESHOLD, 0.45, places=6)
        self.assertAlmostEqual(DEFAULT_YUNET_THRESHOLDS["group"], 0.60, places=6)

    def test_nms_deduplicates_across_passes(self):
        primary = [
            {"bbox": [100, 100, 50, 60], "confidence": 0.92},
            {"bbox": [300, 200, 25, 30], "confidence": 0.65},
        ]
        secondary = [
            {"bbox": [102, 101, 49, 59], "confidence": 0.91},  # duplicate of primary[0]
            {"bbox": [450, 260, 22, 28], "confidence": 0.54},  # new small face
        ]
        merged = GroupPhotoDeepfakeDetector._merge_detections_nms(
            primary, secondary, iou_threshold=0.35
        )
        self.assertEqual(len(merged), 3)
        self.assertAlmostEqual(merged[0]["confidence"], 0.92, places=6)
        self.assertEqual(merged[-1]["bbox"], [450, 260, 22, 28])

    def test_mixed_scale_recovers_small_faces_with_large_faces_present(self):
        # nat_group_01 has large faces (>=0.60) plus a confirmed face at ~0.558
        for img_id in ("nat_group_01", "nat_group_03", "nat_group_05"):
            if img_id not in self.by_id:
                self.skipTest(f"{img_id} not available")
            img_bgr = cv2.imread(self.by_id[img_id]["image_path"])
            self.assertIsNotNone(img_bgr)
            faces = self.detector.detect_group_faces(img_bgr)
            confs = [f["confidence"] for f in faces]
            self.assertTrue(any(c >= 0.60 for c in confs))
            self.assertTrue(any(0.50 <= c < 0.60 for c in confs), f"{img_id} missed 0.50-0.59 face")
            self.assertTrue(all(c >= 0.50 for c in confs), f"{img_id} leaked <0.50 detection")
            # Ensure no overlapping duplicates remain after NMS
            for i in range(len(faces)):
                for j in range(i + 1, len(faces)):
                    iou = GroupPhotoDeepfakeDetector._compute_iou(
                        faces[i]["bbox"], faces[j]["bbox"]
                    )
                    self.assertLess(iou, MIXED_SCALE_NMS_IOU)

    def test_small_faces_only_image(self):
        # Crop the small-face region from nat_group_01 around [435, 270, 27, 32]
        if "nat_group_01" not in self.by_id:
            self.skipTest("nat_group_01 not available")
        img_bgr = cv2.imread(self.by_id["nat_group_01"]["image_path"])
        crop_region = img_bgr[230:350, 390:510]
        faces = self.detector._detect_all_faces(crop_region)
        self.assertGreaterEqual(len(faces), 1)
        self.assertTrue(all(f["confidence"] >= 0.45 for f in faces))

    def test_zero_face_controls_no_false_positives(self):
        zero_scenes = [s for s in self.manifest if s["category"] == "zero_face_control"]
        for s in zero_scenes:
            img_bgr = cv2.imread(s["image_path"])
            self.assertIsNotNone(img_bgr)
            faces = self.detector._detect_all_faces(img_bgr)
            self.assertEqual(len(faces), 0, f"False positive on zero-face image {s['image_id']}")

        sample_no_face = PROJECT_ROOT / "dataset" / "group_samples" / "group_05_no_faces.png"
        if sample_no_face.exists():
            img_bgr = cv2.imread(str(sample_no_face))
            self.assertEqual(len(self.detector._detect_all_faces(img_bgr)), 0)

    def test_empty_fallback_exclusively_on_empty_combined_result(self):
        # Blank synthetic canvas triggers 0.60, 0.50, and 0.45 fallback safely and returns []
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(self.detector._detect_all_faces(blank), [])


class TestLowResAbstentionIntegration(unittest.TestCase):
    @staticmethod
    def _mock_predictor():
        pred = MagicMock()
        pred.predict_face_crop.return_value = {
            "prediction": "REAL",
            "score": 0.15,
            "raw_logit": -1.73,
            "threshold": 0.50,
            "fft_energy_mean": 0.05,
            "vit_norm": 10.0,
        }
        return pred

    def test_normal_classified_group_photo(self):
        sample = PROJECT_ROOT / "dataset" / "group_samples" / "group_01_all_real.png"
        if not sample.exists():
            self.skipTest("group_01_all_real.png not found")
        det = GroupPhotoDeepfakeDetector(predictor=self._mock_predictor())
        res = det.detect_group_photo(sample)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["classification_status"], "CLASSIFIED")
        self.assertEqual(res["abstained_face_count"], 0)
        self.assertEqual(res["classified_face_count"], res["detected_face_count"])
        self.assertEqual(res["abstention_reasons"], {})
        self.assertIn(res["overall_verdict"], ("REAL", "DEEPFAKE"))

    def test_mixed_classified_and_abstained_faces(self):
        manifest_path = PROJECT_ROOT / "group_image_evaluation" / "group_gt_manifest.json"
        if not manifest_path.exists():
            self.skipTest("group_gt_manifest.json not found")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        nat11 = next((s for s in manifest if s["image_id"] == "nat_group_11"), None)
        if nat11 is None:
            self.skipTest("nat_group_11 not found")

        det = GroupPhotoDeepfakeDetector(predictor=self._mock_predictor())
        res = det.detect_group_photo(nat11["image_path"])
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["classification_status"], "PARTIAL_ABSTENTION")
        self.assertGreater(res["classified_face_count"], 0)
        self.assertGreaterEqual(res["abstained_face_count"], 1)
        self.assertEqual(
            res["classified_face_count"] + res["abstained_face_count"],
            res["detected_face_count"],
        )
        self.assertEqual(
            res["abstention_reasons"].get(ABSTENTION_REASON_LOW_RES),
            res["abstained_face_count"],
        )
        abstained = [f for f in res["per_face_results"] if f.get("abstained")]
        self.assertTrue(all(f["prediction"] == ABSTENTION_PREDICTION for f in abstained))
        self.assertTrue(all(f["score"] is None for f in abstained))

    def test_all_low_resolution_returns_insufficient_evidence(self):
        det = GroupPhotoDeepfakeDetector(predictor=self._mock_predictor())
        img_rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
        det._detect_all_faces = MagicMock(
            return_value=[{"bbox": [40, 40, 10, 12], "confidence": 0.72}]
        )
        res = det.detect_group_photo(img_rgb)
        self.assertEqual(res["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(res["classification_status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(res["overall_verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(res["prediction"], "INDETERMINATE")
        self.assertEqual(res["detected_face_count"], 1)
        self.assertEqual(res["classified_face_count"], 0)
        self.assertEqual(res["abstained_face_count"], 1)
        self.assertIsNotNone(res["annotated_image_b64"])
        self.assertGreater(len(res["annotated_image_b64"]), 0)
        det.predictor.predict_face_crop.assert_not_called()

        formatted = DemoRequestHandler._format_group_result(res, Path("tiny.png"))
        self.assertEqual(formatted["prediction"], "INDETERMINATE")
        self.assertEqual(formatted["classification_status"], "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(formatted["faces"][0]["score"])
        self.assertIsNone(formatted["faces"][0]["confidence_percent"])

    def test_zero_face_image_status_fields(self):
        det = GroupPhotoDeepfakeDetector(predictor=self._mock_predictor())
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        res = det.detect_group_photo(blank)
        self.assertEqual(res["status"], "NO_FACE_DETECTED")
        self.assertEqual(res["classification_status"], "NO_FACE_DETECTED")
        self.assertEqual(res["detected_face_count"], 0)
        self.assertEqual(res["classified_face_count"], 0)
        self.assertEqual(res["abstained_face_count"], 0)
        self.assertEqual(res["overall_verdict"], "INDETERMINATE")

    def test_frontend_contains_amber_abstain_styling(self):
        web_demo_src = (PROJECT_ROOT / "inference" / "web_demo.py").read_text(encoding="utf-8")
        self.assertIn(".frame-card.abstain", web_demo_src)
        self.assertIn(".frame-badge.abstain", web_demo_src)
        self.assertIn("groupStatAbstain", web_demo_src)
        self.assertIn("ABSTAIN_LOW_RES", web_demo_src)
        self.assertIn("Score: N/A (Low Res)", web_demo_src)

    def test_frontend_hero_banner_handles_insufficient_evidence(self):
        web_demo_src = (PROJECT_ROOT / "inference" / "web_demo.py").read_text(encoding="utf-8")
        self.assertIn("const isInsufficient", web_demo_src)
        self.assertIn("data.prediction === 'INDETERMINATE'", web_demo_src)
        self.assertIn("data.overall_verdict === 'INSUFFICIENT_EVIDENCE'", web_demo_src)
        self.assertIn("INSUFFICIENT EVIDENCE (LOW RESOLUTION)", web_demo_src)
        self.assertIn("banner.className = 'verdict-hero-card warn';", web_demo_src)
        self.assertIn("scoreNum.textContent = 'N/A';", web_demo_src)
        # Preserve normal REAL and DEEPFAKE banners
        self.assertIn("SYNTHETIC / DEEPFAKE DETECTED", web_demo_src)
        self.assertIn("AUTHENTIC / REAL MEDIA", web_demo_src)

    def test_direct_error_response_schema_consistency(self):
        det = GroupPhotoDeepfakeDetector(predictor=self._mock_predictor())
        for bad_input in (
            PROJECT_ROOT / "dataset" / "group_samples" / "nonexistent_stage37_7.png",
            12345,  # unsupported input type
        ):
            res = det.detect_group_photo(bad_input)
            self.assertEqual(res["status"], "ERROR")
            self.assertEqual(res["classification_status"], "ERROR")
            self.assertEqual(res["detected_face_count"], 0)
            self.assertEqual(res["total_faces_detected"], 0)
            self.assertEqual(res["classified_face_count"], 0)
            self.assertEqual(res["faces_analyzed"], 0)
            self.assertEqual(res["abstained_face_count"], 0)
            self.assertEqual(res["abstention_reasons"], {})
            self.assertEqual(res["overall_verdict"], "INDETERMINATE")
            self.assertEqual(res["prediction"], "INDETERMINATE")
            self.assertEqual(res["deepfake_count"], 0)
            self.assertEqual(res["real_count"], 0)
            self.assertEqual(res["per_face_results"], [])
            self.assertIsNone(res["annotated_image_b64"])


if __name__ == "__main__":
    unittest.main()
