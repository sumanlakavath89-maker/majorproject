"""Regression tests for Stage 11 project-wide audit fixes."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from inference import DEFAULT_YUNET_THRESHOLDS, GroupPhotoDeepfakeDetector as ExportedGroupDetector
from inference.group_photo_inference import GroupPhotoDeepfakeDetector as CanonicalGroupDetector
from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import EXPERIMENTAL_MILD_DISCLAIMER, DeepfakePredictor
from inference.video_inference import VideoDeepfakeDetector
from inference.web_demo import DemoRequestHandler


def _build_multipart(raw_bytes: bytes, filename: str = "sample.png", ctype: str = "image/png"):
    boundary = "----Stage11Boundary999"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode("utf-8") + raw_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


class _InProcessHandler(DemoRequestHandler):
    def __init__(self, method: str, path: str, body: bytes = b"", content_type: str = "application/json", content_length_override: str | None = None):
        self.path = path
        self.command = method
        cl_val = content_length_override if content_length_override is not None else str(len(body))
        self.headers = {"Content-Length": cl_val, "Content-Type": content_type}
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.request_version = "HTTP/1.1"
        self._headers_buffer = []
        self._status = 200

    def send_response(self, code, message=None):
        self._status = code

    def send_header(self, keyword, value):
        pass

    def end_headers(self):
        pass


class TestStage11AuditFixes(unittest.TestCase):
    """Verify BUG-001..BUG-009 and SEC-001..SEC-005 fixes."""

    @classmethod
    def setUpClass(cls):
        cls.legacy_ckpt = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        if cls.legacy_ckpt.exists():
            cls.pred_legacy = DeepfakePredictor(checkpoint_path=cls.legacy_ckpt, model_mode="legacy")
            DemoRequestHandler.predictor = cls.pred_legacy
            DemoRequestHandler.image_detector = ImageDeepfakeDetector(predictor=cls.pred_legacy)
            DemoRequestHandler.video_detector = VideoDeepfakeDetector(predictor=cls.pred_legacy)
            DemoRequestHandler.group_detector = CanonicalGroupDetector(predictor=cls.pred_legacy)
        else:
            cls.pred_legacy = None

    def test_package_export_and_thresholds(self):
        self.assertIs(ExportedGroupDetector, CanonicalGroupDetector)
        self.assertEqual(set(DEFAULT_YUNET_THRESHOLDS.keys()), {"image", "group", "video", "extraction"})

    def test_no_hardcoded_user_paths_in_pdf_generator(self):
        import generate_project_pdfs
        self.assertNotIn(".gemini", str(generate_project_pdfs.ARTIFACTS_DIR))
        self.assertEqual(generate_project_pdfs.ARTIFACTS_DIR, _PROJECT_ROOT / "outputs" / "pdf_artifacts")

    def test_multipart_preserves_trailing_crlf_hyphen_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            payload = b"\x89PNG\r\n\x1a\nTESTDATA\r\n--"
            body, ct = _build_multipart(payload, filename="trailing.png")
            h = _InProcessHandler("POST", "/api/predict", body, ct)
            saved_path, is_sample, responded = h._parse_multipart_upload(
                body, ct, up_dir, {".png"}, prefix="test"
            )
            self.assertFalse(responded)
            self.assertFalse(is_sample)
            self.assertIsNotNone(saved_path)
            self.assertEqual(saved_path.read_bytes(), payload)
            DemoRequestHandler._cleanup_temp_upload(saved_path, up_dir, is_sample)
            self.assertFalse(saved_path.exists())

    def test_malformed_content_length_and_empty_filename_return_400(self):
        h_cl = _InProcessHandler("POST", "/api/predict", b"", "application/json", content_length_override="abc")
        h_cl.do_POST()
        self.assertEqual(h_cl._status, 400)

        body, ct = _build_multipart(b"123", filename="")
        h_fn = _InProcessHandler("POST", "/api/predict", body, ct)
        h_fn.do_POST()
        self.assertEqual(h_fn._status, 400)

    def test_upload_cleanup_and_concurrent_same_filename(self):
        if self.pred_legacy is None:
            self.skipTest("Legacy checkpoint missing")
        sample_img = _PROJECT_ROOT / "dataset" / "group_samples" / "group_05_no_faces.png"
        if not sample_img.exists():
            self.skipTest("Sample image missing")

        prev_cwd = os.getcwd()
        os.chdir(_PROJECT_ROOT)
        try:
            up_dir = Path("outputs/demo_uploads")
            up_dir.mkdir(parents=True, exist_ok=True)
            before_files = set(p.name for p in up_dir.iterdir())
            raw_bytes = sample_img.read_bytes()

            errors = []
            def _worker():
                try:
                    body, ct = _build_multipart(raw_bytes, filename="same_name.png")
                    h = _InProcessHandler("POST", "/api/predict", body, ct)
                    h.do_POST()
                    resp = json.loads(h.wfile.getvalue().decode("utf-8"))
                    if resp.get("status") != "NO_FACE_DETECTED":
                        errors.append(resp)
                except Exception as exc:
                    errors.append(str(exc))

            threads = [threading.Thread(target=_worker) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            after_files = set(p.name for p in up_dir.iterdir())
            self.assertEqual(after_files, before_files)
        finally:
            os.chdir(prev_cwd)

    def test_short_video_deduplicates_indices_and_mild_disclaimer(self):
        mild_dir = _PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / "mild_70_30"
        src_vid = _PROJECT_ROOT / "dataset" / "source" / "original_sequences" / "youtube" / "c23" / "videos" / "866.mp4"
        if not (mild_dir / "fold_1" / "checkpoints" / "model.pt").exists() or not src_vid.exists():
            self.skipTest("mild_70_30 or sample video missing")

        pred_mild = DeepfakePredictor(model_mode="mild_70_30", ensemble_dir=mild_dir)
        vd = VideoDeepfakeDetector(predictor=pred_mild)

        with tempfile.TemporaryDirectory() as tmp:
            short_vid = Path(tmp) / "short_8.mp4"
            cap = cv2.VideoCapture(str(src_vid))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            vw = cv2.VideoWriter(str(short_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for _ in range(8):
                ok, fr = cap.read()
                if not ok:
                    break
                vw.write(fr)
            cap.release()
            vw.release()

            res = vd.detect_video(short_vid, include_thumbnails=False)
            self.assertEqual(res["status"], "SUCCESS")
            self.assertEqual(res["disclaimer"], EXPERIMENTAL_MILD_DISCLAIMER)
            indices = [f["frame_index"] for f in res["per_frame_results"]]
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(res["temporal_statistics"]["frames_sampled"], len(set(indices)))


if __name__ == "__main__":
    unittest.main()
