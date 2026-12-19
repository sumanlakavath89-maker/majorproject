"""Unit tests for the external dataset evaluation pipeline (no external downloads required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from external_dataset_evaluation.dataset_adapters import (
    CelebDFAdapter,
    DFDCAdapter,
    DeeperForensicsAdapter,
    verify_external_integrity,
)
from external_dataset_evaluation.extract_external_features import sample_and_detect_video_faces
from external_dataset_evaluation.run_external_evaluation import (
    aggregate_video_predictions,
    compute_binary_metrics,
    compute_ece,
    predict_frozen_model,
)
from external_dataset_evaluation.visualize_external_results import generate_external_figures


def _write_dummy_mp4(path: Path, n_frames: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(n_frames):
        frame = np.full((64, 64, 3), (i * 25) % 255, dtype=np.uint8)
        vw.write(frame)
    vw.release()


class TestExternalDatasetEvaluation(unittest.TestCase):
    """Verify adapters, leakage checks, frozen inference, metrics, and figure generation."""

    def test_celebdf_adapter_normalizes_inverted_test_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_dummy_mp4(root / "Celeb-real" / "id0_0001.mp4")
            _write_dummy_mp4(root / "Celeb-synthesis" / "id0_id1_0001.mp4")
            (root / "List_of_testing_videos.txt").write_text(
                "1 Celeb-real/id0_0001.mp4\n0 Celeb-synthesis/id0_id1_0001.mp4\n",
                encoding="utf-8",
            )
            df = CelebDFAdapter(root, use_official_test_list=True).build_manifest()
            self.assertEqual(len(df), 2)
            row_real = df[df["video_id"] == "id0_0001"].iloc[0]
            row_fake = df[df["video_id"] == "id0_id1_0001"].iloc[0]
            self.assertEqual(int(row_real["label_int"]), 0)
            self.assertEqual(int(row_fake["label_int"]), 1)

    def test_dfdc_adapter_parses_metadata_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dfdc_train_part_0"
            _write_dummy_mp4(root / "real_vid.mp4")
            _write_dummy_mp4(root / "fake_vid.mp4")
            (root / "metadata.json").write_text(
                json.dumps({
                    "real_vid.mp4": {"label": "REAL", "split": "train"},
                    "fake_vid.mp4": {"label": "FAKE", "original": "real_vid.mp4", "split": "train"},
                }),
                encoding="utf-8",
            )
            df = DFDCAdapter(Path(tmp)).build_manifest()
            self.assertEqual(len(df), 2)
            self.assertEqual(int(df[df["video_id"] == "real_vid"]["label_int"].iloc[0]), 0)
            self.assertEqual(int(df[df["video_id"] == "fake_vid"]["label_int"].iloc[0]), 1)
            self.assertEqual(df[df["video_id"] == "fake_vid"]["pair_or_subject_id"].iloc[0], "real_vid")

    def test_deeperforensics_adapter_preserves_perturbation_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_dummy_mp4(root / "source_videos" / "actor_01.mp4")
            _write_dummy_mp4(root / "manipulated_videos" / "GNC" / "actor_01_swap.mp4")
            df = DeeperForensicsAdapter(root).build_manifest()
            self.assertEqual(len(df), 2)
            fake_row = df[df["label_int"] == 1].iloc[0]
            self.assertEqual(fake_row["perturbation_tag"], "GNC")

    def test_verify_external_integrity_detects_ffpp_overlap(self):
        ffpp_audit = _PROJECT_ROOT / "video_level_robustness_evaluation" / "integrity_and_leakage_audit.json"
        if not ffpp_audit.exists():
            self.skipTest("FF++ audit json missing")
        audit_data = json.loads(ffpp_audit.read_text(encoding="utf-8"))
        leaked_hash = next(iter(audit_data["source_video_sha256"].values()))

        df_bad = pd.DataFrame([{
            "dataset_name": "celeb_df",
            "subset_split": "test",
            "video_id": "v1",
            "pair_or_subject_id": "s1",
            "label_int": 0,
            "class_label": "real",
            "manipulation_type": "original",
            "perturbation_tag": "clean",
            "video_path": "/tmp/v1.mp4",
            "sha256": leaked_hash,
        }])
        res_bad = verify_external_integrity(df_bad, ffpp_audit_path=ffpp_audit)
        self.assertFalse(res_bad["is_leak_free"])
        self.assertEqual(res_bad["ffpp_sha256_overlap_count"], 1)

        df_ok = df_bad.copy()
        df_ok["sha256"] = "0" * 64
        res_ok = verify_external_integrity(df_ok, ffpp_audit_path=ffpp_audit)
        self.assertTrue(res_ok["is_leak_free"])

    def test_short_video_frame_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp) / "short.mp4"
            _write_dummy_mp4(vpath, n_frames=6)

            class _DummyDetector:
                def setInputSize(self, sz): pass
                def detect(self, frame): return 0, None

            succ, fails, attempted = sample_and_detect_video_faces(vpath, _DummyDetector(), num_frames=32)
            self.assertEqual(len(succ), 0)
            self.assertLessEqual(attempted, 6)
            self.assertEqual(len(fails), attempted)

    def test_frozen_inference_metrics_and_visualization(self):
        legacy_ckpt = _PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
        mild_ckpt = _PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / "mild_70_30" / "fold_1" / "checkpoints" / "model.pt"
        if not legacy_ckpt.exists() or not mild_ckpt.exists():
            self.skipTest("Checkpoints missing")

        rng = np.random.default_rng(7)
        X_raw = rng.normal(0.0, 1.0, size=(12, 926)).astype(np.float32)
        geom_raw = np.column_stack([np.full(12, 40000.0), np.full(12, 0.75)]).astype(np.float32)

        for model_name in ("legacy", "mild_70_30"):
            out = predict_frozen_model(model_name, X_raw, geom_raw)
            self.assertEqual(out["prob"].shape, (12,))
            self.assertTrue(np.all((out["prob"] >= 0.0) & (out["prob"] <= 1.0)))

        # Verify metric & visualization pipeline end-to-end on synthetic frame predictions
        frame_df = pd.DataFrame({
            "dataset_name": ["celeb_df"] * 12,
            "subset_split": ["official_test"] * 12,
            "video_id": ["v_real_1"] * 4 + ["v_real_2"] * 2 + ["v_fake_1"] * 4 + ["v_fake_2"] * 2,
            "pair_or_subject_id": ["s1"] * 6 + ["s2"] * 6,
            "label_int": [0] * 6 + [1] * 6,
            "class_label": ["real"] * 6 + ["deepfake"] * 6,
            "perturbation_tag": ["clean"] * 12,
            "prob_legacy": [0.1, 0.2, 0.15, 0.25, 0.3, 0.2, 0.8, 0.9, 0.85, 0.75, 0.7, 0.88],
            "prob_mild_70_30": [0.2, 0.25, 0.18, 0.22, 0.35, 0.28, 0.82, 0.91, 0.84, 0.79, 0.73, 0.86],
        })
        audit_df = pd.DataFrame({
            "dataset_name": ["celeb_df"] * 4,
            "perturbation_tag": ["clean"] * 4,
            "frames_detected": [4, 2, 4, 2],
        })
        vdf, sdf, pdf = aggregate_video_predictions(frame_df, audit_df, ["legacy", "mild_70_30"])
        self.assertEqual(len(vdf), 4 * 2 * 3)
        self.assertEqual(len(sdf), 2 * 3)
        self.assertTrue(np.allclose(sdf["balanced_accuracy"].to_numpy(), 1.0))
        self.assertLessEqual(compute_ece(np.array([0, 1]), np.array([0.1, 0.9])), 0.15)
        bm = compute_binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertEqual(bm["fpr"], 0.0)
        self.assertEqual(bm["fnr"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            vcsv = tdir / "v.csv"
            scsv = tdir / "s.csv"
            vdf.to_csv(vcsv, index=False)
            sdf.to_csv(scsv, index=False)
            figs = generate_external_figures(vcsv, scsv, figures_dir=tdir / "figures")
            self.assertEqual(len(figs), 2)
            for fp in figs:
                self.assertTrue(fp.exists())

    def test_extract_external_dataset_features_real_face_926d(self):
        sample_vid = _PROJECT_ROOT / "dataset" / "source" / "original_sequences" / "youtube" / "c23" / "videos" / "183.mp4"
        if not sample_vid.exists():
            self.skipTest("Sample FF++ video 183.mp4 missing")

        from external_dataset_evaluation.extract_external_features import extract_external_dataset_features

        manifest_df = pd.DataFrame([{
            "dataset_name": "ffpp_smoke",
            "subset_split": "smoke",
            "video_id": "183",
            "pair_or_subject_id": "183",
            "label_int": 0,
            "class_label": "real",
            "manipulation_type": "original",
            "perturbation_tag": "clean",
            "video_path": str(sample_vid),
            "sha256": "0" * 64,
        }])
        with tempfile.TemporaryDirectory() as tmp:
            frames_df, X_raw, geom_raw, audit_df = extract_external_dataset_features(
                manifest_df, output_dir=Path(tmp), num_frames=2, force_recompute=True
            )
            self.assertGreater(len(frames_df), 0)
            self.assertEqual(X_raw.shape, (len(frames_df), 926))
            self.assertEqual(geom_raw.shape, (len(frames_df), 2))
            self.assertTrue(np.all(np.isfinite(X_raw)))
            self.assertTrue(np.all(np.isfinite(geom_raw)))
            self.assertEqual(int(audit_df["frames_detected"].iloc[0]), len(frames_df))

    def test_imported_predict_all_six_frozen_models(self):
        from external_dataset_evaluation.run_external_evaluation import ALL_SUPPORTED_MODELS

        if not (_PROJECT_ROOT / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt").exists():
            self.skipTest("Legacy checkpoint missing")
        if not (_PROJECT_ROOT / "vit_debiasing_fusion_experiment" / "folds" / "fft_dom_vit25" / "fold_1" / "pipeline.pkl").exists():
            self.skipTest("fft_dom_vit25 pipeline missing")

        # Explicitly verify __main__ does NOT need FeatureTransformPipeline bound
        main_mod = sys.modules.get("__main__")
        self.assertFalse(hasattr(main_mod, "FeatureTransformPipeline"))

        rng = np.random.default_rng(11)
        X_raw = rng.normal(0.0, 1.0, size=(6, 926)).astype(np.float32)
        geom_raw = np.column_stack([np.full(6, 40000.0), np.full(6, 0.75)]).astype(np.float32)

        for model_name in ALL_SUPPORTED_MODELS:
            out = predict_frozen_model(model_name, X_raw, geom_raw)
            self.assertEqual(out["prob"].shape, (6,), msg=model_name)
            self.assertTrue(np.all(np.isfinite(out["logit"])), msg=model_name)
            self.assertTrue(np.all((out["prob"] >= 0.0) & (out["prob"] <= 1.0)), msg=model_name)

    def test_vit_scale_residual_log_bbox_area_contract(self):
        from external_dataset_evaluation.run_external_evaluation import prepare_vit_scale_residual_geometry

        pipe_path = _PROJECT_ROOT / "vit_debiasing_fusion_experiment" / "folds" / "vit_scale_residual" / "fold_1" / "pipeline.pkl"
        if not pipe_path.exists():
            self.skipTest("vit_scale_residual pipeline missing")

        raw_geom = np.array([[40000.0, 0.75], [24175.0, 0.73]], dtype=np.float32)
        log_geom = prepare_vit_scale_residual_geometry(raw_geom)
        self.assertTrue(np.allclose(log_geom[:, 0], np.log(raw_geom[:, 0]), atol=1e-5))
        self.assertTrue(np.allclose(log_geom[:, 1], raw_geom[:, 1]))

        # Must not double-log already-logged geometry
        no_double = prepare_vit_scale_residual_geometry(log_geom)
        self.assertTrue(np.allclose(no_double, log_geom, atol=1e-6))

        rng = np.random.default_rng(19)
        X_raw = rng.normal(0.0, 1.0, size=(2, 926)).astype(np.float32)
        out_from_raw = predict_frozen_model("vit_scale_residual", X_raw, raw_geom)
        out_from_log = predict_frozen_model("vit_scale_residual", X_raw, log_geom)
        self.assertTrue(np.allclose(out_from_raw["prob"], out_from_log["prob"], atol=1e-6))
        self.assertTrue(np.all(np.isfinite(out_from_raw["prob"])))


if __name__ == "__main__":
    unittest.main()
