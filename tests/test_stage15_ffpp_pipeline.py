"""Stage 15 regression tests for multi-method FF++ manifest, identity-disjoint folds, and feature caching."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from preprocessing.ffpp_manifest import (
    FFPP_MANIPULATION_METHODS,
    build_identity_disjoint_folds,
    extract_ffpp_manifest_features,
    resolve_compute_device,
    scan_ffpp_dataset,
    verify_identity_disjoint_folds,
)


class TestStage15FFPPPipeline(unittest.TestCase):
    """Verify multi-method FF++ scanning, Celeb-DF exclusion, identity-disjoint folds, and extraction."""

    def test_scan_existing_five_ffpp_pairs_and_5fold_audit(self):
        src_dir = _PROJECT_ROOT / "dataset" / "source"
        if not src_dir.exists():
            self.skipTest("FF++ source directory missing")

        df = scan_ffpp_dataset(src_dir, methods=("Deepfakes",), compressions=("c23",))
        self.assertEqual(len(df), 20)
        self.assertEqual(int((df["label_int"] == 0).sum()), 10)
        self.assertEqual(int((df["label_int"] == 1).sum()), 10)
        self.assertEqual(df["identity_group"].nunique(), 5)

        folds = build_identity_disjoint_folds(df, n_folds=5, seed=42)
        audit = verify_identity_disjoint_folds(folds, df)
        self.assertTrue(audit["all_folds_leak_free"])
        self.assertEqual(audit["n_folds"], 5)
        for fk, fv in audit["folds"].items():
            self.assertEqual(fv["n_train"], 12)
            self.assertEqual(fv["n_val"], 4)
            self.assertEqual(fv["n_test"], 4)
            self.assertEqual(fv["identity_overlap_count"], 0)
            self.assertEqual(fv["pair_overlap_count"], 0)

    def test_multi_method_and_c23_c40_scanning_with_shared_identity_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 5 disjoint pairs across all 4 methods + c23/c40
            pairs = [("001", "002"), ("003", "004"), ("005", "006"), ("007", "008"), ("009", "010")]
            for comp in ("c23", "c40"):
                orig = root / "original_sequences" / "youtube" / comp / "videos"
                orig.mkdir(parents=True, exist_ok=True)
                for a, b in pairs:
                    (orig / f"{a}.mp4").write_bytes(b"fake_mp4")
                    (orig / f"{b}.mp4").write_bytes(b"fake_mp4")
                for method in FFPP_MANIPULATION_METHODS:
                    mdir = root / "manipulated_sequences" / method / comp / "videos"
                    mdir.mkdir(parents=True, exist_ok=True)
                    for a, b in pairs:
                        (mdir / f"{a}_{b}.mp4").write_bytes(b"fake_mp4")

            df = scan_ffpp_dataset(root, methods=FFPP_MANIPULATION_METHODS, compressions=("c23", "c40"))
            # 2 compressions * (10 orig + 4 methods * 5 fakes) = 60 videos
            self.assertEqual(len(df), 60)
            self.assertEqual(set(df["compression"]), {"c23", "c40"})
            self.assertEqual(set(df["manipulation_type"]), {"original", *FFPP_MANIPULATION_METHODS})

            folds = build_identity_disjoint_folds(df, n_folds=5, seed=42)
            audit = verify_identity_disjoint_folds(folds, df)
            self.assertTrue(audit["all_folds_leak_free"])

    def test_celeb_df_exclusion_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            celeb = Path(tmp) / "Celeb-DF-v2"
            celeb.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                scan_ffpp_dataset(celeb)

    def test_device_resolution_and_feature_extraction_caching(self):
        self.assertIn(resolve_compute_device("auto"), {"cpu", "cuda"})
        self.assertEqual(resolve_compute_device("cpu"), "cpu")

        src_dir = _PROJECT_ROOT / "dataset" / "source"
        if not src_dir.exists():
            self.skipTest("FF++ source directory missing")

        df = scan_ffpp_dataset(src_dir, methods=("Deepfakes",), compressions=("c23",))
        sub_df = df.iloc[:2].copy()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fdf, X, geom = extract_ffpp_manifest_features(sub_df, out_dir, device="cpu", num_frames=2)
            self.assertGreater(len(fdf), 0)
            self.assertEqual(X.shape, (len(fdf), 926))
            self.assertEqual(geom.shape, (len(fdf), 2))
            self.assertTrue(np.all(np.isfinite(X)))
            # Verify cache reload works
            fdf2, X2, geom2 = extract_ffpp_manifest_features(sub_df, out_dir, device="cpu", num_frames=2)
            self.assertTrue(np.allclose(X, X2))


if __name__ == "__main__":
    unittest.main()
