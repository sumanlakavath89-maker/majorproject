import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from improved_lopo_evaluation.run_improved_lopo import (
    BalancedLayerNormFusionMLP,
    normalize_sample_modalities,
)
from pilot_2pair_evaluation.run_seven_group_lopo import (
    DEFAULT_OUTPUT_DIR,
    FORBIDDEN_OUTPUT_DIRS,
    build_and_verify_seven_folds,
    load_combined_seven_group_data,
    normalize_target_ids,
    prepare_fold_features,
    validate_output_dir,
)


class TestSevenGroupLopoSetup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest_df, cls.X_all = load_combined_seven_group_data()
        cls.folds, cls.audit = build_and_verify_seven_folds(cls.manifest_df)

    def test_combined_cache_contract_and_balance(self) -> None:
        self.assertEqual(len(self.manifest_df), 896)
        self.assertEqual(self.X_all.shape, (896, 926))
        self.assertEqual(self.X_all.dtype, np.float32)
        self.assertTrue(np.isfinite(self.X_all).all())
        self.assertEqual(int((self.manifest_df["label_int"] == 0).sum()), 448)
        self.assertEqual(int((self.manifest_df["label_int"] == 1).sum()), 448)
        self.assertEqual(self.manifest_df["identity_group"].nunique(), 7)
        self.assertEqual(self.manifest_df["video_id"].nunique(), 28)

        tgt = self.manifest_df["target_id"].astype(str)
        self.assertFalse(tgt.isin(["", "nan", "None", "NA"]).any())

    def test_seven_folds_balance_and_leak_free(self) -> None:
        self.assertEqual(len(self.folds), 7)
        self.assertTrue(self.audit["all_folds_leak_free"])

        seen_val = set()
        seen_test = set()
        for f_num, f_info in self.folds.items():
            tr = self.manifest_df[f_info["train_mask"]]
            va = self.manifest_df[f_info["val_mask"]]
            te = self.manifest_df[f_info["test_mask"]]

            self.assertEqual(len(tr), 640)
            self.assertEqual(len(va), 128)
            self.assertEqual(len(te), 128)
            self.assertEqual(int((tr["label_int"] == 0).sum()), 320)
            self.assertEqual(int((va["label_int"] == 0).sum()), 64)
            self.assertEqual(int((te["label_int"] == 0).sum()), 64)

            seen_val.update(f_info["val_groups"])
            seen_test.update(f_info["test_groups"])

        self.assertEqual(len(seen_val), 7)
        self.assertEqual(len(seen_test), 7)

    def test_leakage_detection_rejects_actor_or_frame_overlap(self) -> None:
        bad_df = self.manifest_df.copy()
        f1 = self.folds[1]
        tr_idx = bad_df.index[f1["train_mask"]][0]
        te_idx = bad_df.index[f1["test_mask"]][0]
        bad_df.loc[te_idx, "source_id"] = bad_df.loc[tr_idx, "source_id"]
        with self.assertRaises(AssertionError):
            build_and_verify_seven_folds(bad_df)

        bad_frame_df = self.manifest_df.copy()
        bad_frame_df.loc[te_idx, "video_id"] = bad_frame_df.loc[tr_idx, "video_id"]
        bad_frame_df.loc[te_idx, "frame_index"] = bad_frame_df.loc[tr_idx, "frame_index"]
        with self.assertRaises(AssertionError):
            build_and_verify_seven_folds(bad_frame_df)

    def test_preprocessing_isolation_train_only_scalers(self) -> None:
        X_fft_norm, X_vit_norm = normalize_sample_modalities(self.X_all)
        f1 = self.folds[1]
        prep = prepare_fold_features(
            self.X_all,
            X_fft_norm,
            X_vit_norm,
            f1["train_mask"],
            f1["val_mask"],
            f1["test_mask"],
        )
        sc_raw_fft = prep["scalers"]["sc_raw_fft"]
        expected_tr_mean = self.X_all[f1["train_mask"], :158].astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(sc_raw_fft.mean_, expected_tr_mean, rtol=1e-6, atol=1e-6)
        full_mean = self.X_all[:, :158].astype(np.float64).mean(axis=0)
        self.assertGreater(np.max(np.abs(sc_raw_fft.mean_ - full_mean)), 1e-3)

        Xfus_tr, Xfus_va, Xfus_te = prep["Xfus"]
        self.assertEqual(Xfus_tr.shape, (640, 926))
        self.assertEqual(Xfus_va.shape, (128, 926))
        self.assertEqual(Xfus_te.shape, (128, 926))
        self.assertTrue(np.isfinite(Xfus_tr).all())
        self.assertTrue(np.isfinite(Xfus_va).all())
        self.assertTrue(np.isfinite(Xfus_te).all())

    def test_model_compatibility_and_output_path_isolation(self) -> None:
        model = BalancedLayerNormFusionMLP(in_features=926)
        probs = model.predict_proba(np.zeros((8, 926), dtype=np.float32))
        self.assertEqual(probs.shape, (8,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

        validated = validate_output_dir(DEFAULT_OUTPUT_DIR)
        self.assertEqual(validated, DEFAULT_OUTPUT_DIR.resolve())

        for forbidden in FORBIDDEN_OUTPUT_DIRS:
            with self.assertRaises(ValueError):
                validate_output_dir(forbidden)
            with self.assertRaises(ValueError):
                validate_output_dir(forbidden / "nested_dir")


if __name__ == "__main__":
    unittest.main()
