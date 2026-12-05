"""
Fold schedule and strict pair/source-video leakage audit utilities for the
5-Fold Leave-One-Pair-Out (LOPO) independent evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import pandas as pd


@dataclass(frozen=True)
class FoldSpec:
    """Definition of one Leave-One-Pair-Out fold."""

    fold: int
    train_pairs: Tuple[str, ...]
    val_pair: str
    test_pair: str


# Approved Latin-balanced 5-Fold LOPO Schedule:
# Every pair appears exactly 3x in Train, 1x in Validation, and 1x in Test.
APPROVED_FOLDS: Tuple[FoldSpec, ...] = (
    FoldSpec(
        fold=1,
        train_pairs=("183_253", "469_481", "585_599"),
        val_pair="672_720",
        test_pair="866_878",
    ),
    FoldSpec(
        fold=2,
        train_pairs=("183_253", "469_481", "866_878"),
        val_pair="585_599",
        test_pair="672_720",
    ),
    FoldSpec(
        fold=3,
        train_pairs=("183_253", "672_720", "866_878"),
        val_pair="469_481",
        test_pair="585_599",
    ),
    FoldSpec(
        fold=4,
        train_pairs=("585_599", "672_720", "866_878"),
        val_pair="183_253",
        test_pair="469_481",
    ),
    FoldSpec(
        fold=5,
        train_pairs=("469_481", "585_599", "672_720"),
        val_pair="866_878",
        test_pair="183_253",
    ),
)


def extract_subject_tokens(video_ids: List[str]) -> Set[str]:
    """Split bidirectional video IDs (e.g. '866_878') into atomic subject IDs."""
    tokens: Set[str] = set()
    for vid in video_ids:
        for part in str(vid).split("_"):
            if part:
                tokens.add(part)
    return tokens


def audit_fold_schedule_completeness(folds: Tuple[FoldSpec, ...] = APPROVED_FOLDS) -> Dict:
    """
    Verify mathematically that:
      - Every pair appears exactly once in test, once in val, and 3x in train.
      - No pair appears in more than one split within any fold.
    """
    all_pairs = sorted({p for f in folds for p in (*f.train_pairs, f.val_pair, f.test_pair)})
    test_counts = {p: sum(1 for f in folds if f.test_pair == p) for p in all_pairs}
    val_counts = {p: sum(1 for f in folds if f.val_pair == p) for p in all_pairs}
    train_counts = {p: sum(1 for f in folds if p in f.train_pairs) for p in all_pairs}

    for p in all_pairs:
        if test_counts[p] != 1:
            raise AssertionError(f"Pair {p} appears {test_counts[p]} times in test (expected 1).")
        if val_counts[p] != 1:
            raise AssertionError(f"Pair {p} appears {val_counts[p]} times in val (expected 1).")
        if train_counts[p] != 3:
            raise AssertionError(f"Pair {p} appears {train_counts[p]} times in train (expected 3).")

    for f in folds:
        tr, va, te = set(f.train_pairs), {f.val_pair}, {f.test_pair}
        if (tr & va) or (tr & te) or (va & te) or len(tr | va | te) != 5:
            raise AssertionError(f"Invalid partition in fold {f.fold}: {f}")

    return {
        "total_pairs": len(all_pairs),
        "all_pairs": all_pairs,
        "test_counts": test_counts,
        "val_counts": val_counts,
        "train_counts": train_counts,
        "latin_balanced": True,
    }


def verify_dataframe_fold_leakage(df: pd.DataFrame, fold_spec: FoldSpec) -> Dict:
    """
    Verify on the actual frame manifest dataframe that Train/Val/Test partitions
    for `fold_spec` have ZERO overlap in pair_id, atomic source_video_id, stem, or image_path.
    """
    train_df = df[df["pair_id"].isin(fold_spec.train_pairs)]
    val_df = df[df["pair_id"] == fold_spec.val_pair]
    test_df = df[df["pair_id"] == fold_spec.test_pair]

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"Fold {fold_spec.fold} produced an empty split!")

    splits = {"train": train_df, "val": val_df, "test": test_df}
    pair_sets = {k: set(v["pair_id"].astype(str)) for k, v in splits.items()}
    video_sets = {k: set(v["source_video_id"].astype(str)) for k, v in splits.items()}
    subject_sets = {k: extract_subject_tokens(v["source_video_id"].astype(str).tolist()) for k, v in splits.items()}
    stem_sets = {k: set(v["stem"].astype(str)) for k, v in splits.items()}
    path_sets = {k: set(v["image_path"].astype(str)) for k, v in splits.items()}

    checks = {}
    for label, sets_dict in [
        ("pair_id", pair_sets),
        ("source_video_id", video_sets),
        ("atomic_subject_id", subject_sets),
        ("stem", stem_sets),
        ("image_path", path_sets),
    ]:
        tv = sorted(sets_dict["train"] & sets_dict["val"])
        tt = sorted(sets_dict["train"] & sets_dict["test"])
        vt = sorted(sets_dict["val"] & sets_dict["test"])
        if tv or tt or vt:
            raise ValueError(
                f"DATA LEAKAGE detected in fold {fold_spec.fold} for '{label}': "
                f"train&val={tv}, train&test={tt}, val&test={vt}"
            )
        checks[label] = {"train_val_overlap": [], "train_test_overlap": [], "val_test_overlap": []}

    return {
        "fold": fold_spec.fold,
        "is_leak_free": True,
        "pairs": {k: sorted(v) for k, v in pair_sets.items()},
        "source_videos": {k: sorted(v) for k, v in video_sets.items()},
        "atomic_subjects": {k: sorted(v) for k, v in subject_sets.items()},
        "sample_counts": {k: int(len(v)) for k, v in splits.items()},
        "class_balance": {
            k: {
                "real": int((v["true_label"] == 0).sum()),
                "deepfake": int((v["true_label"] == 1).sum()),
            }
            for k, v in splits.items()
        },
        "overlap_checks": checks,
    }
