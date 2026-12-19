"""
Dataset Adapters & Integrity / Leakage Audit for External Deepfake Benchmarks.

Supports:
  - Celeb-DF (v2): Celeb-real, YouTube-real, Celeb-synthesis, List_of_testing_videos.txt
  - DFDC: sharded/test directories with metadata.json
  - DeeperForensics-1.0: source_videos & manipulated_videos with perturbation tags

Standardized manifest schema:
  dataset_name, subset_split, video_id, pair_or_subject_id, label_int (0=real, 1=fake),
  class_label, manipulation_type, perturbation_tag, video_path, sha256
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

VIDEO_EXTS: Set[str] = {".mp4", ".avi", ".mov", ".mkv"}

MANIFEST_COLUMNS: List[str] = [
    "dataset_name",
    "subset_split",
    "video_id",
    "pair_or_subject_id",
    "label_int",
    "class_label",
    "manipulation_type",
    "perturbation_tag",
    "video_path",
    "sha256",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it entirely into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ExternalDatasetAdapter(ABC):
    """Base interface for external deepfake video dataset adapters."""

    dataset_name: str = "external"

    def __init__(self, root_dir: Path, compute_hashes: bool = True) -> None:
        self.root_dir = Path(root_dir)
        self.compute_hashes = compute_hashes
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root_dir}")

    @abstractmethod
    def build_manifest(self, max_videos: Optional[int] = None) -> pd.DataFrame:
        """Scan dataset directory and return standardized manifest DataFrame."""

    def _finalize_df(self, rows: List[Dict], max_videos: Optional[int] = None) -> pd.DataFrame:
        if max_videos is not None and max_videos > 0:
            rows = rows[:max_videos]
        df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
        if not df.empty:
            df = df.sort_values(["dataset_name", "subset_split", "video_id"]).reset_index(drop=True)
        return df


class CelebDFAdapter(ExternalDatasetAdapter):
    """
    Adapter for Celeb-DF (v1/v2).

    Note on official `List_of_testing_videos.txt`:
      Celeb-DF uses `1 <rel_path>` for REAL and `0 <rel_path>` for FAKE.
      This adapter normalizes to project standard: `0 = real`, `1 = deepfake`.
    """

    dataset_name = "celeb_df"

    def __init__(
        self,
        root_dir: Path,
        use_official_test_list: bool = True,
        compute_hashes: bool = True,
    ) -> None:
        super().__init__(root_dir, compute_hashes=compute_hashes)
        self.use_official_test_list = use_official_test_list

    def build_manifest(self, max_videos: Optional[int] = None) -> pd.DataFrame:
        rows: List[Dict] = []
        test_list_path = self.root_dir / "List_of_testing_videos.txt"

        if self.use_official_test_list and test_list_path.exists():
            with open(test_list_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    celeb_flag = int(parts[0])
                    # Celeb-DF convention: 1 = real, 0 = fake -> normalize to 0 = real, 1 = deepfake
                    label_int = 0 if celeb_flag == 1 else 1
                    rel_path = Path(parts[1])
                    vpath = self.root_dir / rel_path
                    if not vpath.exists():
                        continue
                    subject_id = vpath.stem.split("_")[0]
                    rows.append({
                        "dataset_name": self.dataset_name,
                        "subset_split": "official_test",
                        "video_id": vpath.stem,
                        "pair_or_subject_id": subject_id,
                        "label_int": label_int,
                        "class_label": "real" if label_int == 0 else "deepfake",
                        "manipulation_type": "original" if label_int == 0 else "celeb_synthesis",
                        "perturbation_tag": "clean",
                        "video_path": str(vpath.resolve()),
                        "sha256": sha256_file(vpath) if self.compute_hashes else "",
                    })
            return self._finalize_df(rows, max_videos=max_videos)

        folder_specs = [
            ("Celeb-real", 0, "original"),
            ("YouTube-real", 0, "original"),
            ("Celeb-synthesis", 1, "celeb_synthesis"),
        ]
        for folder_name, label_int, manip in folder_specs:
            fdir = self.root_dir / folder_name
            if not fdir.exists():
                continue
            for vpath in sorted(fdir.rglob("*")):
                if vpath.is_file() and vpath.suffix.lower() in VIDEO_EXTS:
                    rows.append({
                        "dataset_name": self.dataset_name,
                        "subset_split": folder_name,
                        "video_id": vpath.stem,
                        "pair_or_subject_id": vpath.stem.split("_")[0],
                        "label_int": label_int,
                        "class_label": "real" if label_int == 0 else "deepfake",
                        "manipulation_type": manip,
                        "perturbation_tag": "clean",
                        "video_path": str(vpath.resolve()),
                        "sha256": sha256_file(vpath) if self.compute_hashes else "",
                    })
        return self._finalize_df(rows, max_videos=max_videos)


class DFDCAdapter(ExternalDatasetAdapter):
    """Adapter for DFDC directories containing `metadata.json` files."""

    dataset_name = "dfdc"

    def build_manifest(self, max_videos: Optional[int] = None) -> pd.DataFrame:
        rows: List[Dict] = []
        meta_files = sorted(self.root_dir.rglob("metadata.json"))
        if not meta_files:
            raise FileNotFoundError(f"No metadata.json found under DFDC root: {self.root_dir}")

        for meta_path in meta_files:
            shard_dir = meta_path.parent
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            for fname, info in sorted(meta.items()):
                vpath = shard_dir / fname
                if not vpath.exists() or vpath.suffix.lower() not in VIDEO_EXTS:
                    continue
                raw_label = str(info.get("label", "")).strip().upper()
                if raw_label not in {"REAL", "FAKE"}:
                    continue
                label_int = 0 if raw_label == "REAL" else 1
                orig = info.get("original")
                subject_id = Path(orig).stem if orig else vpath.stem
                rows.append({
                    "dataset_name": self.dataset_name,
                    "subset_split": str(info.get("split", shard_dir.name)),
                    "video_id": vpath.stem,
                    "pair_or_subject_id": subject_id,
                    "label_int": label_int,
                    "class_label": "real" if label_int == 0 else "deepfake",
                    "manipulation_type": "original" if label_int == 0 else "dfdc_fake",
                    "perturbation_tag": "dfdc_wild",
                    "video_path": str(vpath.resolve()),
                    "sha256": sha256_file(vpath) if self.compute_hashes else "",
                })
        return self._finalize_df(rows, max_videos=max_videos)


class DeeperForensicsAdapter(ExternalDatasetAdapter):
    """
    Adapter for DeeperForensics-1.0.

    Supports `source_videos/` (`real`) + `manipulated_videos/` (`deepfake`) or
    `real/` + `fake/` directories, preserving subfolder perturbation tags
    (e.g. `clean`, `CS`, `CC`, `BW`, `GNC`, `GB`, `JPEG`, `VC`).
    """

    dataset_name = "deeperforensics"

    def build_manifest(self, max_videos: Optional[int] = None) -> pd.DataFrame:
        rows: List[Dict] = []
        folder_specs = [
            ("source_videos", 0, "original"),
            ("real", 0, "original"),
            ("manipulated_videos", 1, "deeperforensics_end2end"),
            ("fake", 1, "deeperforensics_end2end"),
        ]
        for folder_name, label_int, manip in folder_specs:
            fdir = self.root_dir / folder_name
            if not fdir.exists():
                continue
            for vpath in sorted(fdir.rglob("*")):
                if not (vpath.is_file() and vpath.suffix.lower() in VIDEO_EXTS):
                    continue
                rel_parts = vpath.relative_to(fdir).parts
                pert_tag = rel_parts[0] if len(rel_parts) > 1 else "clean"
                rows.append({
                    "dataset_name": self.dataset_name,
                    "subset_split": folder_name,
                    "video_id": vpath.stem,
                    "pair_or_subject_id": vpath.stem.split("_")[0],
                    "label_int": label_int,
                    "class_label": "real" if label_int == 0 else "deepfake",
                    "manipulation_type": manip,
                    "perturbation_tag": pert_tag,
                    "video_path": str(vpath.resolve()),
                    "sha256": sha256_file(vpath) if self.compute_hashes else "",
                })
        return self._finalize_df(rows, max_videos=max_videos)


ADAPTER_REGISTRY = {
    "celeb_df": CelebDFAdapter,
    "dfdc": DFDCAdapter,
    "deeperforensics": DeeperForensicsAdapter,
}


def verify_external_integrity(
    manifest_df: pd.DataFrame,
    ffpp_audit_path: Optional[Path] = None,
) -> Dict:
    """
    Verify zero SHA-256 overlap with FaceForensics++ training videos and
    zero duplicate video paths/hashes within the external manifest.
    """
    ffpp_hashes: Set[str] = set()
    if ffpp_audit_path is not None and Path(ffpp_audit_path).exists():
        with open(ffpp_audit_path, "r", encoding="utf-8") as f:
            audit_data = json.load(f)
        ffpp_hashes = set(audit_data.get("source_video_sha256", {}).values())

    ext_hashes = [h for h in manifest_df["sha256"].tolist() if h]
    ffpp_overlap = sorted(set(ext_hashes) & ffpp_hashes)
    dup_paths = manifest_df[manifest_df["video_path"].duplicated()]["video_path"].tolist()
    dup_hashes = (
        manifest_df[manifest_df["sha256"].ne("") & manifest_df["sha256"].duplicated()]["sha256"].tolist()
    )

    is_clean = len(ffpp_overlap) == 0 and len(dup_paths) == 0 and len(dup_hashes) == 0
    return {
        "is_leak_free": is_clean,
        "n_videos": int(len(manifest_df)),
        "n_real": int((manifest_df["label_int"] == 0).sum()) if not manifest_df.empty else 0,
        "n_fake": int((manifest_df["label_int"] == 1).sum()) if not manifest_df.empty else 0,
        "ffpp_sha256_overlap_count": len(ffpp_overlap),
        "ffpp_sha256_overlap": ffpp_overlap,
        "duplicate_paths_count": len(dup_paths),
        "duplicate_hashes_count": len(dup_hashes),
    }
