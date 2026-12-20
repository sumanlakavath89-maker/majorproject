"""
Stage 33C — Build Leak-Free Group Image Evaluation Dataset & Manifest.

Generates:
- 50 base synthetic group scenes (2-5, 6-10, 10+ faces; all-real, all-fake, mixed)
  strictly from the 32 unseen Stage 26 FF++ pairs.
- 60 documented degradation variants (small_face, blur, occlusion, jpeg_q75/q50/q30).
- Unified group_gt_manifest.json including 12 genuine CC0/PD natural multi-face
  photos and 5 CC0/PD zero-face controls (127 images total).
- leakage_audit.json and annotation_integrity_report.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.video_dataset import ensure_yunet_model

STAGING_FFPP = EVAL_DIR / "staging_ffpp_c23"
NATURAL_DIR = EVAL_DIR / "natural_real_controls"
ZERO_DIR = EVAL_DIR / "zero_face_controls"
SYN_BASE_DIR = EVAL_DIR / "scenes" / "synthetic_base"
SYN_DEG_DIR = EVAL_DIR / "scenes" / "synthetic_degraded"

SEED = 42
PANEL_H = 260


def extract_unseen_face_panels(detector: cv2.FaceDetectorYN) -> List[Dict]:
    """Extract one clean face-centered panel per unseen video (32 pairs = 128 videos)."""
    src_df = pd.read_csv(EVAL_DIR / "source_license_manifest.csv", dtype=str)
    ffpp_df = src_df[src_df["source_type"] == "ffpp_c23_unseen"].copy()

    panels: List[Dict] = []
    for _, row in ffpp_df.iterrows():
        vpath = Path(row["local_path"])
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if n_frames <= 0 or vw <= 0 or vh <= 0:
            cap.release()
            continue

        detector.setInputSize((vw, vh))
        chosen = None
        for frac in (0.25, 0.50, 0.70, 0.35, 0.60):
            f_idx = int(n_frames * frac)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            _, faces = detector.detect(frame)
            if faces is None or len(faces) == 0:
                continue
            valid = [f for f in faces if float(f[-1]) >= 0.75]
            if not valid:
                continue
            best = max(valid, key=lambda f: float(f[-1]))
            fx, fy, fw, fh = [int(round(v)) for v in best[:4]]
            if fw < 40 or fh < 40:
                continue
            # Crop generous upper-body/portrait panel around face (65% margin)
            mx, my = int(fw * 0.65), int(fh * 0.65)
            x1 = max(0, fx - mx)
            y1 = max(0, fy - my)
            x2 = min(vw, fx + fw + mx)
            y2 = min(vh, fy + fh + my)
            panel = frame[y1:y2, x1:x2]
            if panel.size == 0:
                continue
            scale = PANEL_H / panel.shape[0]
            new_w = max(40, int(round(panel.shape[1] * scale)))
            panel_rs = cv2.resize(panel, (new_w, PANEL_H), interpolation=cv2.INTER_LANCZOS4)
            # Transformed GT bbox inside panel_rs
            bx = int(round((fx - x1) * scale))
            by = int(round((fy - y1) * scale))
            bw = int(round(fw * scale))
            bh = int(round(fh * scale))
            bx = max(0, min(bx, new_w - 2))
            by = max(0, min(by, PANEL_H - 2))
            bw = max(2, min(bw, new_w - bx))
            bh = max(2, min(bh, PANEL_H - by))

            pair_id = str(row["pair_id"])
            a, b = pair_id.split("_")
            chosen = {
                "panel": panel_rs,
                "bbox_in_panel": [bx, by, bw, bh],
                "label": "REAL" if row["method"] == "original" else "DEEPFAKE",
                "identity_group": f"grp_{min(a, b)}",
                "pair_id": pair_id,
                "source_video_id": str(row["video_id"]),
                "manipulation_type": str(row["method"]),
                "compression": "c23",
                "frame_index": f_idx,
            }
            break
        cap.release()
        if chosen is not None:
            panels.append(chosen)

    return panels


def compose_grid_scene(selected_panels: List[Dict], cols: int) -> Tuple[np.ndarray, List[Dict]]:
    """Arrange panels into a clean multi-row grid with exact GT bounding boxes."""
    n = len(selected_panels)
    rows = math.ceil(n / cols)
    max_w = max(p["panel"].shape[1] for p in selected_panels)
    pad = 12
    canvas_w = cols * max_w + (cols + 1) * pad
    canvas_h = rows * PANEL_H + (rows + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), 36, dtype=np.uint8)

    faces_meta: List[Dict] = []
    for idx, p in enumerate(selected_panels):
        r = idx // cols
        c = idx % cols
        pw = p["panel"].shape[1]
        x_off = pad + c * (max_w + pad) + (max_w - pw) // 2
        y_off = pad + r * (PANEL_H + pad)
        canvas[y_off:y_off + PANEL_H, x_off:x_off + pw] = p["panel"]

        bx, by, bw, bh = p["bbox_in_panel"]
        faces_meta.append({
            "face_id": idx + 1,
            "bbox_xywh": [int(x_off + bx), int(y_off + by), int(bw), int(bh)],
            "label": p["label"],
            "identity_group": p["identity_group"],
            "source_video_id": p["source_video_id"],
            "manipulation_type": p["manipulation_type"],
            "compression": p["compression"],
        })
    return canvas, faces_meta


def pick_disjoint_panels(
    pool: List[Dict],
    n_faces: int,
    rng: np.random.Generator,
) -> List[Dict]:
    """Sample n_faces panels with strictly distinct identity_group per scene."""
    by_group: Dict[str, List[Dict]] = {}
    for p in pool:
        by_group.setdefault(p["identity_group"], []).append(p)
    groups = list(by_group.keys())
    chosen_groups = rng.choice(groups, size=n_faces, replace=False)
    return [by_group[g][int(rng.integers(0, len(by_group[g])))] for g in chosen_groups]


def build_synthetic_scenes(panels: List[Dict]) -> List[Dict]:
    SYN_BASE_DIR.mkdir(parents=True, exist_ok=True)
    SYN_DEG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    real_pool = [p for p in panels if p["label"] == "REAL"]
    fake_pool = [p for p in panels if p["label"] == "DEEPFAKE"]

    # 50 base synthetic scenes: (density_tier, n_real_target, n_fake_target, count, cols)
    specs = [
        # 2-5 faces (20 scenes: 6 all-real, 7 all-fake, 7 mixed)
        ("2-5", "all_real", (2, 5), 6, 3),
        ("2-5", "all_fake", (2, 5), 7, 3),
        ("2-5", "mixed", (2, 5), 7, 3),
        # 6-10 faces (18 scenes: 6 all-real, 6 all-fake, 6 mixed)
        ("6-10", "all_real", (6, 10), 6, 4),
        ("6-10", "all_fake", (6, 10), 6, 4),
        ("6-10", "mixed", (6, 10), 6, 4),
        # 10+ faces (12 scenes: 4 all-real, 4 all-fake, 4 mixed)
        ("10+", "all_real", (10, 12), 4, 4),
        ("10+", "all_fake", (10, 12), 4, 4),
        ("10+", "mixed", (10, 12), 4, 4),
    ]

    entries: List[Dict] = []
    base_entries_for_deg: List[Tuple[np.ndarray, Dict]] = []
    scene_idx = 0

    for tier, mode, (lo, hi), count, cols in specs:
        for _ in range(count):
            scene_idx += 1
            n_faces = int(rng.integers(lo, hi + 1))
            if mode == "all_real":
                chosen = pick_disjoint_panels(real_pool, n_faces, rng)
            elif mode == "all_fake":
                chosen = pick_disjoint_panels(fake_pool, n_faces, rng)
            else:
                # Mixed: disjoint identity groups across real + fake
                all_groups = sorted({p["identity_group"] for p in panels})
                sel_groups = rng.choice(all_groups, size=n_faces, replace=False)
                n_f = max(1, min(n_faces - 1, int(rng.integers(1, n_faces))))
                chosen = []
                for gi, g in enumerate(sel_groups):
                    sub_pool = fake_pool if gi < n_f else real_pool
                    g_cands = [p for p in sub_pool if p["identity_group"] == g]
                    chosen.append(g_cands[int(rng.integers(0, len(g_cands)))])
                rng.shuffle(chosen)

            img_bgr, faces_meta = compose_grid_scene(chosen, cols=cols)
            img_id = f"syn_base_{scene_idx:03d}_{tier.replace('+','plus')}_{mode}"
            out_path = SYN_BASE_DIR / f"{img_id}.png"
            cv2.imwrite(str(out_path), img_bgr)

            entry = {
                "image_id": img_id,
                "image_path": str(out_path),
                "category": "synthetic_base",
                "scene_type": f"synthetic_{mode}",
                "density_tier": tier,
                "degradation": "clean",
                "annotation_method": "exact_synthetic_compositing",
                "width": int(img_bgr.shape[1]),
                "height": int(img_bgr.shape[0]),
                "n_faces_gt": len(faces_meta),
                "faces": faces_meta,
            }
            entries.append(entry)
            base_entries_for_deg.append((img_bgr, entry))

    # Select 10 representative base scenes (mixed/real/fake across 2-5, 6-10, 10+) x 6 degradations = 60 variants
    deg_bases = [base_entries_for_deg[i] for i in [0, 6, 13, 19, 20, 26, 32, 38, 42, 46]]
    deg_types = ["small_face", "blur", "occlusion", "jpeg_q75", "jpeg_q50", "jpeg_q30"]

    for base_img, base_entry in deg_bases:
        bh, bw = base_img.shape[:2]
        for deg in deg_types:
            deg_id = f"{base_entry['image_id']}__{deg}"
            faces_deg = [dict(f, bbox_xywh=list(f["bbox_xywh"])) for f in base_entry["faces"]]

            if deg == "small_face":
                scale = 0.28
                nw, nh = max(64, int(round(bw * scale))), max(64, int(round(bh * scale)))
                deg_img = cv2.resize(base_img, (nw, nh), interpolation=cv2.INTER_AREA)
                for f in faces_deg:
                    x, y, w, h = f["bbox_xywh"]
                    f["bbox_xywh"] = [
                        int(round(x * scale)),
                        int(round(y * scale)),
                        max(2, int(round(w * scale))),
                        max(2, int(round(h * scale))),
                    ]
                out_path = SYN_DEG_DIR / f"{deg_id}.png"
                cv2.imwrite(str(out_path), deg_img)
            elif deg == "blur":
                deg_img = cv2.GaussianBlur(base_img, (9, 9), 2.5)
                out_path = SYN_DEG_DIR / f"{deg_id}.png"
                cv2.imwrite(str(out_path), deg_img)
            elif deg == "occlusion":
                deg_img = base_img.copy()
                for f in faces_deg:
                    x, y, w, h = f["bbox_xywh"]
                    ox1 = x + int(0.15 * w)
                    ox2 = x + int(0.85 * w)
                    oy1 = y + int(0.55 * h)
                    oy2 = y + int(0.85 * h)
                    cv2.rectangle(deg_img, (ox1, oy1), (ox2, oy2), (40, 40, 40), -1)
                out_path = SYN_DEG_DIR / f"{deg_id}.png"
                cv2.imwrite(str(out_path), deg_img)
            else:
                q_val = int(deg.split("q")[1])
                out_path = SYN_DEG_DIR / f"{deg_id}.jpg"
                cv2.imwrite(str(out_path), base_img, [cv2.IMWRITE_JPEG_QUALITY, q_val])
                deg_img = cv2.imread(str(out_path))

            entries.append({
                "image_id": deg_id,
                "image_path": str(out_path),
                "category": "synthetic_degraded",
                "scene_type": base_entry["scene_type"],
                "density_tier": base_entry["density_tier"],
                "degradation": deg,
                "annotation_method": "exact_synthetic_compositing",
                "width": int(deg_img.shape[1]),
                "height": int(deg_img.shape[0]),
                "n_faces_gt": len(faces_deg),
                "faces": faces_deg,
            })

    return entries


def add_natural_and_zero_entries(detector: cv2.FaceDetectorYN) -> List[Dict]:
    entries: List[Dict] = []
    for p in sorted(NATURAL_DIR.glob("nat_group_*")):
        img = cv2.imread(str(p))
        ih, iw = img.shape[:2]
        detector.setInputSize((iw, ih))
        _, faces = detector.detect(img)
        faces_meta = []
        if faces is not None:
            for idx, f in enumerate(faces, start=1):
                x, y, w, h = [int(round(v)) for v in f[:4]]
                x = max(0, x)
                y = max(0, y)
                w = max(1, min(w, iw - x))
                h = max(1, min(h, ih - y))
                faces_meta.append({
                    "face_id": idx,
                    "bbox_xywh": [x, y, w, h],
                    "label": "REAL",
                    "identity_group": f"natural_{p.stem}",
                    "source_video_id": p.stem,
                    "manipulation_type": "natural_real",
                    "compression": "natural",
                })
        n_f = len(faces_meta)
        tier = "2-5" if n_f <= 5 else ("6-10" if n_f <= 10 else "10+")
        entries.append({
            "image_id": p.stem,
            "image_path": str(p),
            "category": "natural_real_control",
            "scene_type": "natural_all_real",
            "density_tier": tier,
            "degradation": "clean",
            "annotation_method": "yunet_assisted_pending_manual_review",
            "width": iw,
            "height": ih,
            "n_faces_gt": n_f,
            "faces": faces_meta,
        })

    for p in sorted(ZERO_DIR.glob("zero_face_*")):
        img = cv2.imread(str(p))
        ih, iw = img.shape[:2]
        entries.append({
            "image_id": p.stem,
            "image_path": str(p),
            "category": "zero_face_control",
            "scene_type": "zero_face",
            "density_tier": "0",
            "degradation": "clean",
            "annotation_method": "zero_face_verified",
            "width": iw,
            "height": ih,
            "n_faces_gt": 0,
            "faces": [],
        })
    return entries


def run_leakage_and_integrity_audits(manifest: List[Dict]) -> Tuple[Dict, Dict]:
    # 1. Leakage audit against 5-pair training/val + 2-pair pilot
    fm5 = pd.read_csv(PROJECT_ROOT / "independent_pair_evaluation" / "frame_manifest.csv", dtype=str)
    train_vids = set(fm5["source_video_id"].astype(str).unique())
    train_actors = {tok for p in fm5["pair_id"].astype(str).unique() for tok in p.split("_")}

    pilot_csv = PROJECT_ROOT / "pilot_2pair_evaluation" / "features" / "ffpp_frames.csv"
    pilot_df = pd.read_csv(pilot_csv, dtype=str)
    pilot_actors = set(pilot_df["source_id"].dropna().astype(str)) | set(pilot_df["target_id"].dropna().astype(str))

    syn_vids = set()
    syn_actors = set()
    for e in manifest:
        if e["category"].startswith("synthetic"):
            for f in e["faces"]:
                vid = str(f["source_video_id"])
                syn_vids.add(vid)
                for tok in vid.split("_"):
                    syn_actors.add(tok)

    leakage_audit = {
        "n_synthetic_source_videos": len(syn_vids),
        "n_synthetic_unique_actors": len(syn_actors),
        "overlap_with_5pair_videos": sorted(syn_vids & train_vids),
        "overlap_with_5pair_actors": sorted(syn_actors & train_actors),
        "overlap_with_2pair_pilot_actors": sorted(syn_actors & pilot_actors),
        "zero_leakage_verified": (len(syn_vids & train_vids) == 0 and len(syn_actors & train_actors) == 0),
    }

    # 2. Image readability & bounding-box integrity
    unreadable = []
    bbox_errors = []
    total_faces = 0
    for e in manifest:
        img = cv2.imread(e["image_path"])
        if img is None:
            unreadable.append(e["image_id"])
            continue
        ih, iw = img.shape[:2]
        if iw != e["width"] or ih != e["height"]:
            bbox_errors.append(f"{e['image_id']}: dim mismatch")
        for f in e["faces"]:
            total_faces += 1
            x, y, w, h = f["bbox_xywh"]
            if w <= 0 or h <= 0 or x < 0 or y < 0 or (x + w) > iw or (y + h) > ih:
                bbox_errors.append(f"{e['image_id']} face {f['face_id']}: out of bounds {f['bbox_xywh']} vs ({iw},{ih})")
            if f["label"] not in {"REAL", "DEEPFAKE"}:
                bbox_errors.append(f"{e['image_id']} face {f['face_id']}: invalid label {f['label']}")

    integrity = {
        "total_images": len(manifest),
        "total_faces": total_faces,
        "unreadable_images": unreadable,
        "bbox_or_label_errors": bbox_errors,
        "all_checks_passed": (len(unreadable) == 0 and len(bbox_errors) == 0),
    }
    return leakage_audit, integrity


def main() -> None:
    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), score_threshold=0.50, nms_threshold=0.3, top_k=5000)

    panels = extract_unseen_face_panels(detector)
    syn_entries = build_synthetic_scenes(panels)
    nat_entries = add_natural_and_zero_entries(detector)
    manifest = syn_entries + nat_entries

    with open(EVAL_DIR / "group_gt_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    leakage_audit, integrity = run_leakage_and_integrity_audits(manifest)
    with open(EVAL_DIR / "leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)
    with open(EVAL_DIR / "annotation_integrity_report.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("Extracted panels:", len(panels))
    print("Manifest images:", len(manifest))
    print("Leakage audit:", json.dumps(leakage_audit, indent=2))
    print("Integrity:", json.dumps(integrity, indent=2))


if __name__ == "__main__":
    main()
