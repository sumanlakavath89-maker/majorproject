"""
Stage 34C — Robustness V2 Dataset Expansion & Feature Preparation.

1. Downloads 20 verified Stage 34B.1 FF++ pairs (80 c23 videos) into
   DeepfakeDetection/robustness_v2_experiment/staging_ffpp_c23/ (resumable).
2. Extracts 32 frames/video, clean 224x224 crops, and 926D FFT+ViT features.
3. Combines with existing 5-pair + 2-pair pilot (27 identity groups, 3,456 frames).
4. Generates deterministic E1 (blur), E2 (small-scale), and E3 (combined)
   augmented 926D features with explicit fold-level train-only provenance.
5. Verifies zero overlap with Stage 33C and Celeb-DF v2, and saves all audits.

Does NOT train models, evaluate locked test sets, or modify existing artifacts.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

V2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = V2_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS
from independent_pair_evaluation.extract_frames_and_features import (
    FRAMES_PER_VIDEO,
    extract_strict_frames_from_video,
)
from preprocessing.ffpp_manifest import build_identity_disjoint_folds, verify_identity_disjoint_folds
from preprocessing.video_dataset import ensure_yunet_model
from vit.vit_extractor import ViTFeatureExtractor

SEED = 42
BASE_URL = "http://kaldir.vc.in.tum.de/faceforensics/v3"
CANDIDATE_PAIRS = [
    ("945", "044"), ("942", "943"), ("917", "924"), ("986", "994"), ("980", "992"),
    ("904", "046"), ("953", "974"), ("896", "128"), ("565", "589"), ("897", "969"),
    ("168", "222"), ("882", "952"), ("947", "951"), ("771", "849"), ("189", "200"),
    ("468", "470"), ("376", "381"), ("876", "891"), ("990", "008"), ("479", "706"),
]

STAGING_DIR = V2_DIR / "staging_ffpp_c23"
CROPS_NEW20_DIR = V2_DIR / "crops" / "new20"
CROPS_PILOT2_DIR = V2_DIR / "crops" / "pilot2"
FEAT_DIR = V2_DIR / "features"
PILOT2_RAW_DIR = Path(r"C:\Users\suman\Downloads\FFPP_pilot_2pair")

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage34C")


def download_20_pairs() -> pd.DataFrame:
    rows: List[Dict] = []
    for a, b in CANDIDATE_PAIRS:
        pid = f"{a}_{b}"
        grp = f"grp_{min(a, b)}"
        specs = [
            ("original", a, f"original_sequences/youtube/c23/videos/{a}.mp4", 0),
            ("original", b, f"original_sequences/youtube/c23/videos/{b}.mp4", 0),
            ("Deepfakes", f"{a}_{b}", f"manipulated_sequences/Deepfakes/c23/videos/{a}_{b}.mp4", 1),
            ("Deepfakes", f"{b}_{a}", f"manipulated_sequences/Deepfakes/c23/videos/{b}_{a}.mp4", 1),
        ]
        for method, vid, rel, lbl in specs:
            url = f"{BASE_URL}/{rel}"
            dest = STAGING_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".mp4.tmp")
            status = "cached"
            err = ""

            # Always check Content-Length via HEAD or download if missing
            if not dest.exists() or dest.stat().st_size == 0:
                status = "downloaded"
                for attempt in range(3):
                    try:
                        if tmp.exists():
                            tmp.unlink()
                        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            exp_b = int(resp.headers.get("Content-Length") or 0)
                            data = resp.read()
                        if exp_b > 0 and len(data) != exp_b:
                            raise ValueError(f"Size mismatch {len(data)} != {exp_b}")
                        with open(tmp, "wb") as f:
                            f.write(data)
                        tmp.replace(dest)
                        break
                    except Exception as e:
                        err = str(e)
                        status = "failed"
                        if tmp.exists():
                            tmp.unlink()
                        time.sleep(0.5 * (attempt + 1))

            cap = cv2.VideoCapture(str(dest))
            opened = cap.isOpened()
            n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
            ret, fr = cap.read() if opened else (False, None)
            cap.release()
            readable = bool(opened and n_fr > 0 and ret and fr is not None)
            rows.append({
                "pair_id": pid,
                "identity_group": grp,
                "method": method,
                "video_id": vid,
                "label_int": lbl,
                "local_path": str(dest),
                "url": url,
                "bytes": int(dest.stat().st_size) if dest.exists() else 0,
                "n_frames": n_fr,
                "readable": readable,
                "status": status,
                "error": err,
            })
    df = pd.DataFrame(rows)
    df.to_csv(V2_DIR / "download_audit.csv", index=False)
    if (df["status"] == "failed").any() or (~df["readable"]).any():
        raise RuntimeError("Download or video readability failure detected!")
    logger.info("Download audit passed: %d/%d videos readable (%.2f MiB).", len(df), len(df), df["bytes"].sum() / (1024 * 1024))
    return df


def extract_features_from_pils(pil_list: List[Image.Image], vit: ViTFeatureExtractor) -> np.ndarray:
    fft_list = []
    vit_tens = []
    for pil_img in pil_list:
        gray = np.asarray(pil_img.convert("L"), dtype=np.float64) / 255.0
        rps = compute_radial_power_spectrum(compute_2d_fft(gray), num_bins=FFT_BINS)
        if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
            raise RuntimeError(f"FFT failed: {rps.error}")
        fft_list.append(rps.log_power.astype(np.float32))
        vit_tens.append(vit.preprocess_image(pil_img))

    fft_arr = np.stack(fft_list, axis=0).astype(np.float32)
    vit_chunks = []
    for s in range(0, len(vit_tens), 32):
        cls_tok, _ = vit.extract_from_tensor(torch.stack(vit_tens[s:s + 32], dim=0))
        vit_chunks.append(cls_tok.cpu().numpy().astype(np.float32))
    X = np.concatenate([fft_arr, np.concatenate(vit_chunks, axis=0)], axis=1).astype(np.float32)
    assert X.shape == (len(pil_list), 926) and np.isfinite(X).all()
    return X


def extract_new20_and_pilot2_crops(dl_df: pd.DataFrame, detector: cv2.FaceDetectorYN, vit: ViTFeatureExtractor) -> Tuple[pd.DataFrame, np.ndarray]:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = FEAT_DIR / "new20_features.npz"
    cache_csv = FEAT_DIR / "new20_frames.csv"
    ext_audit_csv = V2_DIR / "extraction_audit.csv"

    if cache_npz.exists() and cache_csv.exists() and ext_audit_csv.exists():
        with np.load(cache_npz, allow_pickle=False) as d:
            return pd.read_csv(cache_csv), d["X"].astype(np.float32)

    CROPS_NEW20_DIR.mkdir(parents=True, exist_ok=True)
    frame_rows = []
    audit_rows = []
    pils: List[Image.Image] = []

    for _, vr in dl_df.iterrows():
        succ, fails = extract_strict_frames_from_video(Path(vr["local_path"]), detector, num_frames=FRAMES_PER_VIDEO)
        audit_rows.append({
            "pair_id": vr["pair_id"],
            "video_id": vr["video_id"],
            "label_int": int(vr["label_int"]),
            "target_frames": FRAMES_PER_VIDEO,
            "detected_frames": len(succ),
            "failed_frames": len(fails),
        })
        vid = str(vr["video_id"])
        src, tgt = (vid.split("_") if "_" in vid else (vid, vid))
        for item in succ:
            f_idx = int(item["frame_index"])
            crop_path = CROPS_NEW20_DIR / f"{vid}_f{f_idx:04d}.png"
            if not crop_path.exists():
                item["pil_proc"].save(crop_path)
            pils.append(item["pil_proc"])
            frame_rows.append({
                "dataset_source": "ffpp_v2_new20",
                "identity_group": vr["identity_group"],
                "pair_id": vr["pair_id"],
                "video_id": vid,
                "source_id": src,
                "target_id": tgt,
                "label_int": int(vr["label_int"]),
                "frame_index": f_idx,
                "crop_path": str(crop_path),
            })

    X_new20 = extract_features_from_pils(pils, vit)
    fdf = pd.DataFrame(frame_rows)
    fdf.to_csv(cache_csv, index=False)
    np.savez_compressed(cache_npz, X=X_new20)
    pd.DataFrame(audit_rows).to_csv(ext_audit_csv, index=False)
    logger.info("Extracted new20: %d frames, X=%s", len(fdf), X_new20.shape)
    return fdf, X_new20


def ensure_pilot2_crops(detector: cv2.FaceDetectorYN) -> Dict[Tuple[str, int], Path]:
    """Ensure 224x224 crops exist for the 2-pair pilot (matching ffpp_frames.csv frame_index)."""
    CROPS_PILOT2_DIR.mkdir(parents=True, exist_ok=True)
    df2 = pd.read_csv(PROJECT_ROOT / "pilot_2pair_evaluation" / "features" / "ffpp_frames.csv")
    mapping: Dict[Tuple[str, int], Path] = {}
    missing_vids = set()
    for _, r in df2.iterrows():
        vid = str(r["video_id"])
        f_idx = int(r["frame_index"])
        cp = CROPS_PILOT2_DIR / f"{vid}_f{f_idx:04d}.png"
        mapping[(vid, f_idx)] = cp
        if not cp.exists():
            missing_vids.add(vid)

    if not missing_vids:
        return mapping

    for vid in sorted(missing_vids):
        if "_" in vid:
            vpath = PILOT2_RAW_DIR / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{vid}.mp4"
        else:
            vpath = PILOT2_RAW_DIR / "original_sequences" / "youtube" / "c23" / "videos" / f"{vid}.mp4"
        cap = cv2.VideoCapture(str(vpath))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        detector.setInputSize((vw, vh))
        f_indices = df2[df2["video_id"].astype(str) == vid]["frame_index"].astype(int).tolist()
        for f_idx in f_indices:
            cp = mapping[(vid, f_idx)]
            if cp.exists():
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(f"Failed reading pilot2 frame {vid} {f_idx}")
            _, faces = detector.detect(frame)
            best = max([f for f in faces], key=lambda f: float(f[-1]))
            x, y, w, h = [int(round(v)) for v in best[:4]]
            mx, my = int(w * 0.25), int(h * 0.25)
            x1, y1 = max(0, x - mx), max(0, y - my)
            x2, y2 = min(vw, x + w + mx), min(vh, y + h + my)
            crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            Image.fromarray(crop_rgb).resize((224, 224), Image.Resampling.LANCZOS).save(cp)
        cap.release()
    return mapping


def apply_single_aug(pil_img: Image.Image, aug_type: str, rng: np.random.Generator) -> Tuple[Image.Image, str]:
    arr = np.array(pil_img)
    if aug_type == "e1_blur":
        sigma = float(rng.choice([0.8, 1.5, 2.5]))
        k = int(2 * round(2.5 * sigma) + 1)
        out = cv2.GaussianBlur(arr, (k, k), sigma)
        return Image.fromarray(out), f"gaussian_sigma={sigma}"
    elif aug_type == "e2_small_scale":
        dim = int(rng.choice([24, 32, 48]))
        down = cv2.resize(arr, (dim, dim), interpolation=cv2.INTER_AREA)
        up = Image.fromarray(down).resize((224, 224), Image.Resampling.LANCZOS)
        return up, f"downscale_min_dim={dim}"
    elif aug_type == "e3_combined":
        kind = str(rng.choice(["blur", "small_scale", "jpeg"]))
        if kind == "blur":
            return apply_single_aug(pil_img, "e1_blur", rng)
        elif kind == "small_scale":
            return apply_single_aug(pil_img, "e2_small_scale", rng)
        else:
            q = int(rng.choice([30, 50, 75]))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB"), f"jpeg_q={q}"
    raise ValueError(aug_type)


def main() -> None:
    t_start = time.perf_counter()
    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), score_threshold=0.60, nms_threshold=0.3, top_k=5000)
    vit = ViTFeatureExtractor(device="cpu")

    # 1. Download & verify 20 pairs
    dl_df = download_20_pairs()

    # 2. Extract new20 features + crops
    df_new20, X_new20 = extract_new20_and_pilot2_crops(dl_df, detector, vit)

    # 3. Load 5-pair & 2-pair clean caches + crop paths
    with np.load(PROJECT_ROOT / "independent_pair_evaluation" / "features" / "feature_matrix.npz", allow_pickle=False) as d5:
        X5 = d5["X"].astype(np.float32)
    fm5 = pd.read_csv(PROJECT_ROOT / "independent_pair_evaluation" / "frame_manifest.csv")
    rows5 = []
    for i, r in fm5.iterrows():
        pid = str(r["pair_id"])
        a, b = pid.split("_")
        vid = str(r["source_video_id"])
        src, tgt = (vid.split("_") if "_" in vid else (vid, vid))
        rows5.append({
            "dataset_source": "ffpp_legacy_5pair",
            "identity_group": f"grp_{min(a, b)}",
            "pair_id": pid,
            "video_id": vid,
            "source_id": src,
            "target_id": tgt,
            "label_int": int(r["true_label"]),
            "frame_index": int(r["frame_index"]),
            "crop_path": str(r["image_path"]),
        })
    df5 = pd.DataFrame(rows5)

    with np.load(PROJECT_ROOT / "pilot_2pair_evaluation" / "features" / "ffpp_features.npz", allow_pickle=False) as d2:
        X2 = d2["X"].astype(np.float32)
    df2_raw = pd.read_csv(PROJECT_ROOT / "pilot_2pair_evaluation" / "features" / "ffpp_frames.csv")
    pilot2_crops = ensure_pilot2_crops(detector)
    rows2 = []
    for _, r in df2_raw.iterrows():
        vid = str(r["video_id"])
        f_idx = int(r["frame_index"])
        src = str(r["source_id"])
        tgt_raw = str(r["target_id"]) if pd.notna(r["target_id"]) else src
        rows2.append({
            "dataset_source": "ffpp_pilot_2pair",
            "identity_group": str(r["identity_group"]),
            "pair_id": str(r["pair_id"]),
            "video_id": vid,
            "source_id": src,
            "target_id": tgt_raw if tgt_raw not in {"", "nan"} else src,
            "label_int": int(r["label_int"]),
            "frame_index": f_idx,
            "crop_path": str(pilot2_crops[(vid, f_idx)]),
        })
    df2 = pd.DataFrame(rows2)

    # Combine 27 groups
    comb_df = pd.concat([df5, df2, df_new20], ignore_index=True)
    X_clean = np.vstack([X5, X2, X_new20]).astype(np.float32)
    assert len(comb_df) == len(X_clean) and X_clean.shape[1] == 926 and np.isfinite(X_clean).all()

    comb_df.to_csv(FEAT_DIR / "clean_27group_frames.csv", index=False)
    np.savez_compressed(FEAT_DIR / "clean_27group_features.npz", X=X_clean)

    # 4. Build & verify 5 identity-disjoint folds
    folds = build_identity_disjoint_folds(comb_df, n_folds=5, seed=SEED)
    fold_audit = verify_identity_disjoint_folds(folds, comb_df)

    # Save fold assignment per group & per sample
    grp_to_train_folds: Dict[str, List[int]] = {g: [] for g in comb_df["identity_group"].unique()}
    fold_rows = []
    for fnum, finfo in folds.items():
        for g in finfo["train_groups"]:
            grp_to_train_folds[g].append(fnum)
        for split_name, mask_key in [("train", "train_mask"), ("val", "val_mask"), ("test", "test_mask")]:
            sub = comb_df[finfo[mask_key]]
            fold_rows.append({
                "fold": fnum,
                "split": split_name,
                "n_groups": len(finfo[f"{split_name}_groups"]),
                "groups": ";".join(finfo[f"{split_name}_groups"]),
                "n_frames": int(len(sub)),
                "n_real": int((sub["label_int"] == 0).sum()),
                "n_fake": int((sub["label_int"] == 1).sum()),
            })
    pd.DataFrame(fold_rows).to_csv(V2_DIR / "five_fold_27group_manifest.csv", index=False)
    with open(V2_DIR / "folds_27group.json", "w", encoding="utf-8") as f:
        json.dump({
            str(k): {
                "train_groups": v["train_groups"],
                "val_groups": v["val_groups"],
                "test_groups": v["test_groups"],
            } for k, v in folds.items()
        }, f, indent=2)

    # 5. Generate E1, E2, E3 augmented features with strict train-fold provenance (streamed in 64-crop batches)
    prov_rows = []
    crop_paths = [
        Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
        for p in comb_df["crop_path"]
    ]
    for aug_name in ["e1_blur", "e2_small_scale", "e3_combined"]:
        aug_npz = FEAT_DIR / f"aug_{aug_name}.npz"
        if aug_npz.exists():
            continue
        rng = np.random.default_rng(SEED + sum(ord(c) for c in aug_name))
        chunks_X = []
        n_total = len(crop_paths)
        for start in range(0, n_total, 64):
            end = min(start + 64, n_total)
            batch_pils = []
            for idx in range(start, end):
                with Image.open(crop_paths[idx]) as raw_im:
                    pil_img = raw_im.convert("RGB")
                aug_im, param_str = apply_single_aug(pil_img, aug_name, rng)
                batch_pils.append(aug_im)
                grp = str(comb_df["identity_group"].iloc[idx])
                prov_rows.append({
                    "sample_idx": idx,
                    "aug_type": aug_name,
                    "aug_param": param_str,
                    "identity_group": grp,
                    "video_id": str(comb_df["video_id"].iloc[idx]),
                    "allowed_train_folds": ";".join(str(x) for x in sorted(grp_to_train_folds[grp])),
                    "excluded_from_val_test": True,
                })
            chunks_X.append(extract_features_from_pils(batch_pils, vit))
            if (start // 64) % 10 == 0:
                logger.info("%s: processed %d/%d", aug_name, end, n_total)
        X_aug = np.vstack(chunks_X).astype(np.float32)
        np.savez_compressed(aug_npz, X=X_aug)
        logger.info("Saved %s: %s", aug_npz.name, X_aug.shape)

    if prov_rows:
        pd.DataFrame(prov_rows).to_csv(V2_DIR / "augmentation_provenance_manifest.csv", index=False)

    # 6. Leakage audit against Stage 33C & Celeb-DF v2
    m33 = json.load(open(PROJECT_ROOT / "group_image_evaluation/group_gt_manifest.json", encoding="utf-8"))
    actors_33 = {t for e in m33 if e["category"].startswith("synthetic") for f in e["faces"] for t in str(f["source_video_id"]).split("_")}
    celeb_df = pd.read_csv(PROJECT_ROOT / "external_dataset_evaluation/results/celeb_df_manifest.csv", dtype=str)
    celeb_vids = set(celeb_df["video_id"].astype(str))
    v2_actors = set(comb_df["source_id"].astype(str)) | set(comb_df["target_id"].astype(str))

    elapsed = time.perf_counter() - t_start
    total_bytes = sum(p.stat().st_size for p in V2_DIR.rglob("*") if p.is_file())
    lk_report = {
        "n_groups": int(comb_df["identity_group"].nunique()),
        "n_videos": int(comb_df["video_id"].nunique()),
        "n_clean_frames": int(len(comb_df)),
        "clean_shape": list(X_clean.shape),
        "clean_finite": bool(np.isfinite(X_clean).all()),
        "fold_leakage_audit": fold_audit,
        "overlap_with_stage33c_actors": sorted(v2_actors & actors_33),
        "overlap_with_celebdf_videos": sorted(v2_actors & celeb_vids),
        "zero_external_leakage": (len(v2_actors & actors_33) == 0 and len(v2_actors & celeb_vids) == 0),
        "elapsed_sec": round(elapsed, 2),
        "total_storage_mib": round(total_bytes / (1024 * 1024), 2),
    }
    with open(V2_DIR / "leakage_and_integrity_report.json", "w", encoding="utf-8") as f:
        json.dump(lk_report, f, indent=2)
    logger.info("Stage 34C complete in %.2fs (%.2f MiB). Report: %s", elapsed, lk_report["total_storage_mib"], V2_DIR / "leakage_and_integrity_report.json")


if __name__ == "__main__":
    main()
