"""
Stage 33C — Resumable Source Acquisition for Leak-Free Group Image Dataset.

1. Downloads 32 mutually disjoint unseen Stage 26 FF++ pairs (original + Deepfakes, c23)
   into DeepfakeDetection/group_image_evaluation/staging_ffpp_c23/.
2. Fetches 12 genuine CC0/public-domain natural multi-face photographs and
   5 CC0/public-domain zero-face control images from Wikimedia Commons API,
   verifying license metadata and face counts with YuNet.
3. Writes source_license_manifest.csv and download_audit.json.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.video_dataset import ensure_yunet_model

STAGE26_CSV = PROJECT_ROOT / "pilot_2pair_evaluation" / "stage26_url_audit.csv"
STAGING_FFPP = EVAL_DIR / "staging_ffpp_c23"
NATURAL_DIR = EVAL_DIR / "natural_real_controls"
ZERO_DIR = EVAL_DIR / "zero_face_controls"

TARGET_NUM_PAIRS = 32
TARGET_NATURAL_MULTI = 12
TARGET_ZERO_FACE = 5
ALLOWED_LICENSES = {"cc0", "public domain", "pd", "pdm", "cc-zero"}


def download_file_resumable(url: str, dest: Path, expected_bytes: int | None = None, retries: int = 3) -> Dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_bytes is None or dest.stat().st_size == expected_bytes:
            return {"status": "cached", "bytes": dest.stat().st_size, "error": ""}

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_err = ""
    for attempt in range(retries):
        try:
            if tmp.exists():
                tmp.unlink()
            req = urllib.request.Request(url, headers={"User-Agent": "DeepfakeResearchAudit/1.0 (academic)"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            with open(tmp, "wb") as f:
                f.write(data)
            if expected_bytes is not None and len(data) != expected_bytes:
                raise ValueError(f"Size mismatch: expected {expected_bytes}, got {len(data)}")
            tmp.replace(dest)
            return {"status": "downloaded", "bytes": len(data), "error": ""}
        except Exception as e:
            last_err = str(e)
            if tmp.exists():
                tmp.unlink()
            time.sleep(0.5 * (attempt + 1))
    return {"status": "failed", "bytes": 0, "error": last_err}


def download_unseen_ffpp_pairs() -> List[Dict]:
    df = pd.read_csv(STAGE26_CSV, dtype=str)
    sub = df[(df["compression"] == "c23") & (df["method"].isin(["original", "Deepfakes"]))].copy()
    pairs = sorted(sub["pair_id"].unique().tolist())[:TARGET_NUM_PAIRS]
    sub = sub[sub["pair_id"].isin(pairs)].copy()

    records: List[Dict] = []
    for _, r in sub.iterrows():
        vid = str(r["video_id"])
        method = str(r["method"])
        exp_b = int(r["content_length_bytes"])
        if method == "original":
            rel = Path("original_sequences/youtube/c23/videos") / f"{vid}.mp4"
        else:
            rel = Path("manipulated_sequences/Deepfakes/c23/videos") / f"{vid}.mp4"
        dest = STAGING_FFPP / rel
        res = download_file_resumable(str(r["url"]), dest, expected_bytes=exp_b)
        records.append({
            "source_type": "ffpp_c23_unseen",
            "pair_id": str(r["pair_id"]),
            "method": method,
            "video_id": vid,
            "local_path": str(dest),
            "url": str(r["url"]),
            "license": "FaceForensics++ Academic Terms (Non-Commercial Research)",
            "expected_bytes": exp_b,
            **res,
        })
    return records


def query_openverse_cc0_images(query: str, limit: int = 25) -> List[Dict]:
    params = urllib.parse.urlencode({
        "license": "cc0,pdm",
        "page_size": str(limit),
        "q": query,
    })
    url = f"https://api.openverse.org/v1/images/?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepfakeResearch/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    out: List[Dict] = []
    for item in data.get("results", []):
        img_url = str(item.get("url", ""))
        lic = str(item.get("license", "")).upper()
        w = int(item.get("width") or 0)
        h = int(item.get("height") or 0)
        if not img_url or w < 500 or h < 350:
            continue
        out.append({
            "title": str(item.get("title", ""))[:120],
            "url": img_url,
            "mime": "image/png" if img_url.lower().endswith(".png") else "image/jpeg",
            "width": w,
            "height": h,
            "license": lic,
            "artist": str(item.get("creator", ""))[:120],
        })
    return out


def query_wikimedia_cc0_images(query: str, limit: int = 30) -> List[Dict]:
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1280",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepfakeResearchAudit/1.0 (academic)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    out: List[Dict] = []
    for _, page in pages.items():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", "")).lower()
        if mime not in {"image/jpeg", "image/png"}:
            continue
        w = int(info.get("width", 0))
        h = int(info.get("height", 0))
        if w < 600 or h < 400 or w > 4500 or h > 4500:
            continue
        meta = info.get("extmetadata", {})
        lic_short = str(meta.get("LicenseShortName", {}).get("value", "")).strip()
        lic_low = lic_short.lower()
        if not any(tok in lic_low for tok in ALLOWED_LICENSES):
            continue
        out.append({
            "title": page.get("title", ""),
            "url": info.get("thumburl") or info.get("url", ""),
            "mime": mime,
            "width": w,
            "height": h,
            "license": lic_short,
            "artist": str(meta.get("Artist", {}).get("value", ""))[:120],
        })
    return out


def fetch_natural_and_zero_controls(detector: cv2.FaceDetectorYN) -> List[Dict]:
    NATURAL_DIR.mkdir(parents=True, exist_ok=True)
    ZERO_DIR.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []

    # 1. Genuine CC0 / Public Domain natural multi-face group photos
    group_queries = [
        "group photo people",
        "team portrait",
        "class photo students",
        "family portrait",
        "orchestra musicians",
        "conference group",
    ]
    existing_nat = sorted(NATURAL_DIR.glob("nat_group_*"))
    nat_count = len(existing_nat)
    for ep in existing_nat:
        img = cv2.imread(str(ep))
        ih, iw = img.shape[:2]
        detector.setInputSize((iw, ih))
        _, faces = detector.detect(img)
        records.append({
            "source_type": "natural_multi_face",
            "pair_id": "natural_cc0",
            "method": "natural_real",
            "video_id": ep.stem,
            "local_path": str(ep),
            "url": "cached_from_previous_run",
            "license": "CC0 / Public domain (verified)",
            "expected_bytes": ep.stat().st_size,
            "n_yunet_faces": int(len(faces)) if faces is not None else 0,
            "status": "cached",
            "bytes": ep.stat().st_size,
            "error": "",
        })
    seen_urls = set()
    for q in group_queries:
        if nat_count >= TARGET_NATURAL_MULTI:
            break
        try:
            cands = query_wikimedia_cc0_images(q, limit=40)
            time.sleep(0.5)
        except Exception as e:
            records.append({"source_type": "natural_multi_face", "status": "query_failed", "url": q, "error": str(e)})
            continue
        for c in cands:
            if nat_count >= TARGET_NATURAL_MULTI:
                break
            if c["url"] in seen_urls:
                continue
            seen_urls.add(c["url"])
            time.sleep(0.5)
            ext = ".jpg" if "jpeg" in c["mime"] else ".png"
            dest = NATURAL_DIR / f"nat_group_{nat_count + 1:02d}{ext}"
            res = download_file_resumable(c["url"], dest)
            if res["status"] == "failed":
                continue
            img = cv2.imread(str(dest))
            if img is None:
                dest.unlink(missing_ok=True)
                continue
            ih, iw = img.shape[:2]
            detector.setInputSize((iw, ih))
            _, faces = detector.detect(img)
            n_faces = int(len(faces)) if faces is not None else 0
            if n_faces < 2:
                dest.unlink(missing_ok=True)
                continue
            nat_count += 1
            records.append({
                "source_type": "natural_multi_face",
                "pair_id": "natural_cc0",
                "method": "natural_real",
                "video_id": dest.stem,
                "local_path": str(dest),
                "url": c["url"],
                "license": c["license"],
                "expected_bytes": res["bytes"],
                "n_yunet_faces": n_faces,
                **res,
            })

    # 2. Zero-face CC0 / Public Domain architectural/landscape controls
    zero_queries = ["mountain", "architecture", "forest", "bridge", "ocean"]
    existing_zero = sorted(ZERO_DIR.glob("zero_face_*"))
    zero_count = len(existing_zero)
    for ep in existing_zero:
        records.append({
            "source_type": "zero_face_control",
            "pair_id": "zero_face_cc0",
            "method": "zero_face",
            "video_id": ep.stem,
            "local_path": str(ep),
            "url": "cached_from_previous_run",
            "license": "CC0 / Public domain (verified)",
            "expected_bytes": ep.stat().st_size,
            "n_yunet_faces": 0,
            "status": "cached",
            "bytes": ep.stat().st_size,
            "error": "",
        })
    for q in zero_queries:
        if zero_count >= TARGET_ZERO_FACE:
            break
        try:
            cands = query_wikimedia_cc0_images(q, limit=25)
            time.sleep(1.5)
        except Exception as e:
            records.append({"source_type": "zero_face_control", "status": "query_failed", "url": q, "error": str(e)})
            continue
        for c in cands:
            if zero_count >= TARGET_ZERO_FACE:
                break
            if c["url"] in seen_urls:
                continue
            seen_urls.add(c["url"])
            time.sleep(1.5)
            ext = ".jpg" if "jpeg" in c["mime"] else ".png"
            dest = ZERO_DIR / f"zero_face_{zero_count + 1:02d}{ext}"
            res = download_file_resumable(c["url"], dest)
            if res["status"] == "failed":
                continue
            img = cv2.imread(str(dest))
            if img is None:
                dest.unlink(missing_ok=True)
                continue
            ih, iw = img.shape[:2]
            detector.setInputSize((iw, ih))
            _, faces = detector.detect(img)
            n_faces = int(len(faces)) if faces is not None else 0
            if n_faces != 0:
                dest.unlink(missing_ok=True)
                continue
            zero_count += 1
            records.append({
                "source_type": "zero_face_control",
                "pair_id": "zero_face_cc0",
                "method": "zero_face",
                "video_id": dest.stem,
                "local_path": str(dest),
                "url": c["url"],
                "license": c["license"],
                "expected_bytes": res["bytes"],
                "n_yunet_faces": 0,
                **res,
            })

    return records


def main() -> None:
    yunet_path = ensure_yunet_model(PROJECT_ROOT / "models" / "face_detection_yunet.onnx")
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), score_threshold=0.50, nms_threshold=0.3, top_k=5000)

    ffpp_recs = download_unseen_ffpp_pairs()
    nat_recs = fetch_natural_and_zero_controls(detector)
    all_recs = ffpp_recs + nat_recs

    df = pd.DataFrame(all_recs)
    df.to_csv(EVAL_DIR / "source_license_manifest.csv", index=False)

    summary = {
        "ffpp_total": len(ffpp_recs),
        "ffpp_ok": sum(1 for r in ffpp_recs if r["status"] in {"cached", "downloaded"}),
        "ffpp_failed": sum(1 for r in ffpp_recs if r["status"] == "failed"),
        "natural_multi_face_ok": sum(1 for r in nat_recs if r.get("source_type") == "natural_multi_face" and r.get("status") in {"cached", "downloaded"}),
        "zero_face_control_ok": sum(1 for r in nat_recs if r.get("source_type") == "zero_face_control" and r.get("status") in {"cached", "downloaded"}),
    }
    with open(EVAL_DIR / "download_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Stage 33C source preparation summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
