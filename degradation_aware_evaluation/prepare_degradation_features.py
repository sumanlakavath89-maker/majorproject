"""
Deterministic 12-Condition Evaluation Feature Extraction & Training Augmentation Pool
for the Degradation-Aware 5-Fold LOPO Experiment.

Safeguards:
- Reads clean 224x224 PNGs from independent_pair_evaluation/frame_manifest.csv (read-only).
- Copies clean_224 features directly from independent_pair_evaluation/features/feature_matrix.npz.
- Generates deterministic degraded feature matrices under degradation_aware_evaluation/features/.
- Training-pool augmentations are indexed strictly by fold train_pairs during training.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BASELINE_DIR = PROJECT_ROOT / "independent_pair_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fourier.fft_analysis import compute_2d_fft
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS, VIT_EMBEDDING_DIM
from robustness_experiment.augmentations import (
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_low_resolution,
)
from vit.vit_extractor import ViTFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("DegFeaturePrep")


def apply_combined(
    img: Image.Image,
    scale_factor: int,
    blur_radius: float,
    noise_sigma: float,
    jpeg_quality: int,
    seed: int,
) -> Image.Image:
    out = apply_low_resolution(img, scale_factor=scale_factor) if scale_factor > 1 else img.convert("RGB")
    if blur_radius > 0:
        out = apply_gaussian_blur(out, radius=blur_radius)
    if noise_sigma > 0:
        out = apply_gaussian_noise(out, sigma=noise_sigma, seed=seed)
    out = apply_jpeg_compression(out, quality=jpeg_quality)
    return out


def extract_features_for_view(
    manifest_df: pd.DataFrame,
    vit: ViTFeatureExtractor,
    transform_fn: Callable[[Image.Image, int], Image.Image],
    out_npz: Path,
) -> None:
    """Apply deterministic `transform_fn(pil_img, row_idx)` and save (640, 926) features."""
    if out_npz.exists():
        logger.info("Skipping existing %s", out_npz.name)
        return

    fft_feats: List[np.ndarray] = []
    vit_tensors: List[torch.Tensor] = []

    for idx, row in manifest_df.iterrows():
        img_path = PROJECT_ROOT / row["image_path"]
        with Image.open(img_path) as im:
            deg_img = transform_fn(im.convert("RGB"), int(idx))

        gray_arr = np.asarray(deg_img.convert("L"), dtype=np.float64) / 255.0
        fft_shifted = compute_2d_fft(gray_arr)
        rps = compute_radial_power_spectrum(fft_shifted, num_bins=FFT_BINS)
        if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
            raise RuntimeError(f"RPS failed on idx={idx}: {rps.error}")
        fft_feats.append(rps.log_power.astype(np.float32))
        vit_tensors.append(vit.preprocess_image(deg_img))

    fft_arr = np.stack(fft_feats, axis=0).astype(np.float32)

    vit_chunks: List[np.ndarray] = []
    batch_size = 16
    for start in range(0, len(vit_tensors), batch_size):
        batch = torch.stack(vit_tensors[start:start + batch_size], dim=0)
        cls_tokens, _ = vit.extract_from_tensor(batch)
        vit_chunks.append(cls_tokens.cpu().numpy().astype(np.float32))
    vit_arr = np.concatenate(vit_chunks, axis=0).astype(np.float32)

    if fft_arr.shape[1] != FFT_BINS or vit_arr.shape[1] != VIT_EMBEDDING_DIM:
        raise RuntimeError(f"Dimension mismatch: fft={fft_arr.shape}, vit={vit_arr.shape}")

    X = np.concatenate([fft_arr, vit_arr], axis=1).astype(np.float32)
    np.savez_compressed(out_npz, X=X)
    logger.info("Saved %s (%s)", out_npz.name, X.shape)


def run_feature_prep() -> None:
    features_dir = EVAL_DIR / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(BASELINE_DIR / "frame_manifest.csv")
    logger.info("Loaded manifest (%d rows). Initializing ViT-B/16 extractor...", len(manifest_df))
    vit = ViTFeatureExtractor(model_name="vit_b_16", pretrained=True, device="cpu")

    # 1. Copy clean_224 directly from baseline feature_matrix.npz
    clean_out = features_dir / "eval_clean_224.npz"
    if not clean_out.exists():
        with np.load(BASELINE_DIR / "features" / "feature_matrix.npz", allow_pickle=False) as d:
            np.savez_compressed(clean_out, X=d["X"].astype(np.float32))
        logger.info("Saved eval_clean_224.npz")

    # 2. 8 Deterministic Degraded Evaluation Conditions (plus clean_224 = 9 total)
    eval_specs: Dict[str, Callable[[Image.Image, int], Image.Image]] = {
        "jpeg_q75": lambda im, i: apply_jpeg_compression(im, quality=75),
        "jpeg_q50": lambda im, i: apply_jpeg_compression(im, quality=50),
        "jpeg_q30": lambda im, i: apply_jpeg_compression(im, quality=30),
        "lowres_112": lambda im, i: apply_low_resolution(im, scale_factor=2),
        "lowres_56": lambda im, i: apply_low_resolution(im, scale_factor=4),
        "blur_r2_0": lambda im, i: apply_gaussian_blur(im, radius=2.0),
        "noise_s20": lambda im, i: apply_gaussian_noise(im, sigma=20.0, seed=20000 + i),
        "combined_severe": lambda im, i: apply_combined(im, scale_factor=4, blur_radius=2.0, noise_sigma=20.0, jpeg_quality=35, seed=40000 + i),
    }

    for cname, fn in eval_specs.items():
        extract_features_for_view(manifest_df, vit, fn, features_dir / f"eval_{cname}.npz")

    # 3. 2 Diverse Randomized Training-Pool Augmentation Views (indexed strictly by fold train_pairs)
    def make_train_aug(view_idx: int) -> Callable[[Image.Image, int], Image.Image]:
        def _fn(im: Image.Image, row_idx: int) -> Image.Image:
            rng = np.random.default_rng(42000 + view_idx * 1000 + row_idx)
            if view_idx == 0:
                # Compression + optional sensor noise
                sig = float(rng.uniform(0.0, 25.0))
                q = int(rng.integers(30, 91))
                out = apply_gaussian_noise(im, sigma=sig, seed=int(rng.integers(1, 1_000_000))) if sig > 2.0 else im
                return apply_jpeg_compression(out, quality=q)
            else:
                # Resolution downscale + blur + JPEG combined chain
                sf = int(rng.choice([1, 2, 4]))
                rad = float(rng.uniform(0.5, 2.8))
                sig = float(rng.uniform(0.0, 18.0))
                q = int(rng.integers(30, 86))
                return apply_combined(im, sf, rad, sig, q, seed=int(rng.integers(1, 1_000_000)))
        return _fn

    for v_idx in range(2):
        extract_features_for_view(manifest_df, vit, make_train_aug(v_idx), features_dir / f"train_aug_{v_idx}.npz")

    meta = {
        "eval_conditions": ["clean_224"] + list(eval_specs.keys()),
        "train_aug_views": ["train_aug_0", "train_aug_1"],
        "num_frames": len(manifest_df),
    }
    with open(features_dir / "feature_prep_metadata.json", "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    logger.info("All degradation features prepared successfully.")


if __name__ == "__main__":
    run_feature_prep()
