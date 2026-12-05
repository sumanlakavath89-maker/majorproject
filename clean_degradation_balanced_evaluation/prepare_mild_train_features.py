"""
Generate 2 deterministic mild-to-moderate training-only augmentation views
(train_mild_0.npz, train_mild_1.npz) under clean_degradation_balanced_evaluation/features/.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BASE_LOPO_DIR = PROJECT_ROOT / "independent_pair_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from degradation_aware_evaluation.prepare_degradation_features import (
    apply_combined,
    extract_features_for_view,
)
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
logger = logging.getLogger("MildFeaturePrep")


def run_mild_prep() -> None:
    features_dir = EVAL_DIR / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(BASE_LOPO_DIR / "frame_manifest.csv")
    vit = ViTFeatureExtractor(model_name="vit_b_16", pretrained=True, device="cpu")

    def make_mild_aug(view_idx: int) -> Callable[[Image.Image, int], Image.Image]:
        def _fn(im: Image.Image, row_idx: int) -> Image.Image:
            rng = np.random.default_rng(77000 + view_idx * 1000 + row_idx)
            if view_idx == 0:
                # Mild-to-moderate JPEG (Q50-Q90) + optional mild noise (sigma 5-15)
                q = int(rng.integers(50, 91))
                sig = float(rng.uniform(5.0, 15.0)) if rng.random() < 0.5 else 0.0
                out = apply_gaussian_noise(im, sigma=sig, seed=int(rng.integers(1, 1_000_000))) if sig > 0 else im
                return apply_jpeg_compression(out, quality=q)
            else:
                # Mild resolution (224 or 112) + mild blur (0.5-1.5) + mild JPEG (Q55-Q85)
                sf = int(rng.choice([1, 2]))
                rad = float(rng.uniform(0.5, 1.5))
                q = int(rng.integers(55, 86))
                return apply_combined(im, sf, rad, 0.0, q, seed=int(rng.integers(1, 1_000_000)))
        return _fn

    for v_idx in range(2):
        extract_features_for_view(manifest_df, vit, make_mild_aug(v_idx), features_dir / f"train_mild_{v_idx}.npz")
    logger.info("Mild training augmentation features prepared.")


if __name__ == "__main__":
    run_mild_prep()
