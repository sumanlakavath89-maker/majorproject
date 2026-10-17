"""
=============================================================================
Phase 2: High-Level FFT Pipeline Runner
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module ties the three sub-modules together into a single callable:
    run_fft_pipeline(processed_dir, output_dir, max_per_class)

What it does
------------
1. Scans dataset/processed/{train,val,test}/{real,deepfake}/ for PNG images.
2. Runs the full FFT analysis (fft_analysis.process_single_image) on each.
3. Computes the radial power spectrum (radial_spectrum.compute_radial_power_spectrum).
4. Saves per-image 4-panel comparison figures.
5. Saves per-image radial spectrum plots.
6. Saves a class-comparison figure (real vs deepfake spectra side-by-side).
7. Saves numerical results (log-magnitude and RPS arrays) as .npy files for
   Phase 3 / Phase 4 consumption.
8. Returns a structured summary dict with counts, paths, and any errors.

Honesty note
------------
This pipeline reports FFT features for research exploration.  It does NOT
compute accuracy, precision, recall, or any classification metric.  The FFT
analysis of synthetic demo images will look different from real deepfakes —
that is expected and clearly flagged in the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from preprocessing.preprocess_images import scan_directory_for_images
from fourier.fft_analysis import FFTResult, process_single_image
from fourier.radial_spectrum import (
    RadialSpectrumResult,
    compute_radial_power_spectrum,
    compute_mean_radial_spectrum,
)
from fourier.fft_visualization import (
    save_comparison_figure,
    save_radial_spectrum_plot,
    save_class_comparison_figure,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _collect_images(
    processed_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> Dict[str, List[Path]]:
    """
    Walk processed_dir/{split}/{class}/ and return a dict
    {'real': [...], 'deepfake': [...]}.
    """
    collected: Dict[str, List[Path]] = {"real": [], "deepfake": []}
    for split in splits:
        for cls in ("real", "deepfake"):
            target_dir = processed_dir / split / cls
            paths = scan_directory_for_images(target_dir)
            collected[cls].extend(paths)
    return collected


def _save_npy_features(
    fft_result: FFTResult,
    rps_result: RadialSpectrumResult,
    features_dir: Path,
) -> None:
    """
    Persist log-magnitude and radial power as .npy files.
    Filename pattern: {stem}_logmag.npy  and  {stem}_rps.npy
    """
    features_dir.mkdir(parents=True, exist_ok=True)
    stem = fft_result.image_path.stem
    class_dir = features_dir / fft_result.class_label
    class_dir.mkdir(parents=True, exist_ok=True)

    np.save(class_dir / f"{stem}_logmag.npy", fft_result.log_magnitude)
    if rps_result.error is None:
        np.save(class_dir / f"{stem}_rps.npy", rps_result.log_power)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_fft_pipeline(
    processed_dir: Path,
    output_dir: Path,
    max_per_class: int = 10,
    save_npy: bool = True,
    splits: tuple[str, ...] = ("train", "val", "test"),
    verbose: bool = True,
) -> Dict:
    """
    Run the complete Phase 2 FFT analysis pipeline.

    Parameters
    ----------
    processed_dir : Path
        Root of preprocessed images (dataset/processed/).
    output_dir : Path
        Root for all Phase 2 outputs (outputs/fourier/).
    max_per_class : int
        Maximum images to process per class.  Use None to process all.
    save_npy : bool
        If True, save log-magnitude and RPS as .npy feature files.
    splits : tuple[str]
        Which splits to include ('train', 'val', 'test').
    verbose : bool
        Print progress information.

    Returns
    -------
    dict
        {
          'processed': {'real': int, 'deepfake': int},
          'errors':    {'real': int, 'deepfake': int},
          'output_dir': str,
          'is_demo_data': bool,
          'warning': str or None,
          'saved_files': list[str],
        }
    """
    # Create output sub-directories
    figures_dir = output_dir / "figures"
    spectra_dir = output_dir / "spectra"
    features_dir = output_dir / "features"

    for d in (figures_dir, spectra_dir, features_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- Collect image paths ---
    all_images = _collect_images(processed_dir, splits)

    summary = {
        "processed": {"real": 0, "deepfake": 0},
        "errors":    {"real": 0, "deepfake": 0},
        "output_dir": str(output_dir),
        "is_demo_data": False,
        "warning": None,
        "saved_files": [],
    }

    # Detect if we are running on synthetic demo images
    all_paths = all_images["real"] + all_images["deepfake"]
    if all_paths and all(
        "demo_" in p.stem for p in all_paths
    ):
        summary["is_demo_data"] = True
        summary["warning"] = (
            "[!] All processed images are SYNTHETIC DEMO images generated by "
            "main.py --generate-demo.  The FFT spectra shown reflect simple "
            "geometric PIL drawings, NOT real deepfake artifacts.  Replace the "
            "contents of dataset/raw/real/ and dataset/raw/deepfake/ with "
            "actual face images before drawing research conclusions."
        )
        if verbose:
            print("\n" + "!" * 72)
            print(summary["warning"])
            print("!" * 72)

    # --- Per-class processing ---
    all_fft_results: Dict[str, List[FFTResult]] = {"real": [], "deepfake": []}
    all_rps_results: Dict[str, List[RadialSpectrumResult]] = {"real": [], "deepfake": []}

    for cls_label in ("real", "deepfake"):
        paths = all_images[cls_label]
        if max_per_class is not None:
            paths = paths[:max_per_class]

        if not paths:
            if verbose:
                print(f"  [!] No processed images found for class '{cls_label}'. Skipping.")
            continue

        colour = "#60A5FA" if cls_label == "real" else "#F87171"
        bar_label = f"FFT [{cls_label}]"

        for img_path in tqdm(paths, desc=bar_label, unit="img", disable=not verbose):
            # 1. FFT analysis
            fft_result = process_single_image(img_path, class_label=cls_label)

            if fft_result.error:
                summary["errors"][cls_label] += 1
                if verbose:
                    print(f"  [!] Error processing {img_path.name}: {fft_result.error}")
                continue

            all_fft_results[cls_label].append(fft_result)
            summary["processed"][cls_label] += 1

            # 2. Radial power spectrum
            rps_result = compute_radial_power_spectrum(fft_result.fft_shifted)
            all_rps_results[cls_label].append(rps_result)

            # 3. Per-image comparison figure
            fig_path = figures_dir / cls_label / f"{img_path.stem}_comparison.png"
            ok = save_comparison_figure(fft_result, fig_path)
            if ok:
                summary["saved_files"].append(str(fig_path))

            # 4. Per-image radial spectrum plot
            rps_plot_path = spectra_dir / cls_label / f"{img_path.stem}_rps.png"
            ok2 = save_radial_spectrum_plot(
                rps_result, rps_plot_path,
                label=f"{cls_label}: {img_path.stem}",
                color=colour,
            )
            if ok2:
                summary["saved_files"].append(str(rps_plot_path))

            # 5. Save .npy feature files
            if save_npy:
                _save_npy_features(fft_result, rps_result, features_dir)

    # --- Class-comparison figure ---
    real_mean_rps = compute_mean_radial_spectrum(all_rps_results["real"])
    fake_mean_rps = compute_mean_radial_spectrum(all_rps_results["deepfake"])

    # Use the radii from the first valid RPS result
    rps_radii = None
    for cls in ("real", "deepfake"):
        for rps in all_rps_results[cls]:
            if rps.error is None:
                rps_radii = rps.radii
                break
        if rps_radii is not None:
            break

    comparison_path = output_dir / "class_comparison.png"
    ok3 = save_class_comparison_figure(
        real_results=all_fft_results["real"],
        fake_results=all_fft_results["deepfake"],
        real_mean_rps=real_mean_rps,
        fake_mean_rps=fake_mean_rps,
        rps_radii=rps_radii,
        output_path=comparison_path,
    )
    if ok3:
        summary["saved_files"].append(str(comparison_path))

    # --- Save JSON summary ---
    json_summary = {k: v for k, v in summary.items() if k != "saved_files"}
    json_summary["num_saved_files"] = len(summary["saved_files"])
    summary_path = output_dir / "fft_pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=4)
    summary["saved_files"].append(str(summary_path))

    return summary
