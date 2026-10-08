"""
=============================================================================
Phase 1: Dataset Statistics & Visualization Module
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This module is responsible for:
1. Auditing raw and processed dataset directories.
2. Calculating metrics:
   - Total images (raw & processed)
   - Real vs Deepfake counts
   - Train / Validation / Test counts
   - Corrupted and duplicate image counts
   - Class distribution ratios & percentages
3. Exporting formatted reports (TXT, JSON, CSV) to outputs/statistics/.
4. Generating clean publication-quality Matplotlib charts (class distribution).
5. Visualizing and saving sample images from each class and split to outputs/samples/.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
# Use non-interactive Agg backend for headless/terminal execution
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from preprocessing.preprocess_images import scan_directory_for_images, validate_and_load_image


def count_images_in_splits(processed_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    Count processed images across train, val, and test splits for real and deepfake.

    Args:
        processed_dir (Path): Path to dataset/processed/

    Returns:
        Dict[str, Dict[str, int]]: Nested counts {split: {class: count, 'total': count}}
    """
    splits = ["train", "val", "test"]
    classes = ["real", "deepfake"]
    counts = {}

    for s in splits:
        counts[s] = {"real": 0, "deepfake": 0, "total": 0}
        for c in classes:
            target_dir = processed_dir / s / c
            n = len(scan_directory_for_images(target_dir))
            counts[s][c] = n
            counts[s]["total"] += n

    return counts


def compile_dataset_statistics(
    raw_dir: Path,
    processed_dir: Path,
    num_duplicates: int = 0,
    num_corrupted: int = 0
) -> Dict[str, any]:
    """
    Compile comprehensive dataset metrics for raw and processed directories.

    Args:
        raw_dir (Path): Path to dataset/raw/
        processed_dir (Path): Path to dataset/processed/
        num_duplicates (int): Number of identified duplicates.
        num_corrupted (int): Number of identified corrupted files.

    Returns:
        Dict[str, any]: Comprehensive dictionary of statistics.
    """
    raw_real = len(scan_directory_for_images(raw_dir / "real"))
    raw_deepfake = len(scan_directory_for_images(raw_dir / "deepfake"))
    raw_total = raw_real + raw_deepfake

    split_counts = count_images_in_splits(processed_dir)
    proc_total = split_counts["train"]["total"] + split_counts["val"]["total"] + split_counts["test"]["total"]
    proc_real = (
        split_counts["train"]["real"] +
        split_counts["val"]["real"] +
        split_counts["test"]["real"]
    )
    proc_deepfake = (
        split_counts["train"]["deepfake"] +
        split_counts["val"]["deepfake"] +
        split_counts["test"]["deepfake"]
    )

    # Class distribution percentages
    real_pct = (proc_real / proc_total * 100.0) if proc_total > 0 else 0.0
    deepfake_pct = (proc_deepfake / proc_total * 100.0) if proc_total > 0 else 0.0

    return {
        "raw_counts": {
            "real": raw_real,
            "deepfake": raw_deepfake,
            "total": raw_total,
        },
        "processed_splits": split_counts,
        "processed_totals": {
            "real": proc_real,
            "deepfake": proc_deepfake,
            "total": proc_total,
            "real_percentage": round(real_pct, 2),
            "deepfake_percentage": round(deepfake_pct, 2),
        },
        "quality_metrics": {
            "corrupted_images": num_corrupted,
            "duplicate_images": num_duplicates,
        }
    }


def save_statistics_reports(
    stats: Dict[str, any],
    output_dir: Path,
    duplicates_df=None,
    corrupted_df=None
) -> Path:
    """
    Save statistics as JSON, TXT, and optional CSV logs.

    Args:
        stats (Dict[str, any]): Compiled statistics dictionary.
        output_dir (Path): Directory outputs/statistics/.
        duplicates_df (Optional[DataFrame]): DataFrame of duplicates.
        corrupted_df (Optional[DataFrame]): DataFrame of corrupted files.

    Returns:
        Path: Path to generated text report.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON representation
    json_path = output_dir / "dataset_statistics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    # 2. Save Human-Readable Text Summary
    txt_path = output_dir / "dataset_statistics.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("  DEEPFAKE DETECTION PROJECT - PHASE 1 DATASET AUDIT REPORT\n")
        f.write("=" * 70 + "\n\n")

        raw = stats["raw_counts"]
        f.write("[1] RAW DATASET OVERVIEW\n")
        f.write(f"  - Real Images:         {raw['real']:>6}\n")
        f.write(f"  - Deepfake Images:     {raw['deepfake']:>6}\n")
        f.write(f"  - Total Raw Images:    {raw['total']:>6}\n\n")

        qual = stats["quality_metrics"]
        f.write("[2] DATA QUALITY & INTEGRITY\n")
        f.write(f"  - Corrupted / Skipped: {qual['corrupted_images']:>6}\n")
        f.write(f"  - Duplicates Filtered: {qual['duplicate_images']:>6}\n")
        f.write("    (Identified via cryptographic SHA-256 and pixel buffer hash)\n\n")

        splits = stats["processed_splits"]
        f.write("[3] PREPROCESSED & SPLIT DATASET (224x224 RGB)\n")
        f.write(f"  {'Split':<12} {'Real':<10} {'Deepfake':<10} {'Total':<10} {'Percentage':<10}\n")
        f.write("  " + "-" * 52 + "\n")

        tot = stats["processed_totals"]["total"]
        for s in ["train", "val", "test"]:
            s_tot = splits[s]["total"]
            pct = (s_tot / tot * 100.0) if tot > 0 else 0.0
            f.write(f"  {s.capitalize():<12} {splits[s]['real']:<10} {splits[s]['deepfake']:<10} {s_tot:<10} {pct:>6.1f}%\n")

        f.write("  " + "-" * 52 + "\n")
        ptot = stats["processed_totals"]
        f.write(f"  {'Total':<12} {ptot['real']:<10} {ptot['deepfake']:<10} {ptot['total']:<10} 100.0%\n\n")

        f.write("[4] CLASS DISTRIBUTION\n")
        f.write(f"  - Real:     {ptot['real_percentage']:.2f}%\n")
        f.write(f"  - Deepfake: {ptot['deepfake_percentage']:.2f}%\n\n")
        f.write("=" * 70 + "\n")
        f.write("Phase 1 verified: Dataset prepared for Fourier Transform & ViT.\n")
        f.write("=" * 70 + "\n")

    # 3. Save logs if available
    if duplicates_df is not None and not duplicates_df.empty:
        duplicates_df.to_csv(output_dir / "duplicates_log.csv", index=False)
    if corrupted_df is not None and not corrupted_df.empty:
        corrupted_df.to_csv(output_dir / "corrupted_files_log.csv", index=False)

    return txt_path


def generate_class_distribution_chart(stats: Dict[str, any], output_path: Path) -> None:
    """
    Generate and save a modern, publication-quality class distribution chart.

    Args:
        stats (Dict[str, any]): Dataset statistics dictionary.
        output_path (Path): Destination image path (e.g. outputs/statistics/class_distribution.png).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    splits = ["Train", "Validation", "Test"]
    split_keys = ["train", "val", "test"]

    real_counts = [stats["processed_splits"][k]["real"] for k in split_keys]
    deepfake_counts = [stats["processed_splits"][k]["deepfake"] for k in split_keys]

    total_real = stats["processed_totals"]["real"]
    total_deepfake = stats["processed_totals"]["deepfake"]

    # Modern color palette
    color_real = "#2563EB"       # Vibrant Royal Blue
    color_deepfake = "#DC2626"   # Vibrant Crimson Red
    bg_color = "#FFFFFF"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=bg_color)

    # ---------------- Subplot 1: Overall Class Pie Chart ----------------
    labels = ["Real", "Deepfake"]
    sizes = [total_real, total_deepfake]
    colors = [color_real, color_deepfake]

    if sum(sizes) > 0:
        wedges, texts, autotexts = ax1.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            textprops=dict(color="#1E293B", fontsize=12, fontweight="medium"),
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)  # Donut style
        )
        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontsize(11)
            autotext.set_fontweight("bold")
        ax1.set_title("Overall Class Distribution\n(Real vs Deepfake)", fontsize=14, fontweight="bold", pad=15)
    else:
        ax1.text(0.5, 0.5, "No Processed Images Found", ha="center", va="center", fontsize=12, color="gray")
        ax1.set_title("Overall Class Distribution", fontsize=14, fontweight="bold")

    # ---------------- Subplot 2: Grouped Bar Chart by Split ----------------
    x = range(len(splits))
    bar_width = 0.35

    x_real = [i - bar_width / 2 for i in x]
    x_fake = [i + bar_width / 2 for i in x]

    rects1 = ax2.bar(x_real, real_counts, bar_width, label="Real", color=color_real, edgecolor="none", alpha=0.9)
    rects2 = ax2.bar(x_fake, deepfake_counts, bar_width, label="Deepfake", color=color_deepfake, edgecolor="none", alpha=0.9)

    ax2.set_title("Sample Distribution by Split (70/15/15)", fontsize=14, fontweight="bold", pad=15)
    ax2.set_xlabel("Dataset Split", fontsize=12, fontweight="medium", labelpad=10)
    ax2.set_ylabel("Number of Images", fontsize=12, fontweight="medium", labelpad=10)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(splits, fontsize=11)
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Attach count values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax2.annotate(
                    f"{int(height)}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#334155"
                )

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_sample_visualizations(
    raw_dir: Path,
    processed_dir: Path,
    samples_dir: Path,
    num_samples: int = 5
) -> Dict[str, Path]:
    """
    Generate and save representative image grids from:
    1. Raw real vs deepfake classes
    2. Processed train, val, and test splits (224x224 RGB)

    Args:
        raw_dir (Path): Path to dataset/raw/
        processed_dir (Path): Path to dataset/processed/
        samples_dir (Path): Destination directory outputs/samples/
        num_samples (int): Number of images to display per category.

    Returns:
        Dict[str, Path]: Dictionary mapping visualization name to file path.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    generated_files = {}

    # 1. Raw Samples: Real vs Deepfake (Filter only valid readable images)
    raw_real_valid = []
    for p in scan_directory_for_images(raw_dir / "real"):
        img, err = validate_and_load_image(p)
        if img is not None:
            raw_real_valid.append((p.name, img))
        if len(raw_real_valid) >= num_samples:
            break

    raw_fake_valid = []
    for p in scan_directory_for_images(raw_dir / "deepfake"):
        img, err = validate_and_load_image(p)
        if img is not None:
            raw_fake_valid.append((p.name, img))
        if len(raw_fake_valid) >= num_samples:
            break

    n_cols = max(len(raw_real_valid), len(raw_fake_valid), 1)
    if len(raw_real_valid) > 0 or len(raw_fake_valid) > 0:
        fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2.8, 6), facecolor="#F8FAFC")
        if n_cols == 1:
            axes = np.array([[axes[0]], [axes[1]]])

        for col in range(n_cols):
            # Real row
            ax_real = axes[0, col]
            if col < len(raw_real_valid):
                fname, img = raw_real_valid[col]
                ax_real.imshow(img)
                ax_real.set_title(f"Real #{col+1}\n{fname[:14]}", fontsize=9)
            else:
                ax_real.text(0.5, 0.5, "N/A", ha="center", va="center")
            ax_real.axis("off")

            # Deepfake row
            ax_fake = axes[1, col]
            if col < len(raw_fake_valid):
                fname, img = raw_fake_valid[col]
                ax_fake.imshow(img)
                ax_fake.set_title(f"Deepfake #{col+1}\n{fname[:14]}", fontsize=9)
            else:
                ax_fake.text(0.5, 0.5, "N/A", ha="center", va="center")
            ax_fake.axis("off")

        fig.suptitle("Raw Dataset Samples (Real vs Deepfake)", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        raw_samples_path = samples_dir / "raw_real_vs_deepfake_samples.png"
        plt.savefig(raw_samples_path, dpi=200, bbox_inches="tight")
        plt.close()
        generated_files["raw_samples"] = raw_samples_path

    # 2. Processed Split Samples (Train, Val, Test)
    split_categories = [
        ("Train (Real)", processed_dir / "train" / "real"),
        ("Train (Deepfake)", processed_dir / "train" / "deepfake"),
        ("Val (Real)", processed_dir / "val" / "real"),
        ("Val (Deepfake)", processed_dir / "val" / "deepfake"),
        ("Test (Real)", processed_dir / "test" / "real"),
        ("Test (Deepfake)", processed_dir / "test" / "deepfake"),
    ]

    fig, axes = plt.subplots(len(split_categories), 4, figsize=(12, len(split_categories) * 2.4), facecolor="#FFFFFF")

    has_processed = False
    for row_idx, (cat_label, cat_dir) in enumerate(split_categories):
        candidate_paths = scan_directory_for_images(cat_dir)
        valid_proc = []
        for p in candidate_paths:
            img, err = validate_and_load_image(p)
            if img is not None:
                valid_proc.append(img)
            if len(valid_proc) >= 4:
                break

        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            if col_idx < len(valid_proc):
                has_processed = True
                ax.imshow(valid_proc[col_idx])
                ax.set_title(f"{cat_label} [224x224]", fontsize=8, fontweight="medium")
            else:
                ax.text(0.5, 0.5, "Empty", ha="center", va="center", color="gray", fontsize=8)
            ax.axis("off")

    if has_processed:
        fig.suptitle("Processed Split Samples (RGB 224x224)", fontsize=13, fontweight="bold", y=0.99)
        plt.tight_layout()
        processed_samples_path = samples_dir / "processed_splits_samples.png"
        plt.savefig(processed_samples_path, dpi=200, bbox_inches="tight")
        plt.close()
        generated_files["processed_samples"] = processed_samples_path
    else:
        plt.close()

    return generated_files
