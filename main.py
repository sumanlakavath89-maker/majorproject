"""
=============================================================================
B.Tech Major Project - Phase 1: Dataset & Preprocessing
Project Title: Deepfake Image and Video Detection Using Fourier Transform
               and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

This main entry point orchestrates the Phase 1 preprocessing workflow:
  1. Check raw dataset directories
  2. Detect & report invalid / corrupted files (without crashing)
  3. Detect duplicate images using cryptographic & pixel hashing (data leakage prevention)
  4. Perform reproducible stratified train/val/test split (70% / 15% / 15%)
  5. Preprocess images (RGB conversion, 224x224 Lanczos resizing, lossless PNG output)
  6. Generate comprehensive statistics reports (TXT, JSON, CSV) & distribution charts
  7. Generate representative sample visualizations
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path so modules can be imported reliably
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.preprocess_images import (
    scan_directory_for_images,
    validate_and_load_image,
    SUPPORTED_EXTENSIONS,
    TARGET_IMAGE_SIZE,
)
from preprocessing.split_dataset import (
    detect_duplicates_in_dataset,
    split_and_preprocess_dataset,
)
from preprocessing.dataset_statistics import (
    compile_dataset_statistics,
    save_statistics_reports,
    generate_class_distribution_chart,
    generate_sample_visualizations,
)


# Define standard project paths
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
RAW_REAL_DIR = RAW_DIR / "real"
RAW_FAKE_DIR = RAW_DIR / "deepfake"

PROCESSED_DIR = DATASET_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATS_DIR = OUTPUTS_DIR / "statistics"
SAMPLES_DIR = OUTPUTS_DIR / "samples"


def print_banner():
    """Display project header banner."""
    print("=" * 76)
    print("  MAJOR PROJECT: DEEPFAKE IMAGE & VIDEO DETECTION")
    print("  TECHNIQUE: FOURIER TRANSFORM & VISION TRANSFORMER")
    print("  PHASE 1: DATASET VERIFICATION & PREPROCESSING PIPELINE")
    print("=" * 76)


def check_dataset_status() -> bool:
    """
    Step 1: Check if raw dataset folders exist and contain images.

    Returns:
        bool: True if images exist to process, False otherwise.
    """
    print("\n" + "-" * 76)
    print("[STEP 1/7] CHECKING RAW DATASET STRUCTURE & FILES")
    print("-" * 76)

    # Ensure directories exist
    RAW_REAL_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FAKE_DIR.mkdir(parents=True, exist_ok=True)

    real_files = scan_directory_for_images(RAW_REAL_DIR)
    fake_files = scan_directory_for_images(RAW_FAKE_DIR)

    print(f"  * Real Images Directory:     {RAW_REAL_DIR}")
    print(f"    Found: {len(real_files)} valid file(s)")
    print(f"  * Deepfake Images Directory: {RAW_FAKE_DIR}")
    print(f"    Found: {len(fake_files)} valid file(s)")
    print(f"  * Supported formats:         {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    total_count = len(real_files) + len(fake_files)
    if total_count == 0:
        print("\n  [!] NOTICE: Raw dataset directories are currently empty.")
        print("      To run preprocessing, please place your images into:")
        print(f"        1. Real images:     {RAW_REAL_DIR.relative_to(PROJECT_ROOT)}")
        print(f"        2. Deepfake images: {RAW_FAKE_DIR.relative_to(PROJECT_ROOT)}")
        print("      Then rerun: python main.py")
        return False
    elif len(real_files) == 0:
        print("\n  [!] WARNING: No real images found in raw/real/.")
    elif len(fake_files) == 0:
        print("\n  [!] WARNING: No deepfake images found in raw/deepfake/.")

    return True


def check_corrupted_files():
    """Step 2: Inspect raw images for corruption without modifying files."""
    print("\n" + "-" * 76)
    print("[STEP 2/7] DETECTING CORRUPTED / UNREADABLE IMAGES")
    print("-" * 76)

    for class_name, dir_path in [("real", RAW_REAL_DIR), ("deepfake", RAW_FAKE_DIR)]:
        files = scan_directory_for_images(dir_path)
        corrupted = []
        for p in files:
            img, err = validate_and_load_image(p)
            if img is None:
                corrupted.append((p.name, err))

        print(f"  * Class '{class_name}': {len(files) - len(corrupted)} readable, {len(corrupted)} corrupted/invalid")
        if corrupted:
            for fname, err in corrupted[:5]:
                print(f"    - Skipped: {fname} (Error: {err})")
            if len(corrupted) > 5:
                print(f"    - ... and {len(corrupted) - 5} more.")


def check_duplicate_files():
    """Step 3: Inspect raw images for duplicates to prevent data leakage."""
    print("\n" + "-" * 76)
    print("[STEP 3/7] DETECTING DUPLICATE IMAGES (DATA LEAKAGE PREVENTION)")
    print("-" * 76)

    for class_name, dir_path in [("real", RAW_REAL_DIR), ("deepfake", RAW_FAKE_DIR)]:
        files = scan_directory_for_images(dir_path)
        valid_files = [p for p in files if validate_and_load_image(p)[0] is not None]
        unique_files, duplicates = detect_duplicates_in_dataset(valid_files, use_pixel_hash=True)

        print(f"  * Class '{class_name}': {len(unique_files)} unique images, {len(duplicates)} duplicate(s) detected")
        if duplicates:
            for d in duplicates[:5]:
                print(f"    - Duplicate found: {d['filename']} matches original {Path(d['original_path']).name}")
            if len(duplicates) > 5:
                print(f"    - ... and {len(duplicates) - 5} more.")


def run_full_pipeline(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
):
    """
    Run complete Phase 1 pipeline:
      1. Check dataset
      2. Detect invalid
      3. Deduplicate
      4. Split dataset (70% train, 15% val, 15% test)
      5. Preprocess images (224x224 RGB)
      6. Generate statistics
      7. Generate sample visualizations
    """
    print_banner()

    # Step 1: Check dataset
    has_files = check_dataset_status()
    if not has_files:
        return

    # Steps 2 to 5: Validation, Deduplication, Splitting & Preprocessing
    print("\n" + "-" * 76)
    print("[STEPS 2 - 5] SPLITTING & PREPROCESSING DATASET")
    print(f"Target: 224x224 RGB | Split Ratios: {train_ratio*100:.0f}% / {val_ratio*100:.0f}% / {test_ratio*100:.0f}%")
    print("-" * 76)

    results = split_and_preprocess_dataset(
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        target_size=TARGET_IMAGE_SIZE
    )

    # Step 6: Generate Statistics & Visual Chart
    print("\n" + "-" * 76)
    print("[STEP 6/7] COMPILING DATASET STATISTICS & DISTRIBUTION CHART")
    print("-" * 76)

    stats = compile_dataset_statistics(
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        num_duplicates=results["total_duplicates"],
        num_corrupted=results["total_corrupted"]
    )

    report_path = save_statistics_reports(
        stats=stats,
        output_dir=STATS_DIR,
        duplicates_df=results["duplicates_df"],
        corrupted_df=results["corrupted_df"]
    )

    chart_path = STATS_DIR / "class_distribution.png"
    generate_class_distribution_chart(stats=stats, output_path=chart_path)

    print(f"  [OK] Saved audit report:        {report_path.relative_to(PROJECT_ROOT)}")
    print(f"  [OK] Saved JSON metrics:         {(STATS_DIR / 'dataset_statistics.json').relative_to(PROJECT_ROOT)}")
    print(f"  [OK] Saved distribution chart:   {chart_path.relative_to(PROJECT_ROOT)}")

    # Step 7: Sample Visualizations
    print("\n" + "-" * 76)
    print("[STEP 7/7] GENERATING SAMPLE VISUALIZATIONS")
    print("-" * 76)

    sample_files = generate_sample_visualizations(
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        samples_dir=SAMPLES_DIR,
        num_samples=5
    )

    for k, p in sample_files.items():
        print(f"  [OK] Saved sample figure ({k}): {p.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 76)
    print("PHASE 1 COMPLETE: DATASET SUCCESSFULLY PREPARED!")
    print(f"Total Processed Images: {results['total_processed']} (Saved in dataset/processed/)")
    print("Original raw dataset was preserved untouched.")
    print("Ready for Phase 2: Fourier Transform / FFT analysis.")
    print("=" * 76 + "\n")


def generate_demo_samples():
    """
    Optional utility: Creates 10 synthetic sample images (5 real, 5 deepfake)
    allowing users to immediately test the full pipeline before placing real datasets.
    """
    import shutil
    from PIL import Image, ImageDraw

    RAW_REAL_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FAKE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGenerating 10 synthetic demo images for Phase 1 pipeline testing...")

    # Create 5 distinct synthetic real images
    palette_real = [
        (220, 240, 255), (230, 255, 230), (255, 245, 220), (250, 235, 245), (235, 245, 240)
    ]
    for i in range(1, 6):
        img = Image.new("RGB", (300, 300), color=palette_real[i - 1])
        draw = ImageDraw.Draw(img)
        # Unique shape and position per demo sample
        cx, cy = 150 + (i - 3) * 15, 150 + (i - 3) * 10
        r = 60 + i * 8
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(230 - i * 15, 200 + i * 5, 175), outline=(50, 50, 50), width=3)
        draw.rectangle([50, 20, 100 + i * 25, 70 + i * 15], fill=(70 + i * 20, 100, 150))
        draw.text((20, 20), f"Demo Real Image #{i}", fill=(10, 10, 10))
        img.save(RAW_REAL_DIR / f"demo_real_{i:02d}.jpg", quality=95)

    # Create 5 distinct synthetic deepfake images
    palette_fake = [
        (255, 230, 230), (255, 240, 225), (240, 225, 250), (255, 220, 240), (245, 235, 230)
    ]
    for i in range(1, 6):
        img = Image.new("RGB", (300, 300), color=palette_fake[i - 1])
        draw = ImageDraw.Draw(img)
        # Visual artifacts simulating deepfake manipulation
        cx, cy = 150 - (i - 3) * 15, 150 - (i - 3) * 10
        r = 65 + i * 6
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(210 + i * 5, 180 - i * 10, 160), outline=(220, 30, 30), width=4)
        draw.line([20, 100 + i * 25, 280, 100 + i * 25], fill=(200, 20, 200), width=4)
        draw.rectangle([180 - i * 15, 200, 270, 260], fill=(220, 80 + i * 20, 30))
        draw.text((20, 20), f"Demo Deepfake #{i}", fill=(10, 10, 10))
        img.save(RAW_FAKE_DIR / f"demo_deepfake_{i:02d}.png")

    # Add 1 deliberate duplicate copy using exact copy
    shutil.copy2(RAW_REAL_DIR / "demo_real_01.jpg", RAW_REAL_DIR / "demo_real_01_duplicate_copy.jpg")

    print("Created 5 real demo images, 5 deepfake demo images, and 1 duplicate image.")
    print("Files placed in dataset/raw/real/ and dataset/raw/deepfake/.")


def interactive_menu():
    """Display interactive numbered console menu."""
    while True:
        print_banner()
        print("\nChoose an option:")
        print("  1. Check Raw Dataset (Scan folders, list file counts)")
        print("  2. Detect Corrupted / Invalid Files")
        print("  3. Detect Duplicate Images (Data Leakage Check)")
        print("  4. Run Full Preprocessing Pipeline (Steps 1 to 7)")
        print("  5. Generate Statistics Reports & Distribution Chart")
        print("  6. Generate Sample Visualizations")
        print("  7. Generate Synthetic Demo Images (Quick Test)")
        print("  8. Exit")

        choice = input("\nEnter your choice (1-8): ").strip()

        if choice == "1":
            check_dataset_status()
        elif choice == "2":
            check_corrupted_files()
        elif choice == "3":
            check_duplicate_files()
        elif choice == "4":
            run_full_pipeline()
        elif choice == "5":
            stats = compile_dataset_statistics(RAW_DIR, PROCESSED_DIR)
            save_statistics_reports(stats, STATS_DIR)
            generate_class_distribution_chart(stats, STATS_DIR / "class_distribution.png")
            print(f"\n[OK] Statistics saved to: {STATS_DIR.relative_to(PROJECT_ROOT)}")
        elif choice == "6":
            generate_sample_visualizations(RAW_DIR, PROCESSED_DIR, SAMPLES_DIR)
            print(f"\n[OK] Visualizations saved to: {SAMPLES_DIR.relative_to(PROJECT_ROOT)}")
        elif choice == "7":
            generate_demo_samples()
        elif choice == "8":
            print("\nExiting. Thank you!")
            break
        else:
            print("\n[!] Invalid choice. Please enter a number between 1 and 8.")

        input("\nPress Enter to continue...")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phase 1: Dataset & Preprocessing Pipeline for Deepfake Detection"
    )
    parser.add_argument("--run-all", action="store_true", help="Execute full pipeline (Steps 1 to 7) non-interactively")
    parser.add_argument("--check", action="store_true", help="Check raw dataset status and counts")
    parser.add_argument("--check-corrupted", action="store_true", help="Scan for corrupted/unreadable images")
    parser.add_argument("--check-duplicates", action="store_true", help="Scan for duplicate images")
    parser.add_argument("--stats", action="store_true", help="Compile and save statistics and charts")
    parser.add_argument("--visualize", action="store_true", help="Generate sample image grids")
    parser.add_argument("--generate-demo", action="store_true", help="Generate synthetic test images for immediate testing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting (default: 42)")

    args = parser.parse_args()

    if args.run_all:
        run_full_pipeline(random_seed=args.seed)
    elif args.check:
        print_banner()
        check_dataset_status()
    elif args.check_corrupted:
        print_banner()
        check_corrupted_files()
    elif args.check_duplicates:
        print_banner()
        check_duplicate_files()
    elif args.stats:
        print_banner()
        stats = compile_dataset_statistics(RAW_DIR, PROCESSED_DIR)
        save_statistics_reports(stats, STATS_DIR)
        generate_class_distribution_chart(stats, STATS_DIR / "class_distribution.png")
        print(f"[OK] Statistics generated in {STATS_DIR.relative_to(PROJECT_ROOT)}")
    elif args.visualize:
        print_banner()
        generate_sample_visualizations(RAW_DIR, PROCESSED_DIR, SAMPLES_DIR)
        print(f"[OK] Visualizations generated in {SAMPLES_DIR.relative_to(PROJECT_ROOT)}")
    elif args.generate_demo:
        print_banner()
        generate_demo_samples()
    else:
        # Default behavior when run without arguments:
        # If terminal is interactive, show menu; or if user just runs `python main.py`, run-all or menu
        if sys.stdin.isatty():
            interactive_menu()
        else:
            run_full_pipeline(random_seed=args.seed)


if __name__ == "__main__":
    main()
