"""
=============================================================================
B.Tech Major Project - Phase 1 & Phase 2
Project Title: Deepfake Image and Video Detection Using Fourier Transform
               and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Phase 1 (preprocessing) workflow:
  1. Check raw dataset directories
  2. Detect & report invalid / corrupted files (without crashing)
  3. Detect duplicate images using cryptographic & pixel hashing (data leakage prevention)
  4. Perform reproducible stratified train/val/test split (70% / 15% / 15%)
  5. Preprocess images (RGB conversion, 224x224 Lanczos resizing, lossless PNG output)
  6. Generate comprehensive statistics reports (TXT, JSON, CSV) & distribution charts
  7. Generate representative sample visualizations

Phase 2 (Fourier / frequency-domain analysis) workflow:
  - Load processed 224x224 images from dataset/processed/
  - Convert to grayscale and apply 2D-FFT (numpy.fft.fft2 + fftshift)
  - Compute log-magnitude spectrum and phase spectrum
  - Compute azimuthally-averaged radial power spectrum (1D feature)
  - Save per-image comparison figures and per-class comparison chart
  - Export log-magnitude and RPS arrays as .npy files for Phase 3/4

NOTE: Phase 2 does NOT classify images or report accuracy.
      It is a frequency-domain feature extraction and visualisation step.
"""

import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Optional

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
FOURIER_DIR = OUTPUTS_DIR / "fourier"   # Phase 2 output root
VIT_DIR = OUTPUTS_DIR / "vit"           # Phase 3 output root
FUSION_DIR = OUTPUTS_DIR / "fusion"     # Phase 4 output root


def print_banner():
    """Display project header banner."""
    print("=" * 76)
    print("  MAJOR PROJECT: DEEPFAKE IMAGE & VIDEO DETECTION")
    print("  TECHNIQUE: FOURIER TRANSFORM & VISION TRANSFORMER")
    print("  PHASE 1: DATASET VERIFICATION & PREPROCESSING PIPELINE")
    print("  PHASE 2: FOURIER TRANSFORM / FREQUENCY-DOMAIN ANALYSIS")
    print("  PHASE 3: VISION TRANSFORMER (ViT) FEATURE EXTRACTION")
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


# =============================================================================
# PHASE 2 — Fourier Transform Analysis
# =============================================================================

def run_fft_analysis(max_per_class: int = 20, save_npy: bool = True) -> None:
    """
    Phase 2 entry point: run the FFT pipeline over all processed images.

    Outputs are saved to outputs/fourier/:
      figures/      – per-image 4-panel comparison figures
      spectra/      – per-image radial power spectrum plots
      features/     – .npy files of log-magnitude and RPS arrays
      class_comparison.png  – side-by-side average spectra
      fft_pipeline_summary.json

    IMPORTANT: This function analyses frequency-domain features.
               It does NOT classify images or produce accuracy metrics.
    """
    from fourier.fft_pipeline import run_fft_pipeline

    print("\n" + "-" * 76)
    print("[PHASE 2] FOURIER TRANSFORM / FREQUENCY-DOMAIN ANALYSIS")
    print("-" * 76)

    # Check whether processed images exist
    proc_real = PROCESSED_DIR / "train" / "real"
    proc_fake = PROCESSED_DIR / "train" / "deepfake"
    n_real = len(list(proc_real.glob("*.png"))) if proc_real.exists() else 0
    n_fake = len(list(proc_fake.glob("*.png"))) if proc_fake.exists() else 0

    if n_real + n_fake == 0:
        print("\n  [!] No processed images found in dataset/processed/.")
        print("      Run Phase 1 first:  python main.py --run-all")
        print("      Or use demo data:   python main.py --generate-demo  then  --run-all")
        return

    print(f"  Found: {n_real} real + {n_fake} deepfake images in train split.")
    print(f"  Output directory: {FOURIER_DIR.relative_to(PROJECT_ROOT)}")
    print("  Processing ...\n")

    summary = run_fft_pipeline(
        processed_dir=PROCESSED_DIR,
        output_dir=FOURIER_DIR,
        max_per_class=max_per_class,
        save_npy=save_npy,
        splits=("train", "val", "test"),
        verbose=True,
    )

    print("\n" + "=" * 76)
    print("PHASE 2 RESULTS")
    print(f"  Processed — Real: {summary['processed']['real']}  "
          f"Deepfake: {summary['processed']['deepfake']}")
    print(f"  Errors    — Real: {summary['errors']['real']}  "
          f"Deepfake: {summary['errors']['deepfake']}")
    print(f"  Files saved: {len(summary['saved_files'])}")
    if summary.get('warning'):
        print(f"\n  WARNING: {summary['warning']}")
    print(f"\n  [OK] All outputs saved to: {FOURIER_DIR.relative_to(PROJECT_ROOT)}")
    print("  [OK] class_comparison.png — side-by-side frequency spectra")
    print("  [OK] fft_pipeline_summary.json — structured run summary")
    print("\n  NOTE: FFT analysis alone is NOT sufficient to classify deepfakes.")
    print("        Phase 2 is an exploratory feature extraction step.")
    print("=" * 76 + "\n")


# =============================================================================
# PHASE 3 — Vision Transformer (ViT) Feature Extraction
# =============================================================================

def run_vit_feature_extraction(
    max_per_class: int = 20,
    batch_size: int = 16,
    device: str = None,
    pretrained: bool = True,
) -> None:
    """
    Phase 3 entry point: extract Vision Transformer embeddings from processed images.

    Outputs are saved to outputs/vit/:
      features/             – .npz files for each image and aggregated class archives
      figures/              – sample 14x14 spatial activation heatmaps
      class_embedding_comparison.png – diagnostic norm comparison boxplot
      feature_mapping_index.json     – cross-modal link between FFT and ViT features
      vit_pipeline_summary.json      – structured pipeline run report

    IMPORTANT: This function extracts spatial patch and CLS token embeddings.
               It does NOT train a classifier or produce accuracy metrics.
    """
    from vit.vit_pipeline import run_vit_pipeline

    print("\n" + "-" * 76)
    print("[PHASE 3] VISION TRANSFORMER (ViT) FEATURE EXTRACTION")
    print("-" * 76)

    # Check whether processed images exist
    proc_real = PROCESSED_DIR / "train" / "real"
    proc_fake = PROCESSED_DIR / "train" / "deepfake"
    n_real = len(list(proc_real.glob("*.png"))) if proc_real.exists() else 0
    n_fake = len(list(proc_fake.glob("*.png"))) if proc_fake.exists() else 0

    if n_real + n_fake == 0:
        print("\n  [!] No processed images found in dataset/processed/.")
        print("      Run Phase 1 first:  python main.py --run-all")
        print("      Or use demo data:   python main.py --generate-demo  then  --run-all")
        return

    print(f"  Found: {n_real} real + {n_fake} deepfake images in train split.")
    print(f"  Output directory: {VIT_DIR.relative_to(PROJECT_ROOT)}")
    print("  Architecture: ViT-Base/16 (224x224 RGB inputs, 196 patches, 768-d)")
    print("  Extracting embeddings ...\n")

    summary = run_vit_pipeline(
        processed_dir=PROCESSED_DIR,
        output_dir=VIT_DIR,
        fourier_dir=FOURIER_DIR,
        max_per_class=max_per_class,
        batch_size=batch_size,
        device=device,
        pretrained=pretrained,
        splits=("train", "val", "test"),
        save_visualizations=True,
        verbose=True,
    )

    print("\n" + "=" * 76)
    print("PHASE 3 RESULTS")
    print(f"  Device used: {summary.get('device_actual', 'cpu')}")
    print(f"  Processed  - Real: {summary['processed']['real']}  "
          f"Deepfake: {summary['processed']['deepfake']}")
    print(f"  Errors     - Real: {summary['errors']['real']}  "
          f"Deepfake: {summary['errors']['deepfake']}")
    print(f"  Files saved: {len(summary['saved_files'])}")
    if summary.get("cross_modal_mapping"):
        cm = summary["cross_modal_mapping"]
        print(f"  Cross-Modal Mapping - Total: {cm['total_images']} | "
              f"FFT: {cm['with_fft_logmag']} | ViT: {cm['with_vit_embedding']} | "
              f"Fusion-Ready: {cm['fusion_ready']}")
    if summary.get("warning"):
        print(f"\n  WARNING: {summary['warning']}")
    print(f"\n  [OK] All outputs saved to: {VIT_DIR.relative_to(PROJECT_ROOT)}")
    print("  [OK] feature_mapping_index.json - 1-to-1 mapping linking FFT to ViT features")
    print("  [OK] vit_pipeline_summary.json - structured run summary")
    print("\n  NOTE: ViT extraction outputs representations, NOT classification verdicts.")
    print("        Phase 4 will combine FFT and ViT features to train the detector.")
    print("=" * 76 + "\n")


def run_video_face_extraction(frames_per_video: int = 8) -> None:
    """
    Extract face crops from FaceForensics++ original and Deepfakes c23 videos.
    Partitions videos strictly by PAIR IDENTITY before splitting to prevent data leakage.
    Outputs:
      dataset/processed/{train,val,test}/{real,deepfake}/*.png
      dataset/manifest.csv
      dataset/manifest.json
    """
    from preprocessing.video_dataset import build_face_dataset_pipeline

    print("\n" + "-" * 76)
    print("[DATASET ACQUISITION] FACEFORENSICS++ VIDEO FACE EXTRACTION")
    print("-" * 76)

    source_dir = DATASET_DIR / "source"
    if not source_dir.exists():
        print(f"\n  [!] Source video folder not found at: {source_dir}")
        print("      Run the FaceForensics download script first.")
        return

    summary = build_face_dataset_pipeline(
        source_dir=source_dir,
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        models_dir=PROJECT_ROOT / "models",
        manifest_csv=DATASET_DIR / "manifest.csv",
        manifest_json=DATASET_DIR / "manifest.json",
        frames_per_video=frames_per_video,
        train_count=3,
        val_count=1,
        test_count=1,
        verbose=True,
    )
    print("\n[OK] FaceForensics++ face dataset successfully prepared!")
    print(f"     Manifest CSV: {DATASET_DIR / 'manifest.csv'}")
    print(f"     Manifest JSON: {DATASET_DIR / 'manifest.json'}")


# =============================================================================
# PHASE 4 — Multimodal Feature Fusion and Classifier Training
# =============================================================================

def run_multimodal_fusion(
    batch_size: int = 16,
    max_epochs: int = 50,
    learning_rate: float = 1e-3,
    dropout: float = 0.3,
    device: str = "cpu",
) -> None:
    """
    Phase 4 entry point: train and evaluate multimodal fusion classifier (FFT + ViT).
    Features:
      - 158-d Fourier Radial Power Spectrum (azimuthally averaged)
      - 768-d Vision Transformer CLS token spatial embedding
      - Total matrix shape: (160, 926)
    Selection & Evaluation Protocol:
      - Train/Val/Test splits from manifest.csv (0% video or pair leakage)
      - Checkpoint selection strictly driven by validation performance
      - Final test evaluation strictly held out until model selection completes
    """
    from fusion.pipeline import run_fusion_pipeline

    manifest_path = DATASET_DIR / "manifest.csv"
    if not manifest_path.exists():
        print(f"\n  [!] Dataset manifest not found at: {manifest_path}")
        print("      Run Phase 1 video face extraction first:  python main.py --extract-faces")
        return

    fourier_features = FOURIER_DIR / "features"
    vit_features = VIT_DIR / "features"

    if not vit_features.exists():
        print(f"\n  [!] ViT features not found at: {vit_features}")
        print("      Run Phase 3 ViT extraction first:  python main.py --vit")
        return

    summary = run_fusion_pipeline(
        manifest_path=manifest_path,
        fourier_features_dir=fourier_features,
        vit_features_dir=vit_features,
        output_dir=FUSION_DIR,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=10,
        learning_rate=learning_rate,
        dropout=dropout,
        device=device,
        verbose=True,
    )


# =============================================================================
# Interactive Menu
# =============================================================================

def interactive_menu():
    """Display interactive numbered console menu."""
    while True:
        print_banner()
        print("\nChoose an option:")
        print("  --- Phase 1: Dataset & Preprocessing ---")
        print("  1. Check Raw Dataset (Scan folders, list file counts)")
        print("  2. Detect Corrupted / Invalid Files")
        print("  3. Detect Duplicate Images (Data Leakage Check)")
        print("  4. Run Full Preprocessing Pipeline (Steps 1 to 7)")
        print("  5. Generate Statistics Reports & Distribution Chart")
        print("  6. Generate Sample Visualizations")
        print("  7. Generate Synthetic Demo Images (Quick Test)")
        print("  --- Phase 2: Fourier Transform Analysis ---")
        print("  8. Run FFT Analysis (Frequency-Domain Feature Extraction)")
        print("  --- Phase 3: Vision Transformer Feature Extraction ---")
        print("  9. Run ViT Feature Extraction (Spatial Embeddings & Cross-Modal Index)")
        print("  --- FaceForensics++ Video Dataset Acquisition ---")
        print("  10. Extract Faces from FaceForensics++ Videos (Identity-Safe)")
        print("  --- Phase 4: Multimodal Feature Fusion & Training ---")
        print("  11. Train & Evaluate Multimodal Fusion Classifier (FFT + ViT)")
        print("  --- Phase 5: Inference & Detection ---")
        print("  12. Single-Image Deepfake Detection")
        print("  13. Video Deepfake Detection")
        print("  14. Group-Photo Multi-Face Detection (All Faces)")
        print("  15. Launch Web Demo")
        print("  --- ---")
        print("  16. Exit")

        choice = input("\nEnter your choice (1-16): ").strip()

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
            run_fft_analysis()
        elif choice == "9":
            run_vit_feature_extraction()
        elif choice == "10":
            run_video_face_extraction()
        elif choice == "11":
            run_multimodal_fusion()
        elif choice == "12":
            img_path = input("Enter path to image file: ").strip()
            if img_path:
                run_image_inference(Path(img_path))
        elif choice == "13":
            vid_path = input("Enter path to video file (.mp4): ").strip()
            if vid_path:
                run_video_inference(Path(vid_path))
        elif choice == "14":
            img_path = input("Enter path to group photo image file: ").strip()
            if img_path:
                run_group_photo_inference(Path(img_path))
        elif choice == "15":
            run_web_demo()
        elif choice == "16":
            print("\nExiting. Thank you!")
            break
        else:
            print("\n[!] Invalid choice. Please enter a number between 1 and 16.")

        input("\nPress Enter to continue...")


# =============================================================================
# PHASE 5 — End-to-End Image & Video Inference
# =============================================================================

def _create_phase5_predictor(model_mode: str = "legacy", threshold: float = 0.50):
    """Build DeepfakePredictor for 'legacy' (default) or experimental 'mild_70_30' mode."""
    from inference.predictor import DeepfakePredictor

    if model_mode == "legacy":
        checkpoint_path = FUSION_DIR / "checkpoints" / "best_checkpoint.pt"
        if not checkpoint_path.exists():
            print(f"\n  [!] Checkpoint not found at: {checkpoint_path}")
            print("      Run Phase 4 training first: python main.py --train-fusion")
            return None, checkpoint_path
        return DeepfakePredictor(checkpoint_path=checkpoint_path, threshold=threshold, model_mode="legacy"), checkpoint_path

    ensemble_dir = PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / "mild_70_30"
    if not (ensemble_dir / "fold_1" / "checkpoints" / "model.pt").exists():
        print(f"\n  [!] mild_70_30 ensemble checkpoints not found at: {ensemble_dir}")
        return None, ensemble_dir
    return DeepfakePredictor(checkpoint_path=None, threshold=threshold, model_mode="mild_70_30", ensemble_dir=ensemble_dir), ensemble_dir


def run_image_inference(
    image_path: Path,
    threshold: float = 0.50,
    save_json: Optional[Path] = None,
    model_mode: str = "legacy",
) -> Dict:
    """
    Phase 5 entry point: execute single-image deepfake detection.
    """
    from inference.image_inference import ImageDeepfakeDetector

    predictor, checkpoint_path = _create_phase5_predictor(model_mode=model_mode, threshold=threshold)
    if predictor is None:
        return {"status": "ERROR", "error": "Missing checkpoint"}

    print("\n" + "=" * 76)
    print("PHASE 5: SINGLE-IMAGE DEEPFAKE INFERENCE")
    print("=" * 76)
    print(f"  Target image:     {image_path}")
    print(f"  Model mode:       {model_mode}")
    print(f"  Checkpoint:       {checkpoint_path}")
    print(f"  Threshold:        {threshold:.2f}")
    print("  Processing ...\n")

    detector = ImageDeepfakeDetector(predictor=predictor)

    result = detector.detect_image(image_path)

    print("-" * 76)
    print(f"  Prediction:       {result.get('prediction', 'UNKNOWN')}")
    print(f"  Anomaly Score:    {result.get('score', 0.0):.4f} (Uncalibrated sigmoid)")
    print(f"  Face Detected:    {result.get('face_detected', False)} (Confidence: {result.get('face_confidence', 0.0):.4f})")
    if result.get("face_bbox"):
        print(f"  Bounding Box:     {result['face_bbox']}")
    print(f"  Feature Vector:   {result.get('feature_dim', 926)} dims (158-d FFT + 768-d ViT)")
    print("-" * 76)
    print(f"  Notice: {result.get('disclaimer', '')}")
    print("=" * 76 + "\n")

    if save_json:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)
        print(f"  [OK] Saved results to: {save_json}")

    return result


def run_video_inference(
    video_path: Path,
    num_frames: int = 8,
    threshold: float = 0.50,
    save_json: Optional[Path] = None,
    model_mode: str = "legacy",
) -> Dict:
    """
    Phase 5 entry point: execute temporal video deepfake detection.
    """
    from inference.video_inference import VideoDeepfakeDetector

    predictor, _ = _create_phase5_predictor(model_mode=model_mode, threshold=threshold)
    if predictor is None:
        return {"status": "ERROR", "error": "Missing checkpoint"}

    print("\n" + "=" * 76)
    print("PHASE 5: TEMPORAL VIDEO DEEPFAKE INFERENCE")
    print("=" * 76)
    print(f"  Target video:     {video_path}")
    print(f"  Model mode:       {model_mode}")
    print(f"  Sampled frames:   {num_frames}")
    print(f"  Threshold:        {threshold:.2f}")
    print("  Processing frames ...\n")

    detector = VideoDeepfakeDetector(predictor=predictor, num_frames=num_frames, threshold=threshold)

    result = detector.detect_video(video_path)

    print("-" * 76)
    print(f"  Video Verdict:    {result.get('prediction', 'UNKNOWN')}")
    print(f"  Mean Score:       {result.get('mean_score', 0.0):.4f} (Uncalibrated)")
    print(f"  Vote Ratio:       {result.get('vote_ratio', 0.0)*100:.1f}% frames classified as deepfake")
    print(f"  Max Score:        {result.get('max_score', 0.0):.4f}")
    if "temporal_statistics" in result:
        ts = result["temporal_statistics"]
        print(f"  Frames Analyzed:  {ts.get('frames_with_faces', 0)} / {ts.get('frames_sampled', 0)} (Total: {ts.get('total_video_frames', 0)})")
        print(f"  Duration:         {ts.get('duration_seconds', 0.0):.2f}s @ {ts.get('fps', 0)} fps")

    if result.get("per_frame_results"):
        print("\n  Per-Frame Breakdown:")
        for fr in result["per_frame_results"]:
            print(f"    - Frame {fr['frame_index']:04d} ({fr['timestamp_sec']}s): {fr['prediction']} (Score: {fr['score']:.4f})")

    print("-" * 76)
    print(f"  Notice: {result.get('disclaimer', '')}")
    print("=" * 76 + "\n")

    if save_json:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)
        print(f"  [OK] Saved results to: {save_json}")

    return result


def run_group_photo_inference(
    image_path: Path,
    threshold: float = 0.50,
    save_json: Optional[Path] = None,
    save_annotated: Optional[Path] = None,
    model_mode: str = "legacy",
) -> Dict:
    """
    Phase 5 extension: multi-face group-photo deepfake detection.

    Detects ALL faces in the image (not just the largest), classifies each
    independently, overlays colored bounding boxes, and prints a results summary.
    """
    from inference.group_photo_inference import GroupPhotoDeepfakeDetector

    predictor, checkpoint_path = _create_phase5_predictor(model_mode=model_mode, threshold=threshold)
    if predictor is None:
        return {"status": "ERROR", "error": "Missing checkpoint"}

    print("\n" + "=" * 76)
    print("PHASE 5: GROUP-PHOTO MULTI-FACE DEEPFAKE DETECTION")
    print("=" * 76)
    print(f"  Target image:     {image_path}")
    print(f"  Model mode:       {model_mode}")
    print(f"  Checkpoint:       {checkpoint_path}")
    print(f"  Threshold:        {threshold:.2f}")
    print("  Detecting all faces and classifying independently ...\n")

    detector = GroupPhotoDeepfakeDetector(predictor=predictor)

    result = detector.detect_group_photo(image_path)

    print("-" * 76)
    print(f"  Status:                {result.get('status', 'UNKNOWN')}")
    print(f"  Classification Status: {result.get('classification_status', 'UNKNOWN')}")
    print(f"  Overall Verdict:       {result.get('overall_verdict', 'INDETERMINATE')}")
    print(f"  Faces Detected:        {result.get('total_faces_detected', 0)}")
    print(f"  Faces Analyzed:        {result.get('faces_analyzed', 0)}")
    print(f"  Faces Abstained:       {result.get('abstained_face_count', 0)} (low resolution)")
    print(f"  Faces Skipped:         {result.get('faces_skipped', 0)} (too small or low quality)")
    print(f"  Deepfake Faces:        {result.get('deepfake_count', 0)}")
    print(f"  Real Faces:            {result.get('real_count', 0)}")
    print(f"  Max Deepfake Score:    {result.get('max_deepfake_score', 0.0):.4f}")

    per_face = result.get("per_face_results", [])
    if per_face:
        print("\n  Per-Face Breakdown:")
        for f in per_face:
            verdict = f['prediction']
            score = f.get('score')
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A (ABSTAIN)"
            conf = f['face_confidence']
            bbox = f['bbox']
            print(f"    Face {f['face_index']}: {verdict:<15}  score={score_str:<13}  "
                  f"detect_conf={conf:.3f}  bbox={bbox}")

    if result.get("message"):
        print(f"\n  Info: {result['message']}")
    print("-" * 76)
    print(f"  Notice: {result.get('disclaimer', '')[:120]}...")
    print("=" * 76 + "\n")

    # Save annotated image if requested
    if save_annotated and result.get("annotated_image_b64"):
        import base64
        save_annotated = Path(save_annotated)
        save_annotated.parent.mkdir(parents=True, exist_ok=True)
        with open(save_annotated, "wb") as f:
            f.write(base64.b64decode(result["annotated_image_b64"]))
        print(f"  [OK] Saved annotated image to: {save_annotated}")

    if save_json:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        # Remove heavy base64 field from JSON for readability
        result_json = {k: v for k, v in result.items() if k != "annotated_image_b64"}
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(result_json, f, indent=4)
        print(f"  [OK] Saved results JSON to: {save_json}")

    return result


def run_web_demo(port: int = 8080, model_mode: str = "legacy") -> None:
    """
    Phase 5 entry point: start local demonstration web server.
    """
    from inference.web_demo import launch_web_demo

    if model_mode == "legacy":
        checkpoint_path = FUSION_DIR / "checkpoints" / "best_checkpoint.pt"
        if not checkpoint_path.exists():
            print(f"\n  [!] Checkpoint not found at: {checkpoint_path}")
            print("      Run Phase 4 training first: python main.py --train-fusion")
            return
        launch_web_demo(checkpoint_path=checkpoint_path, port=port, model_mode="legacy")
    else:
        ensemble_dir = PROJECT_ROOT / "clean_degradation_balanced_evaluation" / "folds" / "mild_70_30"
        launch_web_demo(checkpoint_path=None, port=port, model_mode="mild_70_30", ensemble_dir=ensemble_dir)



def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Deepfake Detection: Phase 1 (Preprocessing), Phase 2 (FFT), Phase 3 (ViT)"
    )
    # ── Phase 1 flags ──────────────────────────────────────────────────────
    parser.add_argument("--run-all", action="store_true",
                        help="Execute full Phase 1 pipeline (Steps 1 to 7) non-interactively")
    parser.add_argument("--check", action="store_true",
                        help="Check raw dataset status and counts")
    parser.add_argument("--check-corrupted", action="store_true",
                        help="Scan for corrupted/unreadable images")
    parser.add_argument("--check-duplicates", action="store_true",
                        help="Scan for duplicate images")
    parser.add_argument("--stats", action="store_true",
                        help="Compile and save statistics and charts")
    parser.add_argument("--visualize", action="store_true",
                        help="Generate sample image grids")
    parser.add_argument("--generate-demo", action="store_true",
                        help="Generate synthetic test images for immediate testing")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting (default: 42)")
    # ── Phase 2 flags ──────────────────────────────────────────────────────
    parser.add_argument("--fft", action="store_true",
                        help="[Phase 2] Run FFT frequency-domain analysis on processed images")
    parser.add_argument("--fft-max", type=int, default=20,
                        help="[Phase 2] Max images to process per class (default: 20)")
    parser.add_argument("--no-npy", action="store_true",
                        help="[Phase 2] Skip saving .npy feature files")
    # ── Phase 3 flags ──────────────────────────────────────────────────────
    parser.add_argument("--vit", action="store_true",
                        help="[Phase 3] Run ViT feature extraction on processed images")
    parser.add_argument("--vit-max", type=int, default=20,
                        help="[Phase 3] Max images to process per class (default: 20)")
    parser.add_argument("--vit-batch", type=int, default=16,
                        help="[Phase 3] Batch size for ViT inference (default: 16)")
    parser.add_argument("--vit-device", type=str, default=None,
                        help="[Phase 3] Compute device override ('cpu', 'cuda')")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="[Phase 3] Use uninitialized weights (for offline testing)")
    # ── Video Face Extraction flags ────────────────────────────────────────
    parser.add_argument("--extract-faces", action="store_true",
                        help="Extract faces from downloaded FaceForensics++ videos")
    parser.add_argument("--frames-per-video", type=int, default=8,
                        help="Number of candidate frames per video (default: 8)")
    # ── Phase 4 flags ──────────────────────────────────────────────────────
    parser.add_argument("--train-fusion", action="store_true",
                        help="[Phase 4] Train and evaluate multimodal fusion classifier (FFT + ViT)")
    parser.add_argument("--fusion-epochs", type=int, default=50,
                        help="[Phase 4] Maximum training epochs (default: 50)")
    parser.add_argument("--fusion-batch", type=int, default=16,
                        help="[Phase 4] Batch size for fusion training (default: 16)")
    parser.add_argument("--fusion-lr", type=float, default=1e-3,
                        help="[Phase 4] Initial learning rate (default: 0.001)")
    parser.add_argument("--fusion-dropout", type=float, default=0.3,
                        help="[Phase 4] Dropout rate for classifier (default: 0.3)")
    parser.add_argument("--fusion-device", type=str, default="cpu",
                        help="[Phase 4] Compute device override ('cpu', 'cuda')")
    # ── Phase 5 flags ──────────────────────────────────────────────────────
    parser.add_argument("--infer-image", type=str, default=None,
                        help="[Phase 5] Run deepfake detection on a single image file")
    parser.add_argument("--infer-group", type=str, default=None,
                        help="[Phase 5] Run multi-face deepfake detection on a group photograph")
    parser.add_argument("--group-threshold", type=float, default=0.50,
                        help="[Phase 5] Classification threshold for group photo faces (default: 0.50)")
    parser.add_argument("--group-output", type=str, default=None,
                        help="[Phase 5] Path to save annotated group photo with green/red boxes")
    parser.add_argument("--group-save-json", type=str, default=None,
                        help="[Phase 5] Optional path to save group photo detection JSON")
    parser.add_argument("--infer-video", type=str, default=None,
                        help="[Phase 5] Run temporal deepfake detection on an MP4 video")
    parser.add_argument("--infer-frames", type=int, default=8,
                        help="[Phase 5] Number of frames to sample for video inference (default: 8)")
    parser.add_argument("--infer-threshold", type=float, default=0.50,
                        help="[Phase 5] Classification threshold for deepfake verdict (default: 0.50)")
    parser.add_argument("--infer-save-json", type=str, default=None,
                        help="[Phase 5] Optional path to save inference output JSON")
    parser.add_argument("--demo", action="store_true",
                        help="[Phase 5] Launch interactive local web demonstration UI")
    parser.add_argument("--demo-port", type=int, default=8080,
                        help="[Phase 5] Port for local web demo server (default: 8080)")
    parser.add_argument("--model-mode", type=str, default="legacy", choices=["legacy", "mild_70_30"],
                        help="[Phase 5] Inference model mode: 'legacy' (default) or experimental 'mild_70_30'")

    args = parser.parse_args()

    # ── Phase 1 dispatch ───────────────────────────────────────────────────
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
    # ── Phase 2 dispatch ───────────────────────────────────────────────────
    elif args.fft:
        print_banner()
        run_fft_analysis(
            max_per_class=args.fft_max,
            save_npy=not args.no_npy,
        )
    # ── Phase 3 dispatch ───────────────────────────────────────────────────
    elif args.vit:
        print_banner()
        run_vit_feature_extraction(
            max_per_class=args.vit_max,
            batch_size=args.vit_batch,
            device=args.vit_device,
            pretrained=not args.no_pretrained,
        )
    # ── Video Face Extraction dispatch ─────────────────────────────────────
    elif args.extract_faces:
        print_banner()
        run_video_face_extraction(frames_per_video=args.frames_per_video)
    # ── Phase 4 dispatch ───────────────────────────────────────────────────
    elif args.train_fusion:
        print_banner()
        run_multimodal_fusion(
            batch_size=args.fusion_batch,
            max_epochs=args.fusion_epochs,
            learning_rate=args.fusion_lr,
            dropout=args.fusion_dropout,
            device=args.fusion_device,
        )
    # ── Phase 5 dispatch ───────────────────────────────────────────────────
    elif args.infer_image:
        print_banner()
        run_image_inference(
            image_path=Path(args.infer_image),
            threshold=args.infer_threshold,
            save_json=Path(args.infer_save_json) if args.infer_save_json else None,
            model_mode=args.model_mode,
        )
    elif args.infer_group:
        print_banner()
        run_group_photo_inference(
            image_path=Path(args.infer_group),
            threshold=args.infer_threshold,
            save_json=Path(args.infer_save_json) if args.infer_save_json else None,
            save_annotated=Path(args.group_output) if args.group_output else None,
            model_mode=args.model_mode,
        )
    elif args.infer_video:
        print_banner()
        run_video_inference(
            video_path=Path(args.infer_video),
            num_frames=args.infer_frames,
            threshold=args.infer_threshold,
            save_json=Path(args.infer_save_json) if args.infer_save_json else None,
            model_mode=args.model_mode,
        )
    elif args.demo:
        print_banner()
        run_web_demo(port=args.demo_port, model_mode=args.model_mode)
    # ── Default: interactive menu ──────────────────────────────────────────
    else:
        if sys.stdin.isatty():
            interactive_menu()
        else:
            run_full_pipeline(random_seed=args.seed)


if __name__ == "__main__":
    main()
