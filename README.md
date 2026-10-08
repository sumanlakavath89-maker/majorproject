# Deepfake Image and Video Detection Using Fourier Transform and Vision Transformer

**B.Tech ECE Major Project — Digital Image Processing**  
**Phase 1: Dataset Architecture & Preprocessing Pipeline**

---

## 1. Project Overview

Digital facial manipulation and generative deepfake synthesis have become pervasive security challenges. This major project investigates frequency-domain spatial artifacts and deep vision architectures to detect manipulated imagery and videos. 

The core research pipeline consists of 5 sequential phases:
- **Phase 1 (Current):** Dataset curation, corruption filtering, deduplication, 224×224 RGB preprocessing, and stratified reproducible splitting.
- **Phase 2 (Next):** Fourier Transform (2D-FFT / DFT) frequency spectrum extraction to analyze high-frequency manipulation artifacts.
- **Phase 3:** Vision Transformer (ViT) patch embedding and multi-head self-attention feature extraction.
- **Phase 4:** Model training, fusion (frequency + spatial), optimization, and performance evaluation.
- **Phase 5:** End-to-end deepfake video frame inference and detection interface.

> **Note on Phase 1:** No machine learning classification, model training, web applications, or Fourier Transforms are executed in this phase. The sole objective is building a clean, reproducible, leak-free dataset foundation.

---

## 2. What Phase 1 Accomplishes

1. **Non-Destructive Raw Data Handling:** The raw dataset remains 100% untouched and unmodified in its original directory.
2. **Robust Image Validation:** Automatically detects unreadable or corrupted files (`.jpg`, `.jpeg`, `.png`, `.webp`) and skips them safely without crashing.
3. **Data Leakage Prevention (Deduplication):** Computes cryptographic SHA-256 hashes of file contents and RGB pixel buffers before splitting to ensure identical images never leak between training and testing sets.
4. **Standardized RGB Color Processing:** Converts varying image modes (RGBA, Grayscale, CMYK, Palette) into uniform 3-channel RGB.
5. **High-Fidelity Resizing (224×224):** Uses high-quality Lanczos anti-aliasing resampling to preserve high-frequency boundary details essential for later Fourier analysis and Vision Transformer input.
6. **Reproducible Stratified Splitting:** Partitions unique images into:
   - **70% Training**
   - **15% Validation**
   - **15% Testing**
   Balanced evenly across both Real and Deepfake classes using a fixed random seed (`42`).
7. **Comprehensive Audit & Analytics:** Generates formatted text reports (`.txt`), structured JSON metrics (`.json`), CSV logs, publication-grade distribution plots (`.png`), and sample image grids.

---

## 3. Project Directory Structure

```text
DeepfakeDetection/
│
├── dataset/
│   ├── raw/                           <-- Place your original images here (DO NOT edit manually)
│   │   ├── real/                      <-- Authentic face images
│   │   └── deepfake/                  <-- Manipulated/deepfake images
│   │
│   └── processed/                     <-- Generated automatically by the pipeline
│       ├── train/
│       │   ├── real/                  <-- 70% split (224x224 RGB PNG)
│       │   └── deepfake/
│       ├── val/
│       │   ├── real/                  <-- 15% split (224x224 RGB PNG)
│       │   └── deepfake/
│       └── test/
│           ├── real/                  <-- 15% split (224x224 RGB PNG)
│           └── deepfake/
│
├── preprocessing/
│   ├── __init__.py                    <-- Package exports
│   ├── preprocess_images.py           <-- Validation, RGB conversion & Lanczos resize
│   ├── split_dataset.py               <-- Hashing, deduplication & stratified split
│   └── dataset_statistics.py          <-- Audit reporting, Matplotlib charts & sample grids
│
├── outputs/
│   ├── statistics/                    <-- Audit logs, dataset_statistics.txt, JSON & distribution plots
│   └── samples/                       <-- Visual inspection grids of real/fake and split samples
│
├── requirements.txt                   <-- Minimal, essential Phase 1 dependencies
├── README.md                          <-- Project documentation
└── main.py                            <-- Command-line workflow & interactive CLI
```

---

## 4. Installation & Environment Setup

### Prerequisites
- Python 3.10+ (Tested on Python 3.10 to 3.14)
- Windows / Linux / macOS

### Step 1: Open Terminal in the Project Directory
Navigate into the `DeepfakeDetection` folder:
```powershell
cd DeepfakeDetection
```

### Step 2: (Recommended) Create a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

The dependencies installed are strictly minimal:
- `opencv-python`
- `numpy`
- `pillow`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `tqdm`

---

## 5. Where to Put Your Dataset

Place your raw image files directly into the two designated raw subfolders:

1. **Authentic / Real Images:**
   ```text
   DeepfakeDetection/dataset/raw/real/
   ```
2. **Deepfake / Manipulated Images:**
   ```text
   DeepfakeDetection/dataset/raw/deepfake/
   ```

### Supported Image Formats:
- `.jpg` / `.jpeg`
- `.png`
- `.webp`

*(Case-insensitive: `.JPG`, `.PNG`, etc. are also recognized.)*

> **Important:** The pipeline never modifies, deletes, or renames files in `dataset/raw/`. It only reads them safely.

---

## 6. How to Run Phase 1

You can run the pipeline either interactively or through simple command-line arguments.

### Option A: Interactive Menu
Simply run:
```powershell
python main.py
```
This launches a friendly menu:
```text
Choose an option:
  1. Check Raw Dataset (Scan folders, list file counts)
  2. Detect Corrupted / Invalid Files
  3. Detect Duplicate Images (Data Leakage Check)
  4. Run Full Preprocessing Pipeline (Steps 1 to 7)
  5. Generate Statistics Reports & Distribution Chart
  6. Generate Sample Visualizations
  7. Generate Synthetic Demo Images (Quick Test)
  8. Exit
```

### Option B: Run Full Pipeline Directly (Recommended)
To run all 7 steps automatically:
```powershell
python main.py --run-all
```

### Option C: Inspect Dataset Without Processing
- Check file counts:
  ```powershell
  python main.py --check
  ```
- Check for corrupt/unreadable files:
  ```powershell
  python main.py --check-corrupted
  ```
- Check for duplicates:
  ```powershell
  python main.py --check-duplicates
  ```

### Option D: Quick Test with Synthetic Demo Data
If you don't have your dataset files ready yet, generate demo test images instantly:
```powershell
python main.py --generate-demo
python main.py --run-all
```

---

## 7. How the Train / Validation / Test Split Works

1. **Deduplication Check First:** Before splitting, every image is hashed using SHA-256 (file bytes and pixel content). Duplicate images are filtered into `outputs/statistics/duplicates_log.csv` so identical images never appear in multiple splits (preventing data leakage).
2. **Stratified Partition:** For both classes (`real` and `deepfake`), the images are split with fixed ratio:
   - **Training Set (70%):** Used in Phase 4 for model training.
   - **Validation Set (15%):** Used for hyperparameter tuning and model checkpointing.
   - **Testing Set (15%):** Used exclusively for unbiased benchmark evaluation.
3. **Reproducibility:** A fixed random seed (`42`) is used. Re-running the pipeline will always assign the exact same images to the exact same splits.

---

## 8. What Files Are Generated

After running the pipeline, the following files will be created:

### 1. Processed Images (`dataset/processed/`)
All images are converted to RGB, resized to 224×224, and saved as lossless PNGs:
- `dataset/processed/train/real/`
- `dataset/processed/train/deepfake/`
- `dataset/processed/val/real/`
- `dataset/processed/val/deepfake/`
- `dataset/processed/test/real/`
- `dataset/processed/test/deepfake/`

### 2. Statistical Reports (`outputs/statistics/`)
- `dataset_statistics.txt` — Formatted ASCII summary table for documentation and academic project viva.
- `dataset_statistics.json` — Structured metrics (raw counts, split totals, percentages).
- `class_distribution.png` — Publication-ready dual-panel chart:
  - Panel 1: Overall Real vs Deepfake donut chart
  - Panel 2: Grouped bar chart comparing counts across Train, Val, and Test splits.
- `duplicates_log.csv` — Log of all duplicate image files identified.
- `corrupted_files_log.csv` — Log of unreadable files with exact error descriptions.

### 3. Sample Visualizations (`outputs/samples/`)
- `raw_real_vs_deepfake_samples.png` — Visual comparison of raw Real and Deepfake samples.
- `processed_splits_samples.png` — Visual grid of processed 224×224 images across all splits.

---

## 9. Verification & Success Criteria

You can verify that Phase 1 was successful by checking:
1. `dataset/processed/` contains three split folders (`train`, `val`, `test`), each containing `real` and `deepfake` subfolders with `.png` files.
2. Opening any processed image confirms its resolution is exactly **224 × 224 pixels**.
3. `outputs/statistics/dataset_statistics.txt` and `outputs/statistics/class_distribution.png` exist and show the 70/15/15 ratio.
4. `outputs/samples/processed_splits_samples.png` displays clean, correctly formatted images.

---

## 10. Preview: What Will Be Implemented in Phase 2

In **Phase 2 (Frequency Domain & Fourier Analysis)**:
- We will apply **2D Discrete Fourier Transform (2D-FFT / DFT)** using `np.fft.fft2` and `np.fft.fftshift` on the processed 224×224 images.
- Extract magnitude and phase spectra.
- Calculate azimuthally averaged radial power spectrum to detect GAN / diffusion high-frequency checkerboard and synthesis artifacts.
- Prepare dual-domain feature representations for the Vision Transformer in Phase 3.
