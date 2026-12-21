# Deepfake Image and Video Detection Using Fourier Transform and Vision Transformer

**B.Tech ECE Major Project — Digital Image Processing & Deep Learning**  
**Phases 1, 2, and 3: Fully Implemented & Tested**

---

## 1. Project Overview

Digital facial manipulation and generative deepfake synthesis have become pervasive security and forensic challenges. This project investigates a multimodal detection framework combining:
1. **Frequency-Domain Analysis:** 2D Fast Fourier Transform (2D-FFT) to expose high-frequency synthesis artifacts, spectral roll-off anomalies, and upsampling grid patterns.
2. **Spatial-Domain Vision Transformers:** Pretrained ViT-Base/16 to capture long-range self-attention dependencies, spatial patch coherence, and high-level structural facial anomalies.

### Multi-Phase Roadmap
- **Phase 1 (Completed):** Dataset curation, corruption filtering, cryptographic deduplication, 224x224 RGB Lanczos preprocessing, and 70/15/15 stratified splitting.
- **Phase 2 (Completed):** Fourier Transform (2D-FFT / DFT) frequency spectrum extraction (log-magnitude, phase spectrum, azimuthally averaged radial power spectrum).
- **Phase 3 (Current):** Vision Transformer (ViT-Base/16) spatial feature extraction (CLS token, 196 patch tokens, 14x14 spatial grid) with cross-modal identity mapping to FFT features.
- **Phase 4 (Next):** Multimodal feature fusion (FFT frequency features + ViT spatial embeddings) and classifier training / evaluation.
- **Phase 5 (Final):** Video frame inference, temporal smoothing, and user interface.

> **Important Scientific Scope:** Phase 1, Phase 2, and Phase 3 do NOT make REAL vs DEEPFAKE classification claims or report accuracy metrics. They build the data foundation and feature representations required for Phase 4 fusion and classification.

---

## 2. Directory Structure

```text
DeepfakeDetection/
├── dataset/
│   ├── raw/                           <-- Original user images (untouched)
│   │   ├── real/                      <-- Authentic face images
│   │   └── deepfake/                  <-- Manipulated/deepfake images
│   └── processed/                     <-- Generated 224x224 RGB PNGs
│       ├── train/ {real, deepfake}/   <-- 70% stratified split
│       ├── val/   {real, deepfake}/   <-- 15% stratified split
│       └── test/  {real, deepfake}/   <-- 15% stratified split
│
├── preprocessing/                     <-- Phase 1: Data validation, split & audit
│   ├── __init__.py
│   ├── preprocess_images.py
│   ├── split_dataset.py
│   └── dataset_statistics.py
│
├── fourier/                           <-- Phase 2: FFT frequency analysis
│   ├── __init__.py
│   ├── fft_analysis.py               <-- 2D-FFT, log-magnitude & phase spectra
│   ├── radial_spectrum.py            <-- Azimuthally-averaged radial power spectrum
│   ├── fft_visualization.py          <-- Diagnostic 4-panel spectrum figures
│   └── fft_pipeline.py               <-- High-level batch FFT runner & .npy export
│
├── vit/                               <-- Phase 3: Vision Transformer feature extraction
│   ├── __init__.py                    <-- Package exports & architecture constants
│   ├── vit_extractor.py              <-- ViT-Base/16 model, transforms, patch & CLS extraction
│   ├── vit_storage.py                <-- .npz persistence & cross-modal identity index
│   ├── vit_visualization.py          <-- 14x14 spatial activation heatmaps & norm boxplots
│   └── vit_pipeline.py               <-- High-level batch ViT runner & mapping generator
│
├── outputs/
│   ├── statistics/                    <-- Phase 1 audit logs & distribution charts
│   ├── samples/                       <-- Phase 1 sample inspection grids
│   ├── fourier/                       <-- Phase 2 FFT outputs (.npy features, figures, summary)
│   │   ├── features/ {real, deepfake}/ <-- {stem}_logmag.npy, {stem}_rps.npy
│   │   ├── figures/  {real, deepfake}/ <-- 4-panel frequency comparison figures
│   │   ├── spectra/  {real, deepfake}/ <-- 1D radial power spectrum plots
│   │   ├── class_comparison.png       <-- Average spectra comparison
│   │   └── fft_pipeline_summary.json  <-- Execution summary & demo flag
│   └── vit/                           <-- Phase 3 ViT outputs (.npz embeddings, maps, summary)
│       ├── features/ {real, deepfake}/ <-- {stem}_vit.npz, aggregated class archives
│       ├── figures/  {real, deepfake}/ <-- 14x14 spatial activation heatmap previews
│       ├── class_embedding_comparison.png <-- L2 embedding norm boxplot
│       ├── feature_mapping_index.json <-- 1-to-1 mapping linking FFT to ViT features
│       └── vit_pipeline_summary.json  <-- Execution summary & demo flag
│
├── tests/
│   ├── test_fourier.py                <-- 45 unit & integration tests for FFT
│   └── test_vit.py                    <-- 18 unit & integration tests for ViT
├── requirements.txt                   <-- Project dependencies
├── README.md                          <-- Project documentation
└── main.py                            <-- Unified CLI & interactive menu
```

---

## 3. Installation & Setup

### Prerequisites
- Python 3.10+ (Tested and verified on Python 3.14.6 64-bit on Windows 11)
- CPU execution supported; CUDA GPU used automatically if available.

### Installation
```powershell
# Navigate into the project folder
cd DeepfakeDetection

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `torch>=2.0.0`, `torchvision>=0.15.0`: ViT architecture and pretrained weights
- `scipy>=1.10.0`: Signal processing and radial spectrum integration
- `numpy>=1.24.0`, `pillow>=10.0.0`, `opencv-python>=4.8.0`: Image loading and numerical processing
- `matplotlib>=3.7.0`: Diagnostic visual figures and publication plots
- `pandas>=2.0.0`, `scikit-learn>=1.3.0`, `tqdm>=4.66.0`: Dataset analytics and utilities
- `pytest>=8.0.0`: Automated test execution

---

## 4. Phase 3: Vision Transformer (ViT) Architecture Details

### Model Specification
- **Base Architecture:** Vision Transformer Base with 16x16 patch resolution (`vit_b_16`).
- **Input Dimensions:** 3 x 224 x 224 RGB tensor.
- **Normalization:** ImageNet standard (Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]`).
- **Patch Sequence:** Image is split into a 14x14 grid of 196 non-overlapping 16x16 patches.
- **Token Embeddings:**
  - 1 x `[CLS]` token (768-d global representation).
  - 196 x spatial patch tokens (each 768-d, total sequence length 197).
- **Transformer Encoder:** 12 Multi-Head Self-Attention (MSA) encoder blocks with LayerNorm.
- **Execution Mode:** Locked in `eval()` mode with `requires_grad=False` to guarantee deterministic, reproducible inference without backpropagation overhead.

### Extracted Representations
Rather than discarding spatial information into a binary scalar prediction, Phase 3 extracts:
1. **`cls_token`:** Shape `(768,)` float32 — global contextual embedding.
2. **`patch_tokens`:** Shape `(196, 768)` float32 — local patch representation sequence.
3. **`spatial_grid`:** Shape `(14, 14, 768)` float32 — 2D spatial arrangement of patch tokens for spatial fusion and heatmapping.
4. **`mean_patch_token`:** Shape `(768,)` float32 — spatial average of patch representations.

---

## 5. Storage Format & Cross-Modal Mapping (FFT <-> ViT)

To enable seamless multimodal fusion in Phase 4, features are stored using stem-based image identity:

### Per-Image ViT Storage (`outputs/vit/features/{class}/{stem}_vit.npz`)
A compressed NumPy archive containing:
- `cls_token`: `(768,)` array
- `patch_tokens`: `(196, 768)` array
- `spatial_grid`: `(14, 14, 768)` array
- `mean_patch_token`: `(768,)` array
- `stem`, `class_label`, `image_path`, `device_used`

### Aggregated Archives
For high-throughput mini-batch training in Phase 4:
- `outputs/vit/features/real_embeddings.npz`
- `outputs/vit/features/deepfake_embeddings.npz`
- `outputs/vit/features/all_embeddings.npz`

### Cross-Modal Mapping Index (`outputs/vit/feature_mapping_index.json`)
Maintains a 1-to-1 alignment between Phase 2 FFT features and Phase 3 ViT features by image `stem`:
```json
{
  "stem": "demo_real_01",
  "split": "train",
  "class_label": "real",
  "image_path": "dataset/processed/train/real/demo_real_01.png",
  "fft_features": {
    "logmag_path": "outputs/fourier/features/real/demo_real_01_logmag.npy",
    "rps_path": "outputs/fourier/features/real/demo_real_01_rps.npy",
    "exists": true
  },
  "vit_features": {
    "npz_path": "outputs/vit/features/real/demo_real_01_vit.npz",
    "exists": true
  },
  "fusion_ready": true
}
```

---

## 6. How to Run the Project

### Interactive Console Menu
```powershell
python main.py
```
Menu options:
- **1-7:** Phase 1 preprocessing, deduplication, dataset checks, and demo data generator.
- **8:** Phase 2 FFT Frequency-Domain Analysis.
- **9:** Phase 3 Vision Transformer Feature Extraction.
- **10:** Phase 4 Multimodal Fusion Classifier Training.
- **11:** Phase 4 Evaluate Fusion on Held-Out Test Set.
- **12:** Phase 5 Single-Image Deepfake Inference.
- **13:** Phase 5 Video Deepfake Inference (Uniform Face Sampling).
- **14:** Phase 5 Launch Local Interactive Web Demonstration.
- **15:** Exit.

### Command-Line Execution
- **Run Phase 1 (Preprocessing):**
  ```powershell
  python main.py --run-all
  ```
- **Run Phase 2 (FFT Analysis):**
  ```powershell
  python main.py --fft
  ```
- **Run Phase 3 (ViT Feature Extraction):**
  ```powershell
  python main.py --vit
  ```
- **Run Phase 4 (Multimodal Fusion Classifier Training):**
  ```powershell
  python main.py --train-fusion
  ```
- **Run Phase 4 (Evaluation on Held-Out Test Set):**
  ```powershell
  python main.py --eval-fusion
  ```
- **Run Phase 5 (End-to-End Image Inference):**
  ```powershell
  python main.py --infer-image dataset/processed/test/deepfake/ff_df_866_878_f0025.png
  ```
- **Run Phase 5 (End-to-End Video Inference):**
  ```powershell
  python main.py --infer-video dataset/source/manipulated_sequences/Deepfakes/c23/videos/866_878.mp4 --infer-frames 12
  ```
- **Run Phase 5 (Launch Local Web Demonstration Server):**
  ```powershell
  python main.py --demo --demo-port 8080
  ```

---

## 7. Testing & Verification

The project includes 93 comprehensive unit and integration tests covering all modules:
```powershell
# Run all tests (93 tests)
python -m pytest -v

# Run Phase 2 Fourier tests only (45 tests)
python -m pytest tests/test_fourier.py -v

# Run Phase 3 ViT tests only (18 tests)
python -m pytest tests/test_vit.py -v

# Run Phase 4 Multimodal Fusion tests only (13 tests)
python -m pytest tests/test_fusion.py -v

# Run Phase 5 End-to-End Inference & Web Demo tests only (17 tests)
python -m pytest tests/test_inference.py -v
```

### Phase 5 Test Suite Coverage (`tests/test_inference.py`)
1. `TestFeatureDimensionsAndOrder`: Exact 926-d feature vector concatenation verifying FFT (indices 0..157) and ViT CLS (indices 158..925).
2. `TestFaceCropPreprocessing`: Confirms 25% margin padding, square aspect ratio crop, and Lanczos resize to $224 \times 224 \times 3$.
3. `TestCheckpointAndScalerCompatibility`: Validates loading `best_checkpoint.pt` and `scaler.pkl` matching the 926-d architecture.
4. `TestImageInference`: Verifies real and synthetic image inference returning valid `REAL`/`DEEPFAKE` verdicts and bounding boxes.
5. `TestVideoInference`: Tests uniform temporal frame sampling, per-frame anomaly scoring, and aggregation voting.
6. `TestErrorHandling`: Graceful fallback to `NO_FACE_DETECTED` and safe error reporting (`ERROR`) without system crashing on invalid inputs.
7. `TestWebDemoEndpoints`: Tests HTTP root GET (`/`), API status (`/api/status`), sample media streaming (`/api/sample-media`), and real image/video inference via `POST /api/predict`.

---

## 8. Scientific Scope & Prototype Limitations

1. **Research Prototype Scope:** The model is a proof-of-concept research prototype trained on 20 FaceForensics++ c23 H.264 source video sequences (160 face crops).
2. **Uncalibrated Model Activations:** The sigmoid anomaly scores represent uncalibrated relative neural network activations for ranking candidates, not absolute Bayesian posterior probabilities.
3. **Cross-Compression Specificity:** Under heavy H.264 c23 compression artifacts, high-frequency spectral patterns may increase false alarm rates on real frames while maintaining 100% sensitivity on deepfakes.
4. **Standalone Web Server:** The Phase 5 web laboratory runs using Python's native `ThreadingHTTPServer` with zero external Node.js/npm dependencies on `http://127.0.0.1:8080/`.


---

## 9. Installation & Environment Reproducibility

**Verified Environment:** `Python 3.14.6` (Windows 11, CPU)

```powershell
# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Exact reproducible environment (recommended for saved StandardScaler pickles)
pip install -r requirements-lock.txt

# Or flexible minimum versions (includes imageio-ffmpeg for H.264 evaluation)
pip install -r requirements.txt
```

### Inference Modes & Group-Photo Low-Resolution Abstention (Stages 10–37.7)
- **Default (`legacy`):** `python main.py --web-demo` (`best_checkpoint.pt` + `feature_scaler.pkl`).
- **Experimental 5-Fold LOPO Ensemble (`mild_70_30`):** `python main.py --web-demo --model-mode mild_70_30 --port 8081`.
- **Group-Photo Detection:** Native-resolution YuNet primary (`0.60`) + secondary (`0.50`) + IoU NMS (`0.35`) + empty-only fallback (`0.45`). Detected faces with padded crop `< 20px` (`MIN_FACE_DIM = 20`) emit explicit `ABSTAIN_LOW_RES` records (`INSUFFICIENT_EVIDENCE` when all faces abstain) rather than being classified.
