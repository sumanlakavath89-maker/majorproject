"""
=============================================================================
Group Photo Sample Generator for Deepfake Detection Verification
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
=============================================================================

Generates 5 realistic multi-person test scenes from the test split:
1. group_01_all_real.png: 2 authentic test subjects (866_f0025 + 878_f0509) -> Both REAL (Green).
2. group_02_all_deepfake.png: 2 deepfake test subjects (866_878_f0155 + 878_866_f0036) -> Both DEEPFAKE (Red).
3. group_03_mixed_authentic_and_fake.png: 3 subjects (Real + Deepfake + Real) -> Green, Red, Green.
4. group_04_edge_cases_small_and_blurred.png: 3 subjects testing clean, blurred (<50 blur var), and small (<32px) diagnostics.
5. group_05_no_faces.png: Architectural/landscape background with 0 human faces.
"""

from pathlib import Path
import cv2
import numpy as np

RAW_REAL_DIR = Path("DeepfakeDetection/dataset/raw/real")
RAW_DF_DIR = Path("DeepfakeDetection/dataset/raw/deepfake")
OUTPUT_DIR = Path("DeepfakeDetection/dataset/group_samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_samples():
    print("Generating verified test group photos from test split...")

    # Load authentic raw frames
    r866_f0025 = cv2.imread(str(RAW_REAL_DIR / "ff_real_866_f0025.png"))
    r878_f0509 = cv2.imread(str(RAW_REAL_DIR / "ff_real_878_f0509.png"))
    r866_f0286 = cv2.imread(str(RAW_REAL_DIR / "ff_real_866_f0286.png"))
    r878_f0604 = cv2.imread(str(RAW_REAL_DIR / "ff_real_878_f0604.png"))

    # Load manipulated raw frames
    d866_878_f0155 = cv2.imread(str(RAW_DF_DIR / "ff_df_866_878_f0155.png"))
    d878_866_f0036 = cv2.imread(str(RAW_DF_DIR / "ff_df_878_866_f0036.png"))

    target_h = 500

    def resize_h(img, h=target_h):
        asp = img.shape[1] / img.shape[0]
        return cv2.resize(img, (int(h * asp), h), interpolation=cv2.INTER_LANCZOS4)

    # 1. Group 01: All Real (2 genuine subjects)
    g1_p1 = resize_h(r866_f0025)
    g1_p2 = resize_h(r878_f0509)
    g1 = np.hstack([g1_p1, g1_p2])
    g1_path = OUTPUT_DIR / "group_01_all_real.png"
    cv2.imwrite(str(g1_path), g1)
    print(f"  [Created] {g1_path.name}: {g1.shape} (2 Authentic Subjects: 866_f0025 + 878_f0509)")

    # 2. Group 02: All Deepfake (2 manipulated subjects)
    g2_p1 = resize_h(d866_878_f0155)
    g2_p2 = resize_h(d878_866_f0036)
    g2 = np.hstack([g2_p1, g2_p2])
    g2_path = OUTPUT_DIR / "group_02_all_deepfake.png"
    cv2.imwrite(str(g2_path), g2)
    print(f"  [Created] {g2_path.name}: {g2.shape} (2 Manipulated Subjects: 866_878 + 878_866)")

    # 3. Group 03: Mixed Group (Real + Deepfake + Real)
    g3_p1 = resize_h(r866_f0025)     # Real (score ~0.46)
    g3_p2 = resize_h(d878_866_f0036) # Deepfake (score ~0.86)
    g3_p3 = resize_h(r878_f0509)     # Real (score ~0.44)
    g3 = np.hstack([g3_p1, g3_p2, g3_p3])
    g3_path = OUTPUT_DIR / "group_03_mixed_authentic_and_fake.png"
    cv2.imwrite(str(g3_path), g3)
    print(f"  [Created] {g3_path.name}: {g3.shape} (3 Subjects: Real, Deepfake, Real)")

    # 4. Group 04: Edge cases (Clean Real, Blurred Face, Small Distant Face)
    g4_p1 = resize_h(r866_f0286)  # Clean face

    # Blurred face: moderate blur to yield Laplacian variance ~30-40 (threshold 50.0)
    g4_p2_base = resize_h(r878_f0604)
    g4_p2_blurred = cv2.GaussianBlur(g4_p2_base, (9, 9), 2.8)

    # Small distant face: scaled down so the face bounding box is ~28-30 px wide
    # In standard 361x500 image, face is ~240px wide. Scaling down whole subject to width 45px makes face ~30px.
    small_w = 46
    small_h = int(small_w * (r866_f0025.shape[0] / r866_f0025.shape[1]))
    p3_small = cv2.resize(r866_f0025, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Place small subject inside a 361x500 background canvas (simulating a group scene with a distant subject)
    p3_panel = np.full((target_h, g4_p1.shape[1], 3), 45, dtype=np.uint8)
    # Add subtle background texture
    for row in range(target_h):
        p3_panel[row, :, :] = int(35 + (row / target_h) * 30)
    # Place small subject standing in the background
    y_off = 140
    x_off = int((p3_panel.shape[1] - small_w) / 2)
    p3_panel[y_off:y_off + small_h, x_off:x_off + small_w] = p3_small

    g4 = np.hstack([g4_p1, g4_p2_blurred, p3_panel])
    g4_path = OUTPUT_DIR / "group_04_edge_cases_small_and_blurred.png"
    cv2.imwrite(str(g4_path), g4)
    print(f"  [Created] {g4_path.name}: {g4.shape} (3 Subjects: Clean Real, Blurred, Small Distant Face)")

    # 5. Group 05: No Faces (Natural scenic background)
    g5 = np.zeros((500, 800, 3), dtype=np.uint8)
    for y in range(500):
        c = int(40 + (y / 500) * 80)
        g5[y, :, 0] = c
        g5[y, :, 1] = int(c * 1.1)
        g5[y, :, 2] = int(c * 1.3)
    for x in range(0, 800, 60):
        cv2.line(g5, (x, 0), (x, 500), (90, 100, 110), 2)
    for y in range(0, 500, 60):
        cv2.line(g5, (0, y), (800, y), (90, 100, 110), 2)
    cv2.putText(g5, "Architectural Scene (Zero Human Faces)", (160, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 230), 2, cv2.LINE_AA)
    g5_path = OUTPUT_DIR / "group_05_no_faces.png"
    cv2.imwrite(str(g5_path), g5)
    print(f"  [Created] {g5_path.name}: {g5.shape} (0 Human Faces)")

    print("[SUCCESS] All 5 group test samples regenerated.")


if __name__ == "__main__":
    build_samples()
