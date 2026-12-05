import cv2
from pathlib import Path

model_path = "DeepfakeDetection/models/face_detection_yunet.onnx"
raw = cv2.imread("DeepfakeDetection/dataset/raw/real/ff_real_866_f0025.png")

for size in [30, 45, 60, 80, 120, 200]:
    # Scale face patch
    asp = raw.shape[0] / raw.shape[1]
    h = int(size * asp)
    scaled = cv2.resize(raw, (size, h))
    
    # Place on 500x500 neutral background
    canvas = cv2.resize(raw, (500, 500))
    canvas[50:50+h, 50:50+size] = scaled
    
    det = cv2.FaceDetectorYN_create(model_path, "", (canvas.shape[1], canvas.shape[0]), score_threshold=0.30)
    _, faces = det.detect(canvas)
    n = len(faces) if faces is not None else 0
    print(f"Size {size}x{h}: detected {n} faces")
    if faces is not None:
        for f in faces:
            print(f"  bbox: w={f[2]:.1f}, h={f[3]:.1f}, conf={f[-1]:.3f}")
