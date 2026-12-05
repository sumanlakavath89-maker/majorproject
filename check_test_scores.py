import sys
from pathlib import Path
sys.path.insert(0, 'DeepfakeDetection')
from inference.predictor import DeepfakePredictor

ckpt = Path('DeepfakeDetection/outputs/fusion/checkpoints/best_checkpoint.pt')
pred = DeepfakePredictor(ckpt)

p_real = Path('DeepfakeDetection/dataset/processed/test/real')
print("--- REAL TEST CROPS ---")
for f in sorted(p_real.glob('*.png')):
    if 'demo' in f.name: continue
    res = pred.predict_face_crop(f)
    print(f"{f.name}: {res['prediction']:<8} score={res['score']:.4f}")

p_df = Path('DeepfakeDetection/dataset/processed/test/deepfake')
print("\n--- DEEPFAKE TEST CROPS ---")
for f in sorted(p_df.glob('*.png')):
    if 'demo' in f.name: continue
    res = pred.predict_face_crop(f)
    print(f"{f.name}: {res['prediction']:<8} score={res['score']:.4f}")
