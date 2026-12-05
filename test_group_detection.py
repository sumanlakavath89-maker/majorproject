"""
=============================================================================
Verification Test Suite: Multi-Face Group Photo Deepfake Detection
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
=============================================================================

Executes comprehensive evaluation of GroupPhotoDeepfakeDetector on:
1. group_01_all_real.png: 2 authentic subjects.
2. group_02_all_deepfake.png: 2 deepfake subjects.
3. group_03_mixed_authentic_and_fake.png: 3 subjects (Real + Deepfake + Real).
4. group_04_edge_cases_small_and_blurred.png: 3 subjects (Clean + Blur + Res).
5. group_05_no_faces.png: 0 human faces negative test.
"""

from pathlib import Path
import json
import cv2
import numpy as np

from inference.predictor import DeepfakePredictor
from inference.group_inference import GroupPhotoDeepfakeDetector

CHECKPOINT_PATH = Path("DeepfakeDetection/outputs/fusion/checkpoints/best_checkpoint.pt")
SAMPLES_DIR = Path("DeepfakeDetection/dataset/group_samples")
OUTPUT_DIR = Path("DeepfakeDetection/outputs/group_detection")
ANNOTATED_DIR = OUTPUT_DIR / "annotated"
METRICS_DIR = OUTPUT_DIR / "metrics"

ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def run_tests():
    print("=" * 80)
    print("STARTING MULTI-FACE GROUP PHOTO DEEPFAKE DETECTION VERIFICATION SUITE")
    print("=" * 80)
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Samples:    {SAMPLES_DIR}")
    print(f"Outputs:    {OUTPUT_DIR}\n")

    predictor = DeepfakePredictor(checkpoint_path=CHECKPOINT_PATH, threshold=0.50)
    detector = GroupPhotoDeepfakeDetector(
        predictor=predictor,
        min_face_confidence=0.50,
        margin_ratio=0.25,
        min_face_size=32,
        blur_threshold=50.0,
    )

    test_files = [
        ("group_01_all_real.png", "All-Real Group (2 Authentic Subjects)"),
        ("group_02_all_deepfake.png", "All-Deepfake Group (2 Manipulated Subjects)"),
        ("group_03_mixed_authentic_and_fake.png", "Mixed Group (1 Real, 1 Deepfake, 1 Real)"),
        ("group_04_edge_cases_small_and_blurred.png", "Edge Cases (Clean Real, Blurred Face, Low-Res Face)"),
        ("group_05_no_faces.png", "Negative Test (Zero Human Faces Landscape)"),
    ]

    all_results = {}

    for fname, desc in test_files:
        img_path = SAMPLES_DIR / fname
        out_annotated = ANNOTATED_DIR / f"annotated_{fname}"
        out_json = METRICS_DIR / f"results_{Path(fname).stem}.json"

        print("-" * 80)
        print(f"TEST: {fname} -> {desc}")
        print("-" * 80)

        result = detector.detect_group(
            image_input=img_path,
            annotate=True,
            output_annotated_path=out_annotated,
        )

        # Save individual JSON
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

        all_results[fname] = result

        print(f"  Status:           {result['status']}")
        print(f"  Total Faces:      {result['total_faces']}")
        print(f"  Authentic (Real): {result['real_count']} [GREEN]")
        print(f"  Manipulated (DF): {result['deepfake_count']} [RED]")
        print(f"  Group Verdict:    {result['group_verdict']}")
        print(f"  Summary:          {result.get('group_status_description', '')}")

        if result.get("faces"):
            print("  Faces Detail:")
            for f in result["faces"]:
                fid = f["face_id"]
                box = f["box"]
                verdict = f["verdict"]
                score = f["score"]
                blur = f["laplacian_blur_var"]
                warns = f["warnings"]
                w_str = f" | Warnings: {warns}" if warns else ""
                print(f"    - Face #{fid}: {verdict:<8} (score={score:.4f}, blur_var={blur:.1f}, box={box}){w_str}")

        if result.get("annotated_saved_to"):
            print(f"  Annotated Image:  {result['annotated_saved_to']}")
        print()

    # Save summary of all results
    summary_path = METRICS_DIR / "group_detection_test_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
    print("=" * 80)
    print(f"[COMPLETED] Verification suite finished. Results saved to {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
