"""
=============================================================================
Phase 2: Test Suite for the fourier/ Package
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Tests are designed to be runnable WITHOUT requiring the real FaceForensics++
dataset.  All image inputs are generated synthetically inside the tests using
PIL so the suite is fully self-contained.

Run from the project root:
    python -m pytest tests/test_fourier.py -v
or
    python tests/test_fourier.py

Test groups
-----------
TestLoadImageAsGrayscale   – validate loading, error handling, normalisation.
TestComputeFFT             – verify FFT shape, DC component, symmetry.
TestLogMagnitude           – non-negativity, DC position.
TestPhaseSpectrum          – range check, shape.
TestRadialPowerSpectrum    – monotonically decreasing power expectation,
                             shape, error paths.
TestProcessSingleImage     – integration: end-to-end per-image processing.
TestFFTPipeline            – smoke test: run_fft_pipeline on temp directory.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Ensure project root is on sys.path when running directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fourier.fft_analysis import (
    FFTResult,
    compute_2d_fft,
    compute_log_magnitude_spectrum,
    compute_phase_spectrum,
    infer_class_label,
    load_image_as_grayscale,
    process_single_image,
)
from fourier.radial_spectrum import (
    RadialSpectrumResult,
    compute_mean_radial_spectrum,
    compute_radial_power_spectrum,
)


# ---------------------------------------------------------------------------
# Helpers: synthetic image factories
# ---------------------------------------------------------------------------

def _make_rgb_image(width: int = 224, height: int = 224, colour=(200, 100, 50)) -> Image.Image:
    """Create a solid-colour RGB PIL image."""
    return Image.new("RGB", (width, height), colour)


def _make_gradient_image(width: int = 224, height: int = 224) -> Image.Image:
    """Create a simple horizontal gradient RGB image."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
    arr[:, :, 1] = np.linspace(50, 200, width, dtype=np.uint8)
    arr[:, :, 2] = 128
    return Image.fromarray(arr, "RGB")


def _make_checkerboard_image(width: int = 224, height: int = 224, tile: int = 16) -> Image.Image:
    """Create a black/white checkerboard — strong high-frequency content."""
    arr = np.zeros((height, width), dtype=np.uint8)
    for r in range(height):
        for c in range(width):
            if (r // tile + c // tile) % 2 == 0:
                arr[r, c] = 255
    return Image.fromarray(arr, "L").convert("RGB")


def _save_temp_image(img: Image.Image, tmpdir: Path, name: str) -> Path:
    """Save a PIL image to tmpdir and return its path."""
    p = tmpdir / name
    img.save(p)
    return p


# ---------------------------------------------------------------------------
# Test: load_image_as_grayscale
# ---------------------------------------------------------------------------

class TestLoadImageAsGrayscale(unittest.TestCase):

    def setUp(self):
        self._td = tempfile.mkdtemp()
        self.tmpdir = Path(self._td)

    def test_valid_png_returns_array(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "valid.png")
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(err)
        self.assertIsNotNone(arr)
        self.assertEqual(arr.shape, (224, 224))
        self.assertEqual(arr.dtype, np.float64)

    def test_normalised_range(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "range_test.png")
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(err)
        self.assertGreaterEqual(arr.min(), 0.0)
        self.assertLessEqual(arr.max(), 1.0)

    def test_valid_jpeg_returns_array(self):
        img = _make_gradient_image()
        path = _save_temp_image(img, self.tmpdir, "valid.jpg")
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(err)
        self.assertIsNotNone(arr)

    def test_missing_file_returns_error(self):
        path = self.tmpdir / "nonexistent.png"
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(arr)
        self.assertIsNotNone(err)
        self.assertIn("not found", err.lower())

    def test_zero_byte_file_returns_error(self):
        path = self.tmpdir / "empty.png"
        path.write_bytes(b"")
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(arr)
        self.assertIsNotNone(err)

    def test_corrupt_file_returns_error(self):
        path = self.tmpdir / "corrupt.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\nGARBAGE_BYTES_THAT_ARE_NOT_VALID")
        arr, err = load_image_as_grayscale(path)
        self.assertIsNone(arr)
        self.assertIsNotNone(err)


# ---------------------------------------------------------------------------
# Test: compute_2d_fft
# ---------------------------------------------------------------------------

class TestComputeFFT(unittest.TestCase):

    def _uniform_array(self, val=0.5, size=224):
        return np.full((size, size), val, dtype=np.float64)

    def test_output_shape_matches_input(self):
        arr = np.random.rand(224, 224)
        fft = compute_2d_fft(arr)
        self.assertEqual(fft.shape, (224, 224))

    def test_output_is_complex(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        self.assertTrue(np.iscomplexobj(fft))

    def test_dc_component_is_at_centre(self):
        """For a uniform image the maximum magnitude must be at the centre."""
        arr = self._uniform_array(0.5, 64)
        fft = compute_2d_fft(arr)
        mag = np.abs(fft)
        cy, cx = 32, 32
        self.assertEqual(np.unravel_index(mag.argmax(), mag.shape), (cy, cx))

    def test_conjugate_symmetry(self):
        """Real-valued input → Hermitian symmetry in FFT output."""
        arr = np.random.rand(32, 32)
        fft = compute_2d_fft(arr)
        # fftshift then check one pair
        self.assertAlmostEqual(
            np.abs(fft[10, 10]) , np.abs(fft[-10, -10]), places=8
        )

    def test_non_square_image(self):
        arr = np.random.rand(128, 224)
        fft = compute_2d_fft(arr)
        self.assertEqual(fft.shape, (128, 224))


# ---------------------------------------------------------------------------
# Test: compute_log_magnitude_spectrum
# ---------------------------------------------------------------------------

class TestLogMagnitude(unittest.TestCase):

    def test_non_negative(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        log_mag = compute_log_magnitude_spectrum(fft)
        self.assertTrue(np.all(log_mag >= 0))

    def test_shape_preserved(self):
        arr = np.random.rand(224, 224)
        fft = compute_2d_fft(arr)
        log_mag = compute_log_magnitude_spectrum(fft)
        self.assertEqual(log_mag.shape, (224, 224))

    def test_zero_input_gives_zero(self):
        fft = np.zeros((16, 16), dtype=complex)
        log_mag = compute_log_magnitude_spectrum(fft)
        np.testing.assert_array_equal(log_mag, np.zeros((16, 16)))

    def test_dc_is_highest_for_uniform_image(self):
        arr = np.ones((64, 64), dtype=np.float64)
        fft = compute_2d_fft(arr)
        log_mag = compute_log_magnitude_spectrum(fft)
        cy, cx = 32, 32
        self.assertEqual(np.unravel_index(log_mag.argmax(), log_mag.shape), (cy, cx))


# ---------------------------------------------------------------------------
# Test: compute_phase_spectrum
# ---------------------------------------------------------------------------

class TestPhaseSpectrum(unittest.TestCase):

    def test_shape_preserved(self):
        arr = np.random.rand(224, 224)
        fft = compute_2d_fft(arr)
        phase = compute_phase_spectrum(fft)
        self.assertEqual(phase.shape, (224, 224))

    def test_values_in_minus_pi_to_pi(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        phase = compute_phase_spectrum(fft)
        self.assertTrue(np.all(phase >= -np.pi - 1e-10))
        self.assertTrue(np.all(phase <= np.pi + 1e-10))

    def test_dtype_is_float(self):
        arr = np.random.rand(32, 32)
        fft = compute_2d_fft(arr)
        phase = compute_phase_spectrum(fft)
        self.assertEqual(phase.dtype, np.float64)


# ---------------------------------------------------------------------------
# Test: compute_radial_power_spectrum
# ---------------------------------------------------------------------------

class TestRadialPowerSpectrum(unittest.TestCase):

    def test_output_has_correct_type(self):
        arr = np.random.rand(224, 224)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        self.assertIsInstance(rps, RadialSpectrumResult)

    def test_no_error_on_valid_input(self):
        arr = np.random.rand(224, 224)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        self.assertIsNone(rps.error)

    def test_num_bins_matches_default(self):
        h, w = 224, 224
        arr = np.random.rand(h, w)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        expected_bins = min(h, w) // 2
        self.assertEqual(rps.num_bins, expected_bins)

    def test_power_is_non_negative(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        self.assertTrue(np.all(rps.power >= 0))

    def test_log_power_is_non_negative(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        self.assertTrue(np.all(rps.log_power >= 0))

    def test_radii_are_ascending(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft)
        self.assertTrue(np.all(np.diff(rps.radii) >= 0))

    def test_error_on_1d_input(self):
        fft_1d = np.ones(224, dtype=complex)
        rps = compute_radial_power_spectrum(fft_1d)
        self.assertIsNotNone(rps.error)

    def test_custom_num_bins(self):
        arr = np.random.rand(64, 64)
        fft = compute_2d_fft(arr)
        rps = compute_radial_power_spectrum(fft, num_bins=10)
        self.assertEqual(rps.num_bins, 10)
        self.assertEqual(len(rps.radii), 10)

    def test_checkerboard_has_high_frequency_power(self):
        """Checkerboard image must show high-frequency energy."""
        # Make a checkerboard and a uniform image, compare high-freq bins
        td = Path(tempfile.mkdtemp())
        cb = _make_checkerboard_image(64, 64, tile=4)
        cb_arr = np.asarray(cb.convert("L"), dtype=np.float64) / 255.0
        fft_cb = compute_2d_fft(cb_arr)
        rps_cb = compute_radial_power_spectrum(fft_cb)

        uni = _make_rgb_image(64, 64, (128, 128, 128))
        uni_arr = np.asarray(uni.convert("L"), dtype=np.float64) / 255.0
        fft_uni = compute_2d_fft(uni_arr)
        rps_uni = compute_radial_power_spectrum(fft_uni)

        # Last quarter of bins = high spatial frequencies
        n = rps_cb.num_bins
        quarter = n // 4
        cb_hf = rps_cb.power[3 * quarter:].sum()
        uni_hf = rps_uni.power[3 * quarter:].sum()
        self.assertGreater(cb_hf, uni_hf,
                           "Checkerboard should have more high-freq power than uniform image")

    def test_mean_radial_spectrum(self):
        rps_list = []
        for _ in range(3):
            arr = np.random.rand(64, 64)
            fft = compute_2d_fft(arr)
            rps_list.append(compute_radial_power_spectrum(fft))
        mean = compute_mean_radial_spectrum(rps_list)
        self.assertIsNotNone(mean)
        self.assertEqual(len(mean), rps_list[0].num_bins)

    def test_mean_radial_spectrum_empty_list(self):
        result = compute_mean_radial_spectrum([])
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# Test: process_single_image (integration)
# ---------------------------------------------------------------------------

class TestProcessSingleImage(unittest.TestCase):

    def setUp(self):
        self._td = tempfile.mkdtemp()
        self.tmpdir = Path(self._td)

    def test_returns_fft_result(self):
        img = _make_gradient_image()
        path = _save_temp_image(img, self.tmpdir, "gradient.png")
        result = process_single_image(path, class_label="real")
        self.assertIsInstance(result, FFTResult)

    def test_no_error_on_valid_image(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "solid.png")
        result = process_single_image(path)
        self.assertIsNone(result.error)

    def test_correct_class_label_override(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "img.png")
        result = process_single_image(path, class_label="deepfake")
        self.assertEqual(result.class_label, "deepfake")

    def test_inferred_label_from_directory(self):
        real_dir = self.tmpdir / "real"
        real_dir.mkdir()
        img = _make_rgb_image()
        path = _save_temp_image(img, real_dir, "img.png")
        result = process_single_image(path)
        self.assertEqual(result.class_label, "real")

    def test_shapes_are_correct(self):
        img = _make_rgb_image(224, 224)
        path = _save_temp_image(img, self.tmpdir, "shape.png")
        result = process_single_image(path)
        self.assertEqual(result.grayscale_array.shape, (224, 224))
        self.assertEqual(result.fft_shifted.shape, (224, 224))
        self.assertEqual(result.log_magnitude.shape, (224, 224))
        self.assertEqual(result.phase.shape, (224, 224))

    def test_error_on_missing_file(self):
        result = process_single_image(self.tmpdir / "missing.png")
        self.assertIsNotNone(result.error)

    def test_log_magnitude_is_non_negative(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "nonneg.png")
        result = process_single_image(path)
        self.assertTrue(np.all(result.log_magnitude >= 0))

    def test_phase_in_valid_range(self):
        img = _make_rgb_image()
        path = _save_temp_image(img, self.tmpdir, "phase.png")
        result = process_single_image(path)
        self.assertTrue(np.all(result.phase >= -np.pi - 1e-10))
        self.assertTrue(np.all(result.phase <= np.pi + 1e-10))


# ---------------------------------------------------------------------------
# Test: infer_class_label
# ---------------------------------------------------------------------------

class TestInferClassLabel(unittest.TestCase):

    def test_real_directory(self):
        p = Path("/some/project/dataset/processed/train/real/img.png")
        self.assertEqual(infer_class_label(p), "real")

    def test_deepfake_directory(self):
        p = Path("/some/project/dataset/processed/train/deepfake/img.png")
        self.assertEqual(infer_class_label(p), "deepfake")

    def test_unknown_directory(self):
        p = Path("/some/random/folder/img.png")
        self.assertEqual(infer_class_label(p), "unknown")


# ---------------------------------------------------------------------------
# Test: fft_pipeline smoke test
# ---------------------------------------------------------------------------

class TestFFTPipeline(unittest.TestCase):
    """
    Smoke test: create a temporary processed directory with synthetic images
    and run the full pipeline.  We only check that it completes without raising
    an exception and creates the expected output files.
    """

    def setUp(self):
        import os
        self._td_proc = tempfile.mkdtemp()
        self._td_out = tempfile.mkdtemp()
        self.proc_dir = Path(self._td_proc)
        self.out_dir = Path(self._td_out)

        # Create processed/{train}/{real,deepfake}/ directories with 2 images each
        for split in ("train",):
            for cls, colour in (("real", (180, 200, 220)), ("deepfake", (220, 180, 180))):
                d = self.proc_dir / split / cls
                d.mkdir(parents=True)
                for i in range(2):
                    img = _make_gradient_image() if i == 0 else _make_rgb_image(colour=colour)
                    img.save(d / f"img_{i:02d}.png")

    def test_pipeline_runs_without_exception(self):
        from fourier.fft_pipeline import run_fft_pipeline
        summary = run_fft_pipeline(
            processed_dir=self.proc_dir,
            output_dir=self.out_dir,
            max_per_class=2,
            save_npy=True,
            splits=("train",),
            verbose=False,
        )
        self.assertIsInstance(summary, dict)
        self.assertIn("processed", summary)
        self.assertIn("errors", summary)

    def test_pipeline_processes_correct_counts(self):
        from fourier.fft_pipeline import run_fft_pipeline
        summary = run_fft_pipeline(
            processed_dir=self.proc_dir,
            output_dir=self.out_dir,
            max_per_class=2,
            save_npy=False,
            splits=("train",),
            verbose=False,
        )
        self.assertEqual(summary["processed"]["real"], 2)
        self.assertEqual(summary["processed"]["deepfake"], 2)
        self.assertEqual(summary["errors"]["real"], 0)
        self.assertEqual(summary["errors"]["deepfake"], 0)

    def test_pipeline_creates_comparison_figure(self):
        from fourier.fft_pipeline import run_fft_pipeline
        run_fft_pipeline(
            processed_dir=self.proc_dir,
            output_dir=self.out_dir,
            max_per_class=2,
            save_npy=False,
            splits=("train",),
            verbose=False,
        )
        self.assertTrue((self.out_dir / "class_comparison.png").exists())

    def test_pipeline_creates_json_summary(self):
        from fourier.fft_pipeline import run_fft_pipeline
        run_fft_pipeline(
            processed_dir=self.proc_dir,
            output_dir=self.out_dir,
            max_per_class=2,
            save_npy=False,
            splits=("train",),
            verbose=False,
        )
        self.assertTrue((self.out_dir / "fft_pipeline_summary.json").exists())

    def test_npy_feature_files_saved(self):
        from fourier.fft_pipeline import run_fft_pipeline
        run_fft_pipeline(
            processed_dir=self.proc_dir,
            output_dir=self.out_dir,
            max_per_class=2,
            save_npy=True,
            splits=("train",),
            verbose=False,
        )
        real_npy = list((self.out_dir / "features" / "real").glob("*_logmag.npy"))
        fake_npy = list((self.out_dir / "features" / "deepfake").glob("*_logmag.npy"))
        self.assertGreater(len(real_npy), 0)
        self.assertGreater(len(fake_npy), 0)


# ---------------------------------------------------------------------------
# Entry point for direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  PHASE 2 — FFT MODULE TEST SUITE")
    print("=" * 70)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestLoadImageAsGrayscale,
        TestComputeFFT,
        TestLogMagnitude,
        TestPhaseSpectrum,
        TestRadialPowerSpectrum,
        TestProcessSingleImage,
        TestInferClassLabel,
        TestFFTPipeline,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
