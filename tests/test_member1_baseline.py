from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member1_baseline import (
    compute_rmse,
    evaluate_baseline,
    load_processed_dataset,
    uniform_quantize,
)


class TestMember1Baseline(unittest.TestCase):
    def test_dataset_requirements(self) -> None:
        dataset = load_processed_dataset()
        categories = {cat for cat, _, _ in dataset}
        self.assertGreaterEqual(len(dataset), 20)
        self.assertGreaterEqual(len(categories), 4)
        for category, filename, img in dataset:
            self.assertEqual(img.ndim, 2, f"{category}/{filename} is not 2-D grayscale")
            self.assertEqual(img.dtype, np.uint8, f"{category}/{filename} is not uint8")
            self.assertLessEqual(max(img.shape), 512, f"{category}/{filename} exceeds 512 px")

    def test_uniform_quantize_levels_and_bounds(self) -> None:
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for k in range(1, 8):
            step = 256 // (2 ** k)
            indices, recon = uniform_quantize(ramp, k)
            self.assertEqual(recon.dtype, np.uint8)
            self.assertEqual(int(indices.min()), 0)
            self.assertEqual(int(indices.max()), (2 ** k) - 1)
            self.assertEqual(len(np.unique(recon)), 2 ** k)
            max_error = int(np.max(np.abs(ramp.astype(np.int32) - recon.astype(np.int32))))
            self.assertLessEqual(max_error, step // 2)

    def test_invalid_k_raises(self) -> None:
        img = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            uniform_quantize(img, 0)
        with self.assertRaises(ValueError):
            uniform_quantize(img, 8)

    def test_rmse_decreases_as_k_increases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = evaluate_baseline(results_dir=Path(tmp))
        rmses = [row["rmse"] for row in results["overall"]]
        crs = [row["cr"] for row in results["overall"]]
        self.assertEqual(len(rmses), 7)
        for i in range(len(rmses) - 1):
            self.assertGreater(rmses[i], rmses[i + 1])
            self.assertGreater(crs[i], crs[i + 1])

    def test_compute_rmse_exact(self) -> None:
        a = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        b = np.array([[12, 22], [28, 38]], dtype=np.uint8)
        self.assertAlmostEqual(compute_rmse(a, b), 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
