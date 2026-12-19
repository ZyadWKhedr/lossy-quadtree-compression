from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member5_integration import SETTINGS, decode_image, encode_image


class TestMember5Integration(unittest.TestCase):
    def test_lossless_roundtrip_threshold_zero_arbitrary_size(self) -> None:
        rng = np.random.default_rng(123)
        img = rng.integers(0, 256, size=(75, 130), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lossless.qtc"
            bits_written = encode_image(img, path, 0)
            self.assertEqual(bits_written, path.stat().st_size * 8)
            decoded = decode_image(path)
            self.assertEqual(decoded.shape, img.shape)
            self.assertEqual(decoded.dtype, np.uint8)
            np.testing.assert_array_equal(decoded, img)

    def test_all_required_settings_max_error_bound(self) -> None:
        # Smooth + sharp edge synthetic image of non-64-multiple size
        img = np.zeros((90, 110), dtype=np.uint8)
        img[:45, :55] = 40
        img[:45, 55:] = 200
        img[45:, :] = np.linspace(10, 240, 110, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            sizes = []
            for setting in SETTINGS:
                path = Path(tmp) / f"img_t{setting}.qtc"
                encode_image(img, path, setting)
                decoded = decode_image(path)
                self.assertEqual(decoded.shape, img.shape)
                max_err = int(np.max(np.abs(img.astype(np.int32) - decoded.astype(np.int32))))
                self.assertLessEqual(max_err, setting)
                sizes.append(path.stat().st_size)

            # Higher threshold produces <= file size on this image
            for i in range(len(sizes) - 1):
                self.assertGreaterEqual(sizes[i], sizes[i + 1])

    def test_flat_image_high_compression(self) -> None:
        img = np.full((128, 128), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat.qtc"
            encode_image(img, path, 8)
            decoded = decode_image(path)
            np.testing.assert_array_equal(decoded, img)
            # 72-bit header + 4 tiles * 9 bits = 108 bits -> padded to 112 bits (14 bytes)
            self.assertEqual(path.stat().st_size, 14)

    def test_invalid_inputs_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.qtc"
            with self.assertRaises(ValueError):
                encode_image(np.zeros((10, 10, 3), dtype=np.uint8), path, 8)
            with self.assertRaises(ValueError):
                encode_image(np.zeros((10, 10), dtype=np.float32), path, 8)
            with self.assertRaises(ValueError):
                encode_image(np.zeros((10, 10), dtype=np.uint8), path, 300)


if __name__ == "__main__":
    unittest.main()
