from pathlib import Path
import sys
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member3_encoder import encode_block, pad_image


class TestMember3Encoder(unittest.TestCase):
    def test_pad_image_non_multiple_edge_replication(self) -> None:
        img = np.arange(100 * 150, dtype=np.int32).reshape(100, 150) % 256
        img = img.astype(np.uint8)
        padded = pad_image(img, 64)
        self.assertEqual(padded.shape, (128, 192))
        self.assertEqual(padded.dtype, np.uint8)
        np.testing.assert_array_equal(padded[:100, :150], img)
        # Bottom rows repeat row 99; right columns repeat col 149.
        np.testing.assert_array_equal(padded[100:, :150], np.repeat(img[99:100, :], 28, axis=0))
        np.testing.assert_array_equal(padded[:100, 150:], np.repeat(img[:, 149:150], 42, axis=1))
        self.assertTrue(np.all(padded[100:, 150:] == img[99, 149]))

    def test_pad_image_already_aligned(self) -> None:
        img = (np.arange(64 * 128, dtype=np.int32).reshape(64, 128) % 256).astype(np.uint8)
        padded = pad_image(img, 64)
        self.assertEqual(padded.shape, (64, 128))
        np.testing.assert_array_equal(padded, img)

    def test_official_pdf_example(self) -> None:
        block = np.array(
            [
                [50, 50, 52, 51],
                [50, 51, 200, 10],
                [90, 90, 92, 91],
                [91, 90, 90, 92],
            ],
            dtype=np.uint8,
        )
        bits = encode_block(block, 5)
        expected = "1000110010100110100001100111100100000001010001011010001011011"
        self.assertEqual(len(bits), 61)
        self.assertEqual(bits, expected)

    def test_single_pixel_block_has_no_flag_bit(self) -> None:
        block = np.array([[173]], dtype=np.uint8)
        bits = encode_block(block, 0)
        self.assertEqual(len(bits), 8)
        self.assertEqual(bits, "10101101")

    def test_half_up_rounding_convention(self) -> None:
        # Mean 0.5 -> half-up gives 1 (banker's round() would give 0)
        block_05 = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        self.assertEqual(encode_block(block_05, 5), "0" + "00000001")

        # Mean 2.5 -> half-up gives 3 (banker's round() would give 2)
        block_25 = np.array([[2, 3], [2, 3]], dtype=np.uint8)
        self.assertEqual(encode_block(block_25, 5), "0" + "00000011")

        # Mean 4.5 -> half-up gives 5 (banker's round() would give 4)
        block_45 = np.array([[4, 5], [4, 5]], dtype=np.uint8)
        self.assertEqual(encode_block(block_45, 5), "0" + "00000101")


if __name__ == "__main__":
    unittest.main()
