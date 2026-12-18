import unittest
import tempfile
from pathlib import Path

import numpy as np

from src.member2_bitstream import (
    encode_header,
    write_bits
)

from src.member3_encoder import (
    pad_image,
    encode_block
)

from src.member4_decoder import (
    decode_block,
    decode_image
)


class TestMember4Decoder(unittest.TestCase):

    def test_official_example(self):
        # Official 4x4 example from the project specification.
        bits = (
            "1"
            + "0" + "00110010"
            + "1"
            + "00110100"
            + "00110011"
            + "11001000"
            + "00001010"
            + "0" + "01011010"
            + "0" + "01011011"
        )

        block, next_pos = decode_block(bits, 0, 4)

        expected = np.array([
            [50, 50, 52, 51],
            [50, 50, 200, 10],
            [90, 90, 91, 91],
            [90, 90, 91, 91]
        ], dtype=np.uint8)

        np.testing.assert_array_equal(block, expected)
        self.assertEqual(next_pos, len(bits))

    def test_single_pixel(self):
        bits = format(125, "08b")

        block, next_pos = decode_block(bits, 0, 1)

        self.assertEqual(int(block[0, 0]), 125)
        self.assertEqual(next_pos, 8)

    def test_leaf_block(self):
        # 0 = leaf, followed by the average value 100.
        bits = "0" + format(100, "08b")

        block, next_pos = decode_block(bits, 0, 8)

        self.assertEqual(block.shape, (8, 8))
        self.assertTrue(np.all(block == 100))
        self.assertEqual(next_pos, 9)

    def test_decode_image_with_padding(self):
        # Create an image whose dimensions are not multiples of 64.
        image = np.random.default_rng(42).integers(
            0, 256,
            size=(70, 90),
            dtype=np.uint8
        )

        threshold = 16
        tile_size = 64

        padded = pad_image(image, tile_size)

        payload = ""

        # Encode tiles in reading order.
        for row in range(0, padded.shape[0], tile_size):
            for col in range(0, padded.shape[1], tile_size):

                tile = padded[
                    row:row + tile_size,
                    col:col + tile_size
                ]

                payload += encode_block(tile, threshold)

        header = encode_header(
            height=image.shape[0],
            width=image.shape[1],
            threshold=threshold,
            tile_size=tile_size
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_image.qtc"

            write_bits(header + payload, path)

            decoded = decode_image(path)

        self.assertEqual(decoded.shape, image.shape)
        self.assertEqual(decoded.dtype, np.uint8)

    def test_invalid_block_size(self):
        with self.assertRaises(ValueError):
            decode_block("0" * 20, 0, 3)

    def test_incomplete_bitstream(self):
        with self.assertRaises(ValueError):
            decode_block("101", 0, 1)


if __name__ == "__main__":
    unittest.main()
