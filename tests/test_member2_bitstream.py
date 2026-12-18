from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member2_bitstream import (
    HEADER_BITS,
    bits_to_int,
    decode_header,
    encode_header,
    int_to_bits,
    read_bits,
    write_bits,
)


class TestMember2Bitstream(unittest.TestCase):
    def test_write_and_read_bits_exact_byte_multiple(self) -> None:
        bits = "1010110000110101"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exact.bin"
            written_bits = write_bits(bits, path)
            self.assertEqual(written_bits, 16)
            self.assertEqual(path.stat().st_size * 8, 16)
            self.assertEqual(read_bits(path), bits)

    def test_write_and_read_bits_with_zero_padding(self) -> None:
        # 11 bits -> padded with five trailing '0's to 16 bits (2 bytes)
        bits = "11010011101"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "padded.bin"
            written_bits = write_bits(bits, path)
            self.assertEqual(written_bits, 16)
            self.assertEqual(path.stat().st_size, 2)
            loaded = read_bits(path)
            self.assertEqual(len(loaded), 16)
            self.assertEqual(loaded, bits + "00000")

    def test_write_and_read_empty_bits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.bin"
            written_bits = write_bits("", path)
            self.assertEqual(written_bits, 0)
            self.assertEqual(path.stat().st_size, 0)
            self.assertEqual(read_bits(path), "")

    def test_write_bits_invalid_input_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.bin"
            with self.assertRaises(ValueError):
                write_bits("1010201", path)
            with self.assertRaises(TypeError):
                write_bits(b"1010", path)  # type: ignore[arg-type]

    def test_pdf_example_bitstream_roundtrip(self) -> None:
        # Exact 61-bit quadtree payload from Problem 2 example (page 3 of spec)
        example_bits = (
            "1"
            + "0" + "00110010"
            + "1" + "00110100" + "00110011" + "11001000" + "00001010"
            + "0" + "01011010"
            + "0" + "01011011"
        )
        self.assertEqual(len(example_bits), 61)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.qtc"
            disk_bits = write_bits(example_bits, path)
            self.assertEqual(disk_bits, 64)
            loaded = read_bits(path)
            self.assertTrue(loaded.startswith(example_bits))
            self.assertEqual(loaded[61:], "000")

    def test_header_roundtrip_with_payload_on_disk(self) -> None:
        header = encode_header(height=512, width=384, threshold=16, tile_size=64)
        self.assertEqual(len(header), HEADER_BITS)
        payload = "1011010011101"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.qtc"
            disk_bits = write_bits(header + payload, path)
            self.assertEqual(disk_bits, 72 + 16)
            bits = read_bits(path)
            meta, pos = decode_header(bits)
            self.assertEqual(pos, HEADER_BITS)
            self.assertEqual(meta, {
                "height": 512,
                "width": 384,
                "threshold": 16,
                "tile_size": 64,
            })
            self.assertEqual(bits[pos : pos + len(payload)], payload)

    def test_header_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            encode_header(0, 100, 8, 64)
        with self.assertRaises(ValueError):
            encode_header(100, 100, 256, 64)
        with self.assertRaises(ValueError):
            decode_header("0" * 72)
        with self.assertRaises(ValueError):
            decode_header("0" * 32)

    def test_int_bits_helpers(self) -> None:
        encoded = int_to_bits(384, 16) + int_to_bits(64, 8)
        val1, pos = bits_to_int(encoded, 0, 16)
        val2, pos = bits_to_int(encoded, pos, 8)
        self.assertEqual((val1, val2, pos), (384, 64, 24))


if __name__ == "__main__":
    unittest.main()
