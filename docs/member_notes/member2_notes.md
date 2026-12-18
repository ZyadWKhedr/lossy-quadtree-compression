# Member 2 — Bitstream & File Handling

## Responsibilities Completed
1. Implemented `write_bits(bits, path)` and `read_bits(path)` in `src/member2_bitstream.py`.
2. Handled MSB-first 8-bit byte packing, trailing `0` padding on the final byte, and bitstring reconstruction from binary files on disk.
3. Designed a self-contained **72-bit (9-byte)** binary file header (`encode_header` / `decode_header`) storing image dimensions and compression settings.
4. Added unit tests in `tests/test_member2_bitstream.py` covering bit packing, padding, validation, and the Problem 2 specification example.

## Binary File Header Format (72 bits = 9 bytes)

| Field | Size (bits) | Type / Range | Purpose |
| :--- | :---: | :--- | :--- |
| `magic` | 16 | ASCII `'QT'` (`0101000101010100`) | Identifies Quadtree compressed files and detects corrupt inputs |
| `height` | 16 | Unsigned int (`1..65535`) | Original image height (used to crop padding during decoding) |
| `width` | 16 | Unsigned int (`1..65535`) | Original image width (used to crop padding during decoding) |
| `threshold` | 8 | Unsigned int (`0..255`) | Quadtree split threshold setting (`0, 8, 16, 32, 64`) |
| `tile_size` | 16 | Unsigned int (`1..65535`, default `64`) | Tile size used during padding and tile-grid reconstruction |

## Bitstream & Padding Design
- `write_bits(bits, path)` validates that `bits` contains only `'0'`/`'1'`, pads the final incomplete byte with trailing `'0'`s (`(-len(bits)) % 8` bits), writes raw bytes MSB-first to `path`, and returns the exact number of bits written on disk (`file_bytes * 8`).
- `read_bits(path)` reads the binary file and converts every byte into its 8-bit `'0'`/`'1'` representation using a 256-entry lookup table.
- Because the decoder knows `height`, `width`, and `tile_size` from the header and each quadtree tile bitstream is self-delimiting, any trailing `0` byte-padding at the end of the file is naturally ignored without storing an extra payload-length field.

## Test Results
- `python -m unittest tests\test_member2_bitstream.py -v`: **8/8 tests passed** (`0.041s`).
