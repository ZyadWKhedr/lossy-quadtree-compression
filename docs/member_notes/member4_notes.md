# Member 4 — Quadtree Decoder

## Responsibilities Completed
1. Implemented `decode_block(bits, pos, size)` in `src/member4_decoder.py` to recursively reconstruct square power-of-2 blocks from the bitstream in **TL, TR, BL, BR** order.
2. Implemented standalone `decode_image(path)` using only the compressed `.qtc` binary file and its 72-bit header.
3. Rebuilt complete images from decoded tiles in reading order (left-to-right, top-to-bottom).
4. Handled padded-dimension computation and cropping back to the original `(height, width)` with `uint8` dtype.

## Verification & Unit Tests (`tests/test_member4_decoder.py`)
6/6 unit tests passing:
1. Official PDF `4×4` quadtree decoding example (61 bits).
2. Single-pixel (`1×1`) decoding (8 bits, no flag bit).
3. Leaf block decoding (`0` flag + 8-bit average).
4. Complete multi-tile image decoding with padding removal (`70×90`).
5. Invalid (non-power-of-2) block size validation.
6. Incomplete/truncated bitstream error handling.

Run tests:
```bash
python -m unittest tests/test_member4_decoder.py -v
```
