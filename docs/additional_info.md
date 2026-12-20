# Additional Info — `.qtc` Binary Format, Decoding & Preprocessing

## 1. What Is `.qtc`?
**`.qtc`** (**Q**uad**T**ree **C**ompressed) is our team's custom raw binary compressed file format written by `write_bits(bits, path)`. It is **not** a standard image format (such as `.png` or `.jpg`), so standard image viewers and editors cannot preview it directly.

Every `.qtc` file contains:
1. **72-bit (9-byte) self-contained header** at byte offset `0`:
   - `magic` (16 bits): ASCII `'QT'` (`0101000101010100`)
   - `height` (16 bits): original image height (`1..65535`)
   - `width` (16 bits): original image width (`1..65535`)
   - `threshold` (8 bits): compression setting (`0..255`, e.g. `0, 8, 16, 32, 64`)
   - `tile_size` (16 bits): square tile dimension (default `64`)
2. **Quadtree tile payload** (reading order, left-to-right, top-to-bottom across `64×64` tiles):
   - `1` = split node (followed recursively by `TL`, `TR`, `BL`, `BR`)
   - `0` + 8-bit `floor(mean + 0.5)` = leaf block (`size > 1`)
   - 8-bit raw pixel value (no flag bit) = `1×1` leaf pixel
3. **Byte alignment padding:** `0` to `7` trailing `'0'` bits on the last byte so the bitstream packs cleanly into whole bytes on disk.

The Compression Ratio is computed directly from the real `.qtc` file size on disk:

`CR = (8 * total_pixels) / (file_bytes * 8)`

---

## 2. Why `.qtc` Is Not Directly Saved as Images During `decode_image()`
`decode_image(path)` **does** reconstruct the full image from the `.qtc` file alone, but it returns the reconstructed **2-D `uint8` NumPy array in memory** rather than writing a `.png` file to disk:
- **Specification rule:** `decode_image(path)` is required to *"Return the 2-D uint8 image, using only the file"*, and standard formats like PNG/JPEG are disallowed as the compressor's output.
- **Standalone verification (`submission/team_33.py`):** Running `python submission/team_33.py --save-dir outputs/compressed_verify` saves the `.qtc` files and runs `decode_image(qtc_path)` in memory to verify standalone decoding and compute `RMSE` without writing extra image files.
- **Viewable reconstructed images (`outputs/reconstructed/`):** `src/member5_integration.py` (`evaluate_quadtree(..., save_reconstructed=True)`) explicitly saves the decoded `uint8` arrays as `.png` files under `outputs/reconstructed/threshold_<T>/<category>/*.png` (`100` files total) for visual inspection and reporting.

---

## 3. Why Preprocessing Converts Images to 8-Bit Grayscale
- **Specification location:** [Data_Compression_Project (3).pdf](../Data_Compression_Project%20(3).pdf), **Page 1**, Section **1 · Teams, problem and data**, paragraph 3:
  > *"Convert everything to grayscale (8 bits per pixel). Photos: resize so the long side is at most 512 pixels."*
- **Codec compatibility:** `encode_image(img, path, setting)` operates on 2-D `uint8` arrays (`(H, W)`), checks scalar homogeneity (`max - min <= threshold`), stores one 8-bit average per leaf, and compares directly against the 8-bpp uniform quantizer baseline (`CR = 8 / k`).
- **Lossless intermediate storage:** `src/preprocessing.py` saves the preprocessed 8-bit grayscale inputs as `.png` files in `data/processed/` so no additional lossy JPEG artifacts affect compression or RMSE measurements.
