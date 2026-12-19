# Lossy Image Compression — Team 33 (Quadtree Compression)

Repository structure for Team 33's Data Compression course project (**Problem 2: Quadtree Compression**, `TEAM = 33`, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`).

## Project Structure

```text
.
├── Data_Compression_Project (3).pdf   # Official project specification
├── README.md                          # Project overview, roles, and conventions
├── .gitignore
├── data/
│   ├── raw/                           # Original personal photos (4+ categories, >= 20 total)
│   │   ├── category_1_outdoor/
│   │   ├── category_2_indoor/
│   │   ├── category_3_text_documents/
│   │   └── category_4_low_light/
│   ├── processed/                     # Grayscale (8-bit) images, longest side <= 512 px
│   │   ├── category_1_outdoor/
│   │   ├── category_2_indoor/
│   │   ├── category_3_text_documents/
│   │   └── category_4_low_light/
│   └── dataset_notes.md               # Category documentation & image inventory
├── src/                               # Modular implementation per member
│   ├── __init__.py
│   ├── preprocessing.py               # Grayscale (8-bit) & <= 512 px dataset preprocessing
│   ├── member1_baseline.py            # Dataset prep + uniform quantizer baseline (k = 1..7)
│   ├── member2_bitstream.py           # write_bits, read_bits, bit packing & binary header
│   ├── member3_encoder.py             # pad_image, encode_block, quadtree splitting (TL, TR, BL, BR)
│   ├── member4_decoder.py             # decode_block, tile reconstruction & unpadding
│   ├── member5_integration.py         # encode_image, decode_image, settings evaluation & worst file
│   └── member6_visualization.py       # RD curves, quadtree outlines, split/leaf bit analysis
├── tests/                             # Unit tests, edge cases & standalone decode verification
├── outputs/
│   ├── compressed/                    # Real binary compressed files (.bin / custom ext)
│   ├── reconstructed/                 # Decoded grayscale images
│   ├── figures/                       # RD curves, 3 outline visualizations, bit-share plots
│   └── results/                       # CR & RMSE tables and evaluation logs
├── docs/
│   ├── member_notes/                  # Each member's explanation & test results
│   └── report/                        # Final report PDF (max 6 pages)
└── submission/
    └── team_33.py                     # Final single-file integrated submission
```

## Team Responsibilities

| Member | Focus | Target Files |
| :--- | :--- | :--- |
| **Member 1** | Dataset preparation (20+ photos, 4 categories, 8-bit grayscale, max side 512) & uniform quantizer baseline (`k = 1..7`, CR & RMSE) | `data/`, `src/preprocessing.py`, `src/member1_baseline.py`, `tests/test_member1_baseline.py` |
| **Member 2** | Bitstream & file handling (`write_bits`, `read_bits`, packing/padding, binary header) | `src/member2_bitstream.py`, `tests/test_member2_bitstream.py` |
| **Member 3** | Quadtree encoder (`pad_image`, `encode_block`, recursive split/leaf, TL-TR-BL-BR order) | `src/member3_encoder.py` |
| **Member 4** | Quadtree decoder (`decode_block`, tile reconstruction, padding removal, standalone decode) | `src/member4_decoder.py` |
| **Member 5** | Integration & evaluation (`encode_image`, `decode_image`, test `[0, 8, 16, 32, 64]`, CR/RMSE, worst file) | `src/member5_integration.py`, `tests/test_member5_integration.py`, `outputs/` |
| **Member 6** | Visualization & analysis (RD curves vs baseline, category curves, 3 block-outline images, split/leaf share, blockiness/RMSE analysis) | `src/member6_visualization.py`, `outputs/figures/` |
| **Member 7** | Testing, final integration (`team_33.py`), standalone & CR verification, final report (<= 6 pages) | `tests/`, `docs/report/`, `submission/` |

## Required Top-Level Definitions in Final Submission (`team_33.py`)

- **Constants**: `TEAM = 33`, `PROBLEM = 2`, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`
- **Functions**:
  - `write_bits(bits, path)`
  - `read_bits(path)`
  - `pad_image(img, tile)`
  - `encode_block(block, threshold)`
  - `decode_block(bits, pos, size)`
  - `encode_image(img, path, setting)`
  - `decode_image(path)`

## Member 1 — Dataset Preprocessing & Uniform Quantizer Baseline

### 1. Dataset Preprocessing (`src/preprocessing.py`)
Prepares the raw personal photos in `data/raw/` so every team member works on identical, spec-compliant inputs:
- **Supported inputs:** Reads standard formats (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`) as well as Apple `.heic`/`.heif` photos via `pillow-heif`, while skipping hidden files such as `.gitkeep`.
- **Orientation fix:** Applies `ImageOps.exif_transpose()` before resizing so phone photos keep their correct upright orientation.
- **Grayscale & Resize:** Converts every image to **8-bit grayscale** (`mode = "L"`) and scales down with `LANCZOS` resampling (preserving aspect ratio) whenever the longest side exceeds **512 pixels**.
- **Lossless Output:** Saves processed images as `.png` files in `data/processed/<category>/` (avoiding extra JPEG compression artifacts before our own compressor runs) and records dimensions and pixel counts in `data/processed/dataset_summary.csv`.

Run preprocessing:
```bash
python src/preprocessing.py
```

### 2. Uniform Quantizer Baseline (`src/member1_baseline.py`)
Implements the lecture uniform quantizer baseline on the 20 processed images (`3,742,720` total pixels) for bit depths `k = 1..7`:
- **Step size:** `step = 256 // (2 ** k)` (`128, 64, 32, 16, 8, 4, 2`).
- **Quantize & Reconstruct:** Maps each pixel to `q = img // step` and reconstructs the bin midpoint `recon = q * step + step // 2`, bounding per-pixel error within `step / 2`.
- **Metrics:** Computes **Compression Ratio** (`CR = (8 * pixels) / (k * pixels) = 8 / k`) and **Global RMSE** (`sqrt(sum_squared_error / total_pixels)`) across the full dataset and per category, and identifies the worst-performing file for each `k`.
- **Outputs:** Writes `outputs/results/baseline_overall.csv`, `outputs/results/baseline_by_category.csv`, and `outputs/results/baseline_per_image.csv`. Full details are documented in `docs/member_notes/member1_notes.md`.

Run baseline evaluation and tests:
```bash
python src/member1_baseline.py
python -m unittest tests/test_member1_baseline.py -v
```

| `k` (bpp) | Step | CR | Global RMSE | Worst File | Worst RMSE |
| :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | 128 | 8.0000 | 34.4226 | `category_4_low_light/lowlight_05.png` | 46.6077 |
| 2 | 64 | 4.0000 | 18.4960 | `category_4_low_light/lowlight_01.png` | 22.3719 |
| 3 | 32 | 2.6667 | 9.3372 | `category_2_indoor/indoor_05.png` | 10.6609 |
| 4 | 16 | 2.0000 | 4.6755 | `category_2_indoor/indoor_05.png` | 5.2436 |
| 5 | 8 | 1.6000 | 2.3491 | `category_2_indoor/indoor_05.png` | 2.6474 |
| 6 | 4 | 1.3333 | 1.2287 | `category_2_indoor/indoor_05.png` | 1.3932 |
| 7 | 2 | 1.1429 | 0.7087 | `category_2_indoor/indoor_05.png` | 0.7643 |

## Member 2 — Bitstream & Binary File Header (`src/member2_bitstream.py`)

Handles packing `'0'`/`'1'` bitstrings to real binary files on disk, reading them back as bitstrings, and storing all metadata needed for standalone decoding inside a **72-bit (9-byte) header**:
- `write_bits(bits, path)`: validates `'0'`/`'1'` input, pads the final byte with trailing `'0'`s, packs MSB-first into bytes, writes the file, and returns total bits on disk (`bytes * 8`).
- `read_bits(path)`: reads all bytes from `path` and returns the full `'0'`/`'1'` bitstring.
- `encode_header(height, width, threshold, tile_size=64)` / `decode_header(bits, pos=0)`: packs/unpacks `magic` (`"QT"`, 16 bits) + `height` (16 bits) + `width` (16 bits) + `threshold` (8 bits) + `tile_size` (16 bits).

Run bitstream tests:
```bash
python -m unittest tests/test_member2_bitstream.py -v
```
## Member 3 — Quadtree Encoder (`src/member3_encoder.py`)

Implements the recursive quadtree encoding algorithm used to compress grayscale image tiles:

- **Image Padding (`pad_image(img, tile)`):** Pads grayscale images so their height and width are multiples of the tile size (64 × 64 by default). Uses edge replication (`mode="edge"`) to extend the last row and column instead of introducing zero-valued pixels.
- **Block Analysis (`encode_block(block, threshold)`):** Calculates the intensity range of each block using `max(block) - min(block)` to determine whether the block should be represented as a leaf or subdivided.
- **Leaf Detection:** If the intensity range is less than or equal to the specified threshold, the block is encoded as a leaf using a `0` bit followed by its rounded average pixel value stored in 8 bits.
- **Recursive Splitting:** If the intensity range exceeds the threshold, the block is subdivided into four equal quadrants. A `1` bit indicates a split.
- **Traversal Order:** Processes quadrants recursively in the required order: Top-Left (TL), Top-Right (TR), Bottom-Left (BL), and Bottom-Right (BR).
- **Single-Pixel Blocks:** Blocks of size 1 × 1 cannot be subdivided, so their pixel values are stored directly using 8 bits.

**Bitstream Format:**

| Block Type | Encoded Representation |
| :--- | :--- |
| Split | `1` |
| Leaf | `0` + 8-bit rounded average |
| Single pixel | 8-bit pixel value |

**Testing:**

The implementation was tested independently using:
- Image padding and output dimension verification.
- Constant blocks and leaf detection.
- A single-pixel block.
- Maximum threshold behavior.
- The official 4 × 4 quadtree example from the project specification, which produces exactly **61 bits**.

The implementation is kept modular in `src/member3_encoder.py` and is ready for integration with Member 4's decoder and Member 5's compression pipeline.

# Member 4 – Quadtree Decoder

## Overview
This module is responsible for decoding compressed image data using the Quadtree algorithm and reconstructing the original image dimensions.

## Implemented Tasks

### 1. Decode Quadtree Blocks
- Implemented `decode_block(bits, pos, size)`.
- Reads the encoded bitstream recursively.
- Handles Leaf blocks by reading their average pixel value.
- Handles Split blocks by decoding four child blocks.
- Reconstructs blocks in Top-Left, Top-Right, Bottom-Left, Bottom-Right order.

### 2. Reconstruct Complete Image
- Implemented `decode_image(path)`.
- Reads the compressed file and extracts its header information.
- Decodes image tiles in reading order.
- Combines all decoded tiles into one complete image.

### 3. Padding Removal
- Calculates the padded image dimensions using the original height, width, and tile size.
- Reconstructs the padded image.
- Removes extra padding pixels to restore the original image dimensions.

### 4. Standalone Decoding
- Decodes images directly from the compressed `.qtc` file.
- Uses the header to retrieve the original image dimensions and tile size.
- Does not require the original image during decoding.

## Testing

The decoder was tested using Python's `unittest` framework.

**Test Cases:**
1. Official Quadtree decoding example.
2. Single pixel decoding.
3. Leaf block decoding.
4. Complete image decoding with padding.
5. Invalid block size handling.
6. Incomplete bitstream handling.

### Test Results

All 6 unit tests passed successfully.

```text
Ran 6 tests in 0.623s

OK
```

## Dependencies
- NumPy
- Python unittest
- Member 2 Bitstream Module
- Member 3 Encoder Module

## How to Run Tests

From the project root directory, run:

```bash
python -m unittest discover -s tests -p "test_member4_decoder.py" -v
```

## Main Functions

| Function | Description |
|---|---|
| `decode_block()` | Decodes one Quadtree block recursively. |
| `decode_image()` | Reconstructs the complete image from a compressed file. |

## Output
The decoder returns a reconstructed grayscale image as a NumPy array with:
- Original image height and width.
- `uint8` pixel data type.
- Padding removed.

## Member 5 — Compression Integration & Evaluation (`src/member5_integration.py`)

Integrates the bitstream header/packer (Member 2), recursive quadtree encoder (Member 3), and standalone quadtree decoder (Member 4), then evaluates all 20 preprocessed images across `SETTINGS = [0, 8, 16, 32, 64]`:
- `encode_image(img, path, setting)`: pads `img` to 64×64 tiles, encodes each tile in reading order, prepends the 72-bit header, and writes the real binary `.qtc` file via `write_bits`.
- `decode_image(path)`: re-exported from `src/member4_decoder.py` to reconstruct the original `uint8` image from the `.qtc` file alone.
- Computes **total CR** (`8 * total_pixels / total_file_bits` from actual disk size), **global RMSE**, per-category metrics, and worst-performing files (`outputs/results/quadtree_overall.csv`, `quadtree_by_category.csv`, `quadtree_per_image.csv`).

Run integration tests and full evaluation:
```bash
python -m unittest tests/test_member5_integration.py -v
python -m src.member5_integration
```

| Setting (`T`) | Total CR | Global RMSE | Worst RMSE File | Worst RMSE | Worst CR File | Worst CR |
| :---: | :---: | :---: | :--- | :---: | :--- | :---: |
| `0` | 0.9772 | 0.0000 | *(all lossless)* | 0.0000 | `category_2_indoor/indoor_04.png` | 0.8537 |
| `8` | 1.8785 | 1.3078 | `category_1_outdoor/outdoor_02.png` | 1.5968 | `category_1_outdoor/outdoor_03.png` | 1.0334 |
| `16` | 2.5964 | 2.6417 | `category_2_indoor/indoor_03.png` | 3.2389 | `category_1_outdoor/outdoor_03.png` | 1.1609 |
| `32` | 4.1311 | 5.1944 | `category_2_indoor/indoor_03.png` | 6.3594 | `category_1_outdoor/outdoor_03.png` | 1.5117 |
| `64` | 8.1884 | 9.7723 | `category_1_outdoor/outdoor_03.png` | 13.2040 | `category_1_outdoor/outdoor_03.png` | 2.6472 |

## Member 6 — Visualization & Analysis (`src/member6_visualization.py`)

Evaluates all 20 processed images at `SETTINGS = [0, 8, 16, 32, 64]` by writing **real `.qtc` files** through Member 5's `encode_image` / `decode_image`, decoding them back before computing metrics, and reusing Member 1's uniform quantizer baseline (`k = 1..7`) for comparison. Detailed discussion is in `docs/member_notes/member6_notes.md`.

### What It Computes

- **On-disk rate–distortion:** Compression ratio is `CR = 8 × pixels / file_bits` using the actual file size on disk (header, tree flags, leaf values, and byte padding included); distortion is pixel RMSE. Produces overall, per-category, and per-image RD tables and curves against the uniform quantizer baseline.
- **Bit breakdown:** Parses the real `.qtc` bitstream to count split-flag bits, leaf-flag bits, leaf-value bits, 72-bit header bits, and byte padding, verifying that every bit in each file is accounted for.
- **Quadtree block outlines:** Rasterizes leaf boundaries on three representative images covering different content types (`outdoor_05`, `text_02`, `lowlight_05`) at `T = 32`, showing the original with outline overlay and the decoded reconstruction.
- **Blockiness vs RMSE:** Measures introduced seam jumps at leaf boundaries, the boundary-edge fraction, pixel-weighted mean leaf side, share of pixels in large leaves (≥ 16 px and ≥ 32 px), and maximum absolute error, then correlates them with RMSE overall, by threshold, and per image.

### Generated Outputs

| Output | Files |
| :--- | :--- |
| Compressed files and reconstructions | `outputs/compressed/<category>/<stem>_t<T>.qtc`, `outputs/reconstructed/<category>/<stem>_t<T>.png` |
| RD tables | `outputs/results/quadtree_overall.csv`, `quadtree_by_category.csv`, `quadtree_per_image.csv`, `bit_breakdown_*.csv`, `blockiness_*.csv` |
| RD figures | `outputs/figures/rd_curve_overall.png`, `rd_curve_by_category.png`, `rd_curve_category_*.png` |
| Bit-share figures | `outputs/figures/bit_breakdown_overall.png`, `bit_breakdown_by_category.png` |
| Outline figures | `outputs/figures/quadtree_outlines.png`, `quadtree_outline_outdoor_05.png`, `quadtree_outline_text_02.png`, `quadtree_outline_lowlight_05.png` |
| Blockiness figures | `outputs/figures/blockiness_vs_rmse.png`, `blockiness_examples.png` |

### Key Findings

- **RD performance:** Overall RMSE rises from `0.000` at `T=0` (CR 0.977) to `9.772` at `T=64` (CR 8.188). The quadtree curve stays far below the uniform quantizer baseline at matched CR (baseline RMSE is about 3.0–3.7× higher), and all four categories follow the same pattern; low light reaches the highest CR (14.85 at `T=64`) because of large flat dark regions.
- **Split/leaf bit shares:** Leaf values account for 95.84% of bits at `T=0`, falling to 90.85% at `T=64`. Split-flag share stays nearly flat (3.99% → 3.78%) while leaf-flag share grows from 0.167% to 5.33%; tree overhead grows from 4.16% to 9.11% of file bits.
- **Blockiness vs RMSE:** Images look slightly soft at `T = 8`, show mild blocking in smooth regions at `T = 16`, clear large square patches at `T = 32`, and strong blocking/smearing at `T = 64`, especially in low-light and smooth outdoor areas. RMSE tracks the overall severity closely across the full dataset (Pearson `r = 0.976` with seam jump; all per-image RMSE values increase monotonically with `T`), but within a single threshold it does not reliably rank visible blockiness (per-threshold `r = 0.59–0.81`); for example at `T = 64`, `lowlight_05` has a lower RMSE than `text_02` but much stronger seams and larger leaves.

### Run

```bash
python src/member6_visualization.py
python -m unittest discover -s tests -p "test_member6_visualization.py" -v
```

## Member 7 — Testing, Report & Final Integration (`submission/team_33.py`, `docs/report/`)

Consolidates Members 1–6 into a single standalone submission file, verifies full specification compliance, and produces the final **6-page A4 report PDF**. Detailed notes and oral-discussion prep are in `docs/member_notes/member7_notes.md` and `docs/member_notes/live_discussion_prep.md`.

### Deliverables Completed
- **Standalone submission (`submission/team_33.py`):** Zero `src.*` imports, zero disallowed compression libraries (AST-verified), zero import-time side effects (no I/O, stdout, or Matplotlib backend init on import), exact constants (`TEAM = 33`, `PROBLEM = 2`, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`), exact 7 function signatures (`encode_image(img, path, setting)` fixed to strictly 3 parameters in both `src/member5_integration.py` and `submission/team_33.py`), exact half-up rounding `int(np.floor(np.mean(sub) + 0.5))`, and relative `__file__` path resolution.
- **Test fixes & comprehensive verification (`tests/test_member7_final_integration.py`):** Fixed NumPy 2.x `uint8` overflow in `test_member6_visualization.py`, isolated CSV writes in `test_member1_baseline.py` to a temp directory, converted `test_member3_encoder.py` to `unittest.TestCase` (with `.5` rounding, aligned padding, and `1×1` tests), and added 8 final integration/audit tests.
- **Dataset thumbnails & final 6-page report:** Added `docs/report/generate_report.py` generating `outputs/figures/dataset_thumbnails.png`, `docs/report/team_33_report.html`, and `docs/report/team_33_report.pdf` (verified **6 A4 pages** via `pdfinfo` and visually inspected page-by-page via `pdftoppm`).
- **Member notes & live prep:** Consolidated `docs/member_notes/member3_notes.md`, `member4_notes.md`, `member7_notes.md`, and `live_discussion_prep.md`.

### Run Final Submission, Tests & Report Builder
```bash
# Run standalone single-file submission (measured runtime: 46.23s total)
uv run --offline --with numpy --with pillow --with matplotlib python3 submission/team_33.py

# Run complete unit & audit suite (44/44 passed in 48.24s)
uv run --offline --with numpy --with pillow --with matplotlib python3 -m unittest discover -s tests -v

# Regenerate dataset thumbnails & 6-page PDF report (after filling member names & Drive link)
uv run --offline --with numpy --with pillow --with matplotlib python3 docs/report/generate_report.py
```
