# Member 1 — Dataset Preparation & Uniform Quantizer Baseline

## Responsibilities Completed
1. Collected **20 personal photos** across **4 categories** (5 images each) in `data/raw/`.
2. Preprocessed all 20 photos via `src/preprocessing.py` to **8-bit grayscale** (`mode = L`) with longest side `<= 512` pixels in `data/processed/`, documented in `data/dataset_notes.md` and `data/processed/dataset_summary.csv`.
3. Implemented the uniform quantizer baseline (`k = 1..7`) and CR/RMSE evaluation in `src/member1_baseline.py`.
4. Added unit tests in `tests/test_member1_baseline.py` and generated CSV outputs in `outputs/results/`.

## How the Uniform Quantizer Baseline Works
For bit depth `k` in `1..7`:
- **Step size:** `step = 256 // (2 ** k)` (gives `128, 64, 32, 16, 8, 4, 2`).
- **Quantization index:** `q = img // step` (each pixel maps to an integer index in `[0, 2^k - 1]`).
- **Midpoint reconstruction:** `recon = q * step + step // 2` (exact integer bin midpoints in `[1, 255]`, keeping max error within `step / 2`).
- **Compression Ratio (CR):** Each 8-bit pixel is represented in `k` bits, so `CR = (8 * pixels) / (k * pixels) = 8 / k`.
- **Global RMSE:** Computed over all pixels combined (`sqrt(sum((original - recon)^2) / total_pixels)`), both for the full dataset (`3,742,720` pixels) and per category.

## Baseline Results (Full Dataset — 20 Images, 3,742,720 Pixels)

| `k` (bpp) | Step | CR | Global RMSE | Worst File | Worst Image RMSE |
| :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | 128 | 8.0000 | 34.4226 | `category_4_low_light/lowlight_05.png` | 46.6077 |
| 2 | 64 | 4.0000 | 18.4960 | `category_4_low_light/lowlight_01.png` | 22.3719 |
| 3 | 32 | 2.6667 | 9.3372 | `category_2_indoor/indoor_05.png` | 10.6609 |
| 4 | 16 | 2.0000 | 4.6755 | `category_2_indoor/indoor_05.png` | 5.2436 |
| 5 | 8 | 1.6000 | 2.3491 | `category_2_indoor/indoor_05.png` | 2.6474 |
| 6 | 4 | 1.3333 | 1.2287 | `category_2_indoor/indoor_05.png` | 1.3932 |
| 7 | 2 | 1.1429 | 0.7087 | `category_2_indoor/indoor_05.png` | 0.7643 |

## Test Results
- `python -m unittest tests\test_member1_baseline.py -v`: **5/5 tests passed** (`0.685s`).
- Generated result tables:
  - `outputs/results/baseline_overall.csv`
  - `outputs/results/baseline_by_category.csv`
  - `outputs/results/baseline_per_image.csv`
