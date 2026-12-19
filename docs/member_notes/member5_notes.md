# Member 5 — Compression Integration & Evaluation

## Responsibilities Completed
1. Implemented `encode_image(img, path, setting)` in `src/member5_integration.py` (integrating Member 3's `pad_image` / `encode_block` and Member 2's `encode_header` / `write_bits`).
2. Exposed `decode_image(path)` from Member 4 (`src/member4_decoder.py`) so encoding and standalone decoding are available from one integration module.
3. Evaluated all 20 preprocessed images across all required settings (`SETTINGS = [0, 8, 16, 32, 64]`), saving real binary `.qtc` files under `outputs/compressed/` and decoded `.png` images under `outputs/reconstructed/`.
4. Computed Compression Ratio (`CR = 8 * pixels / file_bits` from actual file size on disk) and global/per-category RMSE, and identified the worst compressed files (both highest RMSE and lowest CR).
5. Added integration tests in `tests/test_member5_integration.py` (`4/4` passed).

## Evaluation Results (Full Dataset — 20 Images, 3,742,720 Pixels)

| Setting (`T`) | Total Size (KB) | Total CR | Global RMSE | Worst RMSE File | Worst RMSE | Worst CR File | Worst CR |
| :---: | :---: | :---: | :---: | :--- | :---: | :--- | :---: |
| `0` | 3740.2 | 0.9772 | 0.0000 | *(all lossless)* | 0.0000 | `category_2_indoor/indoor_04.png` | 0.8537 |
| `8` | 1945.7 | 1.8785 | 1.3078 | `category_1_outdoor/outdoor_02.png` | 1.5968 | `category_1_outdoor/outdoor_03.png` | 1.0334 |
| `16` | 1407.7 | 2.5964 | 2.6417 | `category_2_indoor/indoor_03.png` | 3.2389 | `category_1_outdoor/outdoor_03.png` | 1.1609 |
| `32` | 884.8 | 4.1311 | 5.1944 | `category_2_indoor/indoor_03.png` | 6.3594 | `category_1_outdoor/outdoor_03.png` | 1.5117 |
| `64` | 446.4 | 8.1884 | 9.7723 | `category_1_outdoor/outdoor_03.png` | 13.2040 | `category_1_outdoor/outdoor_03.png` | 2.6472 |

## Key Observations
- **Beats the Uniform Quantizer Baseline:** At `T = 32` (`CR = 4.1311`, `RMSE = 5.1944`), Quadtree achieves higher compression and **~3.5× lower RMSE** than baseline `k = 2` (`CR = 4.0000`, `RMSE = 18.4960`). At `T = 64` (`CR = 8.1884`, `RMSE = 9.7723`), it beats baseline `k = 1` (`CR = 8.0000`, `RMSE = 34.4226`) by a similar margin.
- **Worst compressed file:** `category_1_outdoor/outdoor_03.png` (high-frequency ocean water ripples + textured fur/concrete) yields the lowest CR across all lossy settings (`1.0334` at `T=8` up to `2.6472` at `T=64`) and the highest RMSE at `T=64` (`13.2040`). At `T=0` (lossless), `category_2_indoor/indoor_04.png` has the lowest CR (`0.8537`) due to split/leaf tree flag overhead on fine fur texture.

## Generated Outputs & Tests
- `tests/test_member5_integration.py`: **4/4 passed** (`0.570s`)
- `outputs/results/quadtree_overall.csv`
- `outputs/results/quadtree_by_category.csv`
- `outputs/results/quadtree_per_image.csv`
- `outputs/compressed/threshold_<T>/<category>/*.qtc` (100 binary compressed files)
- `outputs/reconstructed/threshold_<T>/<category>/*.png` (100 decoded images)
