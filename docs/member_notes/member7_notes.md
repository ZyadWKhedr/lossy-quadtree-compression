# Member 7 — Testing, Report & Final Integration

## Responsibilities Completed
1. **Single-file standalone submission (`submission/team_33.py`):**
   - Integrated Members 1–6 cleanly with zero `src.*` imports, zero disallowed compression libraries (AST-verified), and zero import-time side effects (no I/O, prints, or Matplotlib backend initialization outside `if __name__ == "__main__":`).
   - Verified exact top-level constants (`TEAM = 33`, `PROBLEM = 2`, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`) and exact parameter names for all 7 required functions:
     - `write_bits(bits, path)`
     - `read_bits(path)`
     - `pad_image(img, tile)`
     - `encode_block(block, threshold)`
     - `decode_block(bits, pos, size)`
     - `encode_image(img, path, setting)` *(fixed in both `src/member5_integration.py` and `submission/team_33.py` to strictly 3 parameters)*
     - `decode_image(path)`
   - Uses exact half-up rounding `int(np.floor(np.mean(sub) + 0.5))` (not Python's banker's `round()`).
   - Resolves dataset paths relative to `__file__` (works both from `submission/team_33.py` and if copied to repo root).
2. **Test suite repairs & Member 7 verification suite (`tests/test_member7_final_integration.py`):**
   - Fixed NumPy 2.x `uint8` `OverflowError` in `tests/test_member6_visualization.py` line 289.
   - Isolated `tests/test_member1_baseline.py` CSV writes into `tempfile.TemporaryDirectory()` so tests never dirty tracked CSVs.
   - Converted `tests/test_member3_encoder.py` into a proper `unittest.TestCase` (`TestMember3Encoder`) with `.5` half-up rounding, aligned padding, and `1×1` block tests.
   - Added 8 comprehensive tests in `tests/test_member7_final_integration.py` covering clean subprocess import, signature/AST compliance, `.5` half-up rounding (`0.5→1`, `2.5→3`, `4.5→5`, `254.5→255`), direct function edge cases (`write_bits("101", path) == 8`, `write_bits("", path) == 0`, aligned `pad_image`, direct `1×1` encode/decode), image shapes (`1×1` to `511×333`), extreme patterns (black, white, midgray, checkerboard, gradient, noise), thresholds `0` and `255`, strict isolated standalone decoding (and cross-compatibility with Member 5's `.qtc` files), and full 20-image dataset on-disk CR/RMSE/bit-accounting audit against `outputs/results/quadtree_overall.csv`.
3. **Final report PDF (`docs/report/team_33_report.pdf`, strictly 6 A4 pages):**
   - Added `docs/report/generate_report.py` which generates the missing 20-photo contact sheet (`outputs/figures/dataset_thumbnails.png`), builds `docs/report/team_33_report.html`, and compiles `docs/report/team_33_report.pdf` via headless Google Chrome.
   - Verified `Pages: 6` with `pdfinfo` and visually inspected all 6 rendered page PNGs via `pdftoppm`.
4. **Live discussion preparation (`docs/member_notes/live_discussion_prep.md`):**
   - Documented live commands, member-by-member oral Q&A, and ready-to-apply 2–4 line live modification recipes.

## Verification & Benchmark Results
- **Full test suite (`44/44` passed in `48.242s`):**
  ```bash
  uv run --offline --with numpy --with pillow --with matplotlib python3 -m unittest discover -s tests -v
  ```
- **Live benchmark of `submission/team_33.py`:**
  ```bash
  uv run --offline --with numpy --with pillow --with matplotlib python3 submission/team_33.py
  ```
  - **Runtime:** `baseline = 0.26s` | `quadtree encode+decode+audit = 45.98s` | **`total = 46.23s`**
  - Verified exact match to `outputs/results/quadtree_overall.csv` across all 5 thresholds (`CR = 0.9772, 1.8785, 2.5964, 4.1311, 8.1884`; `RMSE = 0.0000, 1.3078, 2.6417, 5.1944, 9.7723`).

## Customizing Placeholders Before Final Upload
Edit `DATASET_DRIVE_LINK` and `TEAM_MEMBERS` at the top of `docs/report/generate_report.py` with the 7 real names/IDs and Google Drive link, then re-run:
```bash
uv run --offline --with numpy --with pillow --with matplotlib python3 docs/report/generate_report.py
```
Also confirm subject consent for `data/raw/category_4_low_light/lowlight_04.jpg` before sharing the Drive link.
