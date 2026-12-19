# Live Discussion Prep Sheet — Team 33 (Problem 2: Quadtree Compression)

## 1. Live Commands to Run During Discussion
```bash
# Run the complete standalone single-file submission (baseline + quadtree + audit)
uv run --offline --with numpy --with pillow --with matplotlib python3 submission/team_33.py

# Run and also save a fresh RD curve plot
uv run --offline --with numpy --with pillow --with matplotlib python3 submission/team_33.py --plot

# Run all 44 unit & audit tests (Members 1–7)
uv run --offline --with numpy --with pillow --with matplotlib python3 -m unittest discover -s tests -v
```
*(Note: Use `python3` directly if numpy/pillow/matplotlib are installed in the active environment.)*

## 2. Quick Live Code-Modification Recipes (`submission/team_33.py`)

### A. Add a new threshold (e.g., `48` or `128`)
- Edit `SETTINGS = [0, 8, 16, 32, 64]` → `SETTINGS = [0, 8, 16, 32, 48, 64, 128]`
- Re-run `submission/team_33.py`. No other change needed.

### B. Change tile size from `64` to `32` (or `128`)
- Edit `_TILE_SIZE = 64` → `_TILE_SIZE = 32`
- Because `tile_size` is already stored in the 72-bit header, `decode_image()` adapts automatically!

### C. Switch split criterion from `max - min <= T` to standard deviation `std <= T`
In `encode_block()` inside `submission/team_33.py`, change:
```python
if int(sub.max()) - int(sub.min()) <= thresh:
```
to:
```python
if float(np.std(sub)) <= thresh:
```
*(Explain to the instructor: `std` is less sensitive to a single outlier pixel than `max - min`, so fewer blocks split at the same threshold, though max pixel error is no longer strictly bounded by `T`.)*

### D. Report PSNR alongside RMSE
Inside `evaluate_quadtree_dataset()`, after computing `img_rmse`:
```python
psnr = float("inf") if img_rmse == 0.0 else 20.0 * math.log10(255.0 / img_rmse)
```

### E. Verify lossless round-trip for a single image on the spot
```bash
uv run --offline --with numpy --with pillow python3 -c "
import numpy as np, submission.team_33 as t33
from PIL import Image
img = np.asarray(Image.open('data/processed/category_1_outdoor/outdoor_01.png').convert('L'), dtype=np.uint8)
bits = t33.encode_image(img, '/tmp/demo.qtc', 0)
dec = t33.decode_image('/tmp/demo.qtc')
print('shape:', dec.shape, 'exact match:', np.array_equal(img, dec), 'disk bits:', bits)
"
```

## 3. Member-by-Member Oral Questions & Crisp Answers
- **Member 1 (Dataset & Baseline):** *Why uniform quantizer `CR = 8 / k`?* Because every pixel gets fixed `k` bits (no entropy coding or tree). *Why PNG for processed images?* To avoid adding extra JPEG lossy artifacts before our compressor runs.
- **Member 2 (Bitstream & Header):** *Why don't we store payload length to handle trailing padding bits?* Because every quadtree tile bitstream is self-delimiting (`tile_size` is in the 72-bit header, and we know how many tiles cover `padded_height × padded_width`). Trailing `0` bits after the last tile are naturally ignored.
- **Member 3 (Encoder):** *Why `int(np.floor(np.mean(sub) + 0.5))` instead of `round()`?* Spec requires half-up rounding (`0.5→1, 2.5→3`); Python's `round()` uses round-half-to-even (`0.5→0, 2.5→2`). *Why no flag bit on `1×1`?* A `1×1` block cannot split, so emitting a flag bit would waste 1 bit on every single-pixel leaf.
- **Member 4 (Decoder):** *How does decoding work without the original image?* Reads only the `.qtc` file: `magic`, `height`, `width`, `threshold`, `tile_size` come from the 72-bit header; tiles decode in reading order; final crop `[:height, :width]` removes edge padding.
- **Member 5 (Integration & Evaluation):** *Why is `CR < 1` at `T = 0`?* `CR = 0.9772` because split/leaf tree flags cost ~4.16% overhead on noisy/detailed photos where very few adjacent pixels are identical. *Which file compressed worst?* `outdoor_03.png` at all lossy settings (CR 1.03–2.65) due to sea ripples and textured fur; `indoor_04.png` at `T = 0` (CR 0.8537).
- **Member 6 (Visualization & Analysis):** *Why did leaf-flag share jump from 0.17% to 5.33% while split-flag share stayed ~3.9%? * Raising `T` turns millions of *unflagged* `1×1` pixels into *flagged* multi-pixel leaves inside a much smaller file; split nodes drop at almost the same rate as total file size. *Does RMSE show blockiness?* Across `T` yes (`r = 0.976` with seam jump), but within a fixed `T` no (`r = 0.59–0.81`; e.g. at `T = 64`, `lowlight_05` has lower RMSE 8.26 than `text_02` 8.54 yet stronger seams 8.51 vs 6.33).
- **Member 7 (Testing, Integration & Report):** *How did you verify spec compliance?* AST-scanned `team_33.py` for banned modules, checked exact parameter names with `inspect.signature` (fixing `encode_image` to strictly 3 args), tested clean subprocess import, `.5` half-up rounding, edge cases (`1×1` to `511×333`), isolated standalone decoding, and audited every bit of all 100 real `.qtc` files against `outputs/results/quadtree_overall.csv`.
