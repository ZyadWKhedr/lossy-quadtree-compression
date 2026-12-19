# Member 6 — Visualization & Analysis (Quadtree Compression)

This note documents the Member 6 implementation, generated outputs, and answers to the
report questions about bit shares, block outlines, blockiness, and RMSE.

## 1. What was implemented

| Item | Location |
| :--- | :--- |
| Evaluation, parsing, visualisation and analysis module | `src/member6_visualization.py` |
| Unit tests (8 tests) | `tests/test_member6_visualization.py` |
| Real compressed files (20 images × 5 thresholds) | `outputs/compressed/<category>/<stem>_t<T>.qtc` |
| Decoded reconstructions (20 images × 5 thresholds) | `outputs/reconstructed/<category>/<stem>_t<T>.png` |
| Result tables | `outputs/results/` |
| Figures | `outputs/figures/` |

Run everything from the repository root:

```bash
python src/member6_visualization.py
python -m unittest discover -s tests -p "test_member6_visualization.py" -v
```

The full run encodes/decodes the 20-image dataset for `SETTINGS = [0, 8, 16, 32, 64]`
using Member 5's `encode_image` / `decode_image`, so every size used for CR is a real
on-disk `.qtc` file size (header, tree flags, leaf values, and final byte padding included).

### Result tables

- `quadtree_overall.csv`, `quadtree_by_category.csv`, `quadtree_per_image.csv` —
  CR, RMSE, worst file, bit shares, leaf counts, blockiness indicators.
- `bit_breakdown_overall.csv`, `bit_breakdown_by_category.csv` — exact bit accounting
  per threshold and per category.
- `blockiness_overall.csv`, `blockiness_by_category.csv` — RMSE + structural blockiness
  indicators per threshold and per category.
- `baseline_overall.csv`, `baseline_by_category.csv`, `baseline_per_image.csv` — baseline
  tables refreshed by Member 1's `evaluate_baseline` for the RD comparison.

### Figures

| Figure | What it shows |
| :--- | :--- |
| `rd_curve_overall.png` | Whole-dataset RD curve: quadtree vs uniform quantizer |
| `rd_curve_by_category.png` | 2×2 category panels (outdoor, indoor, text/documents, low light) |
| `rd_curve_category_*.png` | Four standalone, annotated category RD curves |
| `bit_breakdown_overall.png` | 100% stacked bit shares + split/leaf flag share vs threshold |
| `bit_breakdown_by_category.png` | Per-category stacked bit shares |
| `quadtree_outlines.png` | Leaf-block outlines on the 3 representative images (T = 32) |
| `quadtree_outline_<stem>.png` | Each representative image: outlined original + decoded reconstruction |
| `blockiness_vs_rmse.png` | RMSE & seam jump vs T, per-image scatter, leaf structure vs T |
| `blockiness_examples.png` | `outdoor_05` original, full reconstructions, and zoomed crops for T = 8,16,32,64 |

## 2. Definitions used

- **CR (on disk):** `CR = 8 × pixels / file_bits`, where `file_bits = 8 × file_size_bytes`.
- **RMSE:** global pixel RMSE over all images in the group:
  `sqrt(sum(pixel squared errors) / total pixels)`.
- **Worst file:** image with the highest per-image RMSE at that threshold.
- **Bit categories (sum exactly to 100% of file bits):**
  - *split flag bits* — one `1` bit per internal (split) block;
  - *leaf flag bits* — one `0` bit per leaf larger than 1×1;
  - *leaf value bits* — 8 bits per terminal leaf (rounded average for flagged leaves,
    direct pixel for 1×1 leaves);
  - *header + padding* — 72-bit header per file plus 0–7 zero bits padding the last byte.
- **Seam error jump:** mean of `|(R_a − R_b) − (O_a − O_b)| = |e_a − e_b|` over every
  adjacent pixel pair that crosses a leaf boundary. It measures the discontinuity
  *introduced* at block edges (gray levels); a flat leaf has no internal variation.
- **Pixel-weighted mean leaf side:** average leaf side length seen by a random pixel
  (`sum(size² × size) / pixels`). Larger values mean big blocks cover most of the image.
- **Large-leaf pixel share:** percentage of pixels inside leaves with side ≥ 16 px (and ≥ 32 px).
- **Boundary edge fraction:** share of all adjacent pixel pairs that cross a leaf boundary.

## 3. Whole-dataset results

| T | CR | RMSE | Worst file (RMSE) | File bytes (20 files) | Max abs error |
| :-: | :-: | :-: | :--- | ---: | :-: |
| 0 | 0.9772 | 0.0000 | all 0.0000 (ties) | 3,829,937 | 0 |
| 8 | 1.8785 | 1.3078 | `category_1_outdoor/outdoor_02.png` (1.5968) | 1,992,361 | 7 |
| 16 | 2.5964 | 2.6417 | `category_2_indoor/indoor_03.png` (3.2389) | 1,441,477 | 15 |
| 32 | 4.1311 | 5.1944 | `category_2_indoor/indoor_03.png` (6.3594) | 905,990 | 29 |
| 64 | 8.1884 | 9.7723 | `category_1_outdoor/outdoor_03.png` (13.2040) | 457,077 | 60 |

Original data size: `3,742,720` pixels = `29,941,760` bits = `3,742,720` bytes.

Observations:

- `T = 0` is near-lossless (RMSE 0 because only constant blocks merge and 1×1 pixels are
  stored exactly), but it **expands** the data slightly: CR 0.9772 means 3,829,937 bytes
  vs 3,742,720 original bytes (+2.3%). Tree flags cost more than the constant blocks save
  on noisy/detailed regions.
- From `T = 8` onward the compressor compresses strongly and RMSE/max error grow
  monotonically toward the threshold (`T=64` max abs error 60 < 64).
- Every per-image RMSE is non-decreasing with threshold (checked across all 20 images).

### Comparison with the uniform quantizer baseline

Baseline points (`k = 1..7`): CR = 8, 4, 2.667, 2, 1.6, 1.333, 1.143 with RMSE =
34.4226, 18.4960, 9.3372, 4.6755, 2.3491, 1.2287, 0.7087 respectively.

The quadtree curve lies far below the baseline (the lower curve is better). Comparing at
the same CR (piecewise-linear interpolation of the baseline RMSE between its points):

| Quadtree point | Quadtree CR / RMSE | Baseline RMSE at same CR | Baseline / quadtree RMSE ratio |
| :--- | :---: | ---: | ---: |
| T = 8 | 1.879 / 1.308 | ≈ 3.97 | ≈ 3.0× (baseline is 3.03× higher) |
| T = 16 | 2.596 / 2.642 | ≈ 8.85 | ≈ 3.3× (baseline is 3.35× higher) |
| T = 32 | 4.131 / 5.194 | ≈ 19.02 | ≈ 3.7× (baseline is 3.66× higher) |
| T = 64 | 8.188 / 9.772 | ≈ 34.42 (at CR 8) | ≈ 3.5× (baseline is 3.52× higher) |

The quadtree beats the uniform quantizer by a wide margin because it spends bits only
where local contrast requires them (edges/detail) and uses 8-bit leaf averages for flat
areas instead of a fixed number of bits for every pixel. (T = 0 has RMSE 0 at CR 0.977,
so it also dominates the lowest baseline point k = 7 at CR 1.143 / RMSE 0.709 but pays
slightly more than the original file size.)

## 4. Results by image category

CR / RMSE for each category (5 images each):

| T | Outdoor | Indoor | Text / documents | Low light |
| :-: | :---: | :---: | :---: | :---: |
| 0 | 1.0035 / 0.0000 | 0.9487 / 0.0000 | 0.9748 / 0.0000 | 0.9819 / 0.0000 |
| 8 | 1.7771 / 1.2565 | 1.4560 / 1.2837 | 2.0551 / 1.3181 | 2.5782 / 1.3756 |
| 16 | 2.2457 / 2.5895 | 2.1254 / 2.8625 | 2.7654 / 2.4903 | 3.9178 / 2.6195 |
| 32 | 3.2667 / 5.3662 | 3.8437 / 5.7517 | 4.0294 / 4.7628 | 6.8724 / 4.8262 |
| 64 | 6.1688 / 10.5053 | 9.5816 / 10.6562 | 6.7239 / 9.0015 | 14.8523 / 8.7131 |

- **Low light** compresses best for every `T ≥ 8` (CR 2.58 at T=8 → 14.85 at T=64) and has
  the lowest T=64 RMSE (8.71). Large dark sky/shadows are almost flat and become very
  large leaves, so CR grows fastest there.
- **Text / documents** has a high CR (mostly flat paper background) but keeps the
  smallest leaves: at T=64 its pixel-weighted mean leaf side is only 11.9 px and only
  32.9% of pixels are in leaves ≥ 16 px (vs 64.5% for low light). Thin handwriting and
  line edges force many splits; its T=64 RMSE is 9.00 because strokes/blur dominate the
  error, not big square patches.
- **Indoor** is the hardest to compress at T=8/T=16 (CR 1.46/2.13) because of dense
  texture (wood grain, fur, drawings, detailed scenes) and varied lighting; it still
  reaches CR 9.58 at T=64, with 40.0% of pixels in leaves ≥ 16 px.
- **Outdoor** is mixed (sky/road vs trees/fence/cars): CR 1.78→6.17 and it has the worst
  T=64 file (`outdoor_03`, RMSE 13.20) because dense foliage/detail is hard to flatten.
- All four category curves stay below the uniform-quantizer baseline in the RD figure.
  See `rd_curve_by_category.png` and the four `rd_curve_category_*.png` files.

## 5. Split/leaf bit shares and how they change with the threshold

All percentages are shares of **on-disk file bits** (header + padding included).

| T | Split flag bits | Leaf flag bits | Leaf value bits | Header + padding | All tree flags | Split : leaf share of tree flags |
| :-: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 3.992% | 0.167% | 95.836% | 0.005% | 4.159% | 95.98% : 4.02% |
| 8 | 3.933% | 1.611% | 94.447% | 0.009% | 5.544% | 70.95% : 29.05% |
| 16 | 3.901% | 2.388% | 93.698% | 0.013% | 6.289% | 62.03% : 37.97% |
| 32 | 3.857% | 3.445% | 92.678% | 0.020% | 7.302% | 52.83% : 47.17% |
| 64 | 3.777% | 5.331% | 90.851% | 0.041% | 9.108% | 41.47% : 58.53% |

Absolute counts behind those percentages:

| T | Split bits | Leaf flag bits | Leaf value bits | Header bits | Padding bits | Split nodes | All leaves | 1×1 leaves | Flagged (multi-pixel) leaves |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,223,168 | 51,276 | 29,363,584 | 1,440 | 28 | 1,223,168 | 3,670,448 | 3,619,172 | 51,276 |
| 8 | 626,925 | 256,739 | 15,053,752 | 1,440 | 32 | 626,925 | 1,881,719 | 1,624,980 | 256,739 |
| 16 | 449,896 | 275,368 | 10,805,056 | 1,440 | 56 | 449,896 | 1,350,632 | 1,075,264 | 275,368 |
| 32 | 279,569 | 249,659 | 6,717,208 | 1,440 | 44 | 279,569 | 839,651 | 589,992 | 249,659 |
| 64 | 138,105 | 194,935 | 3,322,072 | 1,440 | 64 | 138,105 | 415,259 | 220,324 | 194,935 |

**Answer — what share is split/leaf bits, and how does it change?**

1. **Leaf values dominate every file: 90.85–95.84% of all bits.** The method compresses
   by replacing many pixels with one 8-bit average, not by making the tree flags tiny.
2. **Split-flag share is nearly constant, about 3.99% → 3.78%** (only −0.22 percentage
   points from T=0 to T=64). Absolute split bits fall 8.86× (1,223,168 → 138,105), almost
   exactly matching the 8.38× fall in total file bits, so the percentage barely moves.
   The number of split nodes itself drops 88.7% as larger blocks are accepted earlier.
3. **Leaf-flag share grows strongly, 0.167% → 5.331% (about 32×)**, and it is the entire
   reason total tree overhead rises from 4.16% to 9.11% of file bits. Two effects combine:
   the file shrinks 8.38× while the tree becomes shallower, and many leaves that were
   1×1 pixels at T=0 (no flag bit) become multi-pixel flagged leaves (51,276 → 194,935
   flagged leaves, 3.8× more). At T=0 only 4.0% of tree-flag bits are leaf flags; at
   T=64, 58.5% of tree-flag bits are leaf flags and split flags are the minority.
4. **Header and byte padding are negligible:** 72 bits per file (1,440 bits for 20 files)
   plus at most 64 padding bits total; their share only rises from 0.005% to 0.041%
   because the files become much smaller.
5. At T=0 the bit budget is 95.8% leaf values + 4.0% split flags, which is why the
   supposedly “free” tree makes CR slightly below 1 on noisy images.

Category bit-share notes (`bit_breakdown_by_category.csv`): at T=64, indoor has the
largest tree-flag share (10.79%, leaf flags 7.08%) because its detail leaves many
flagged blocks; low light has tree flags 9.51% (split only 3.75%, leaf flags 5.76%)
because a few large leaves replace most splits; text is 8.28% and outdoor 8.69%.

## 6. Quadtree block outlines on 3 representative images

The representatives were chosen from three different content categories to span the
range of leaf structures:

| Image | Why representative | Leaves / CR / RMSE at T=32 (outline threshold) | T=64 leaves |
| :--- | :--- | :---: | ---: |
| `category_1_outdoor/outdoor_05.png` | Mixed: smooth cloudy sky + road, fine palm/fence/lettering detail | 57,057 / 3.212 / 5.301 | 30,639 |
| `category_3_text_documents/text_02.png` | Dense narrow edges: handwritten notes on mostly flat paper | 53,649 / 3.431 / 4.546 | 36,663 |
| `category_4_low_light/lowlight_05.png` | Large flat dark sky + dense city lights/buildings | 22,335 visible (23,371 incl. padding-only) / 5.883 / 4.348 | 12,463 |

Figures:

- `outputs/figures/quadtree_outlines.png` — the three originals with every leaf boundary
  drawn (red lines) at T=32.
- `outputs/figures/quadtree_outline_outdoor_05.png`,
  `quadtree_outline_text_02.png`, `quadtree_outline_lowlight_05.png` — outlined original
  beside the decoded reconstruction at T=32.

What the outlines show:

- Leaves become large (32×32, up to 64×64) in smooth sky, road/pavement, paper margins,
  and the dark sky/shadows of the low-light photo.
- Edges, palm leaves, fence bars, writing strokes and city lights split repeatedly down
  to 4×4, 2×2 and 1×1 blocks. The low-light image has only 22,335 leaves (largest
  blocks, fewest boundaries) while the text page has 53,649 leaves despite its flat white
  background because almost every stroke neighborhood is split.
- Quadtree structure is adaptive: big flat regions cost one value, detailed regions pay
  the tree bits only where needed.

## 7. Blockiness vs RMSE — when does it look blocky, and does RMSE show it?

Overall indicators:

| T | RMSE | Seam jump | Boundary edge fraction | Mean leaf side per pixel | Pixels in leaves ≥ 16 px | Pixels in leaves ≥ 32 px | Max abs error |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000 | 0.000 | 0.968 | 1.20 px | 0.4% | 0.4% | 0 |
| 8 | 1.308 | 0.625 | 0.595 | 4.84 px | 9.6% | 3.7% | 7 |
| 16 | 2.642 | 1.561 | 0.470 | 7.83 px | 16.9% | 8.9% | 15 |
| 32 | 5.194 | 3.724 | 0.336 | 12.55 px | 29.1% | 16.6% | 29 |
| 64 | 9.772 | 8.604 | 0.214 | 18.48 px | 44.4% | 27.4% | 60 |

**When does the image look blocky?**

- **T = 0, 8:** not visibly blocky at normal viewing size. T=8 has small leaves (mean
  4.8 px), a seam jump of only 0.63 gray levels, and max error 7. The visual example
  (`blockiness_examples.png`) looks almost identical to the original.
- **T = 16:** mild blocking starts to appear in smooth gradients and large flat/low-light
  areas: mean leaf side 7.8 px, 16.9% of pixels in leaves ≥ 16 px, seam jump 1.56. In
  `outdoor_05` the sky/sign area starts to show soft square patches (RMSE 2.62).
- **T = 32:** clearly blocky in smooth regions: mean leaf side 12.5 px, 29.1% of pixels in
  leaves ≥ 16 px, seam jump 3.72, max error 29. In `outdoor_05` (RMSE 5.30, seam 3.35)
  rectangular patches are visible in the sky, signboard, pavement and road.
- **T = 64:** strongly blocky: mean leaf side 18.5 px, 44.4% of pixels in leaves ≥ 16 px
  (27.4% in ≥ 32 px), seam jump 8.60, max error 60. In `outdoor_05` (RMSE 9.80, seam
  8.08) the sky breaks into obvious large flat squares and palm/fence detail is smeared.
- Blockiness appears **earlier and strongest in low light / smooth outdoor regions**:
  at T=8 low light already has 20.2% of pixels in leaves ≥ 16 px; at T=64 low light has
  64.5% of pixels in leaves ≥ 16 px, mean leaf side 29.0 px, seam jump 8.61, yet the
  highest CR (14.85) and a lower RMSE (8.71) than outdoor/indoor. Text/documents stays
  fine-grained (T=64: 32.9% ≥16 px, mean 11.9 px, seam 6.56) and looks more blurred/lost
  in thin strokes than square-blocky.
- Mechanism: a leaf is one flat average even when the original has a gradient or
  texture; adjacent leaves get different averages, producing visible steps at leaf
  borders. Large leaves over gradients create the rectangular “blocky” patches.

**Does RMSE show it?**

- **Yes, for overall severity.** RMSE increases monotonically with T for every image, and
  across all 100 image×threshold records RMSE is almost perfectly correlated with the
  introduced seam jump (Pearson **r = 0.976**, Spearman **ρ = 0.988**) and with max error
  (r = 0.971). High RMSE reliably means the threshold is high and blocking/seam artifacts
  are likely visible.
- **No, not as a dedicated blockiness detector.** RMSE is a global pixel-average squared
  error and does not distinguish “flat block seams” from “blurred detail”:
  - At a fixed threshold the per-image correlation between RMSE and seam jump is much
    weaker: r = 0.81 at T=8, 0.61 at T=16, 0.59 at T=32, 0.63 at T=64.
  - Concrete example at T=64: `lowlight_05` has **lower** RMSE (8.26) than `text_02`
    (8.54), but a **higher** seam jump (8.51 vs 6.33) and much larger leaves (mean side
    39.4 vs 9.2 px) — the low-light image looks far more blocky despite its lower RMSE.
  - The boundary edge fraction *decreases* (0.968 → 0.214) while blockiness grows,
    because bigger leaves cover most pixels with fewer, but much stronger, seams. Seam
    pixels are a thin fraction of the image, so RMSE is dominated by area-wide flat-leaf
    error, not by the visible steps.
- **Conclusion:** use RMSE for global distortion/quality ranking (and to see that the
  quadtree beats the baseline), but pair it with the seam-jump / large-leaf-share /
  outline figures to judge blockiness. Let T ≤ 8–16 for clean results; T = 32+ trades
  visible blockiness for high CR, especially in smooth low-light/outdoor regions.

## 8. Tests

`tests/test_member6_visualization.py` covers:

- exact parsing/accounting of the official 61-bit 4×4 quadtree example (2 split flags,
  3 leaf flags, 4 single-pixel leaves, 56 leaf-value bits);
- parsing at non-zero bit positions and rejection of malformed bitstreams;
- full `.qtc` file accounting (header + split + leaf flag + leaf value + padding = file bits);
- leaf-map rasterisation and clipped/deduplicated outline segments;
- exact blockiness metrics on a hand-computed 4×4 example;
- a small end-to-end encode/decode/evaluate/aggregate run with CR and RMSE checks;
- `run_analysis` producing all CSVs and figures in a temporary directory.

Run all tests:

```bash
python -m unittest discover -s tests -v
```
