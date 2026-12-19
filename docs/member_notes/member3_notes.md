# Member 3 — Quadtree Encoder

## Responsibilities Completed
1. Implemented `pad_image(img, tile)` in `src/member3_encoder.py` using edge-pixel replication (`mode="edge"`) so height and width become multiples of the tile size (`64` by default), with no extra padding when already aligned.
2. Implemented `encode_block(block, threshold)` with recursive splitting and leaf detection.
3. Enforced the exact traversal order: **Top-Left (TL), Top-Right (TR), Bottom-Left (BL), Bottom-Right (BR)**.
4. Enforced exact half-up rounding for leaf averages (`int(np.floor(np.mean(block) + 0.5))`, not Python's banker's `round()`).
5. Encoded `1×1` blocks directly as 8-bit raw pixel values with **no flag bit**.

## Bitstream Format
| Block Type | Encoded Representation |
| :--- | :--- |
| Split (`size > 1`, `max - min > threshold`) | `1` followed by TL, TR, BL, BR |
| Leaf (`size > 1`, `max - min <= threshold`) | `0` + 8-bit half-up rounded average |
| Single pixel (`1×1`) | 8-bit raw pixel value (no flag bit) |

## Verification & Unit Tests (`tests/test_member3_encoder.py`)
Converted into a `unittest.TestCase` suite (`TestMember3Encoder`) with 5 tests covering:
- Non-multiple padding `(100, 150) → (128, 192)` with edge replication.
- Already-aligned padding `(64, 128) → (64, 128)` unchanged.
- Official PDF `4×4` example (`threshold = 5`) producing exactly **61 bits**.
- Direct `1×1` block encoding (8 bits, no flag bit).
- Exact half-up rounding on `.5` block averages (`0.5 → 1`, `2.5 → 3`, `4.5 → 5`).

Run tests:
```bash
python -m unittest tests/test_member3_encoder.py -v
```
