"""Team 33 — Lossy Quadtree Image Compression (Problem 2).

Standalone single-file submission implementing:
- Uniform quantizer baseline (k = 1..7)
- Bitstream packing/unpacking and self-contained 72-bit binary header ('QT')
- Recursive quadtree encoder with edge-replicated padding (TL, TR, BL, BR order)
- Standalone recursive quadtree decoder (uses only the compressed binary file)
- End-to-end dataset evaluation, exact bit-share analysis, and optional plotting

Allowed libraries only: Python standard library, NumPy, Pillow (solely for
reading/writing image files during evaluation), and Matplotlib (imported lazily
only when --plot is passed). No ready-made compression libraries are used.

Usage:
    python submission/team_33.py
    python submission/team_33.py --save-dir outputs/compressed_verify --plot
"""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

# =============================================================================
# Required Top-Level Constants
# =============================================================================

TEAM = 33
PROBLEM = 2
DATA = "photos"
SETTINGS = [0, 8, 16, 32, 64]

# Internal codec constants
_TILE_SIZE = 64
_HEADER_MAGIC = "0101000101010100"  # ASCII 'QT' (16 bits)
_HEADER_BITS = 72  # 16b magic + 16b height + 16b width + 8b threshold + 16b tile_size
_BYTE_TO_BITS = tuple(f"{byte:08b}" for byte in range(256))


# =============================================================================
# Bitstream & Binary Header Helpers (Member 2)
# =============================================================================

def _int_to_bits(value: int, width: int) -> str:
    """Encode a non-negative integer into a fixed-width MSB-first bitstring."""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"Value {value} does not fit in {width} unsigned bits")
    return f"{value:0{width}b}"


def _bits_to_int(bits: str, pos: int, width: int) -> tuple[int, int]:
    """Decode a fixed-width MSB-first unsigned integer starting at pos."""
    end = pos + width
    if pos < 0 or end > len(bits):
        raise ValueError(
            f"Not enough bits to read {width}-bit integer at pos={pos} (len={len(bits)})"
        )
    return int(bits[pos:end], 2), end


def write_bits(bits, path):
    """Pack a '0'/'1' bitstring (8 bits/byte, 0-padded at end) to disk and return bits written."""
    if not isinstance(bits, str):
        raise TypeError(f"bits must be a str of '0'/'1', got {type(bits).__name__}")
    if any(ch not in ("0", "1") for ch in bits):
        raise ValueError("bits must contain only '0' and '1' characters")

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    pad_len = (-len(bits)) % 8
    padded = bits + ("0" * pad_len)
    if padded:
        payload = int(padded, 2).to_bytes(len(padded) // 8, byteorder="big")
    else:
        payload = b""

    with file_path.open("wb") as file:
        file.write(payload)

    return len(payload) * 8


def read_bits(path):
    """Read all bytes of a binary file from disk and return them as one '0'/'1' string."""
    file_path = Path(path)
    with file_path.open("rb") as file:
        data = file.read()
    return "".join(_BYTE_TO_BITS[byte] for byte in data)


def _encode_header(height: int, width: int, threshold: int, tile_size: int = _TILE_SIZE) -> str:
    """Encode image dimensions and compression settings into a 72-bit (9-byte) binary header."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got {height}x{width}")
    if not (0 <= threshold <= 255):
        raise ValueError(f"Threshold must be in [0, 255], got {threshold}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    return (
        _HEADER_MAGIC
        + _int_to_bits(height, 16)
        + _int_to_bits(width, 16)
        + _int_to_bits(threshold, 8)
        + _int_to_bits(tile_size, 16)
    )


def _decode_header(bits: str, pos: int = 0) -> tuple[dict[str, int], int]:
    """Decode the 72-bit binary header starting at pos and return (metadata, next_pos)."""
    if pos + _HEADER_BITS > len(bits):
        raise ValueError(
            f"Bitstream too short for {_HEADER_BITS}-bit header (len={len(bits)}, pos={pos})"
        )

    magic = bits[pos : pos + 16]
    if magic != _HEADER_MAGIC:
        raise ValueError(f"Invalid file header magic: expected {_HEADER_MAGIC}, got {magic}")
    pos += 16

    height, pos = _bits_to_int(bits, pos, 16)
    width, pos = _bits_to_int(bits, pos, 16)
    threshold, pos = _bits_to_int(bits, pos, 8)
    tile_size, pos = _bits_to_int(bits, pos, 16)

    if height <= 0 or width <= 0 or tile_size <= 0:
        raise ValueError(
            f"Corrupt header values: height={height}, width={width}, tile_size={tile_size}"
        )

    return {
        "height": height,
        "width": width,
        "threshold": threshold,
        "tile_size": tile_size,
    }, pos


# =============================================================================
# Quadtree Encoder (Member 3)
# =============================================================================

def pad_image(img, tile):
    """Pad a 2-D grayscale image to multiples of tile by repeating edge pixels."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError("Image must be a 2-D grayscale array")
    if arr.size == 0:
        raise ValueError("Image cannot be empty")
    if not isinstance(tile, (int, np.integer)) or int(tile) <= 0:
        raise ValueError("Tile size must be a positive integer")

    tile_int = int(tile)
    height, width = arr.shape
    pad_bottom = (tile_int - height % tile_int) % tile_int
    pad_right = (tile_int - width % tile_int) % tile_int

    if pad_bottom == 0 and pad_right == 0:
        return arr.astype(np.uint8, copy=True)

    return np.pad(arr, ((0, pad_bottom), (0, pad_right)), mode="edge").astype(np.uint8)


def encode_block(block, threshold):
    """Encode one square power-of-2 block using depth-first quadtree compression.

    Conventions:
        - 1x1 block: raw 8-bit pixel value (no flag bit).
        - Larger block with max - min <= threshold: '0' + 8-bit half-up average
          floor(mean + 0.5).
        - Otherwise: '1' followed by TL, TR, BL, BR quadrants recursively.
    """
    arr = np.asarray(block)
    if arr.ndim != 2:
        raise ValueError("Block must be a 2-D array")
    height, width = arr.shape
    if height != width:
        raise ValueError("Block must be square")
    if height == 0:
        raise ValueError("Block cannot be empty")
    if height & (height - 1):
        raise ValueError("Block size must be a power of 2")
    if not (0 <= threshold <= 255):
        raise ValueError("Threshold must be between 0 and 255")

    thresh = float(threshold)
    parts: list[str] = []

    def _recurse(sub: np.ndarray) -> None:
        size = sub.shape[0]
        if size == 1:
            parts.append(_BYTE_TO_BITS[int(sub[0, 0])])
            return

        if int(sub.max()) - int(sub.min()) <= thresh:
            # Exact half-up rounding required by spec: floor(average + 0.5)
            avg = int(np.floor(np.mean(sub) + 0.5))
            parts.append("0")
            parts.append(_BYTE_TO_BITS[avg])
            return

        half = size // 2
        parts.append("1")
        _recurse(sub[:half, :half])   # Top-Left (TL)
        _recurse(sub[:half, half:])   # Top-Right (TR)
        _recurse(sub[half:, :half])   # Bottom-Left (BL)
        _recurse(sub[half:, half:])   # Bottom-Right (BR)

    _recurse(arr)
    return "".join(parts)


# =============================================================================
# Quadtree Decoder (Member 4)
# =============================================================================

def decode_block(bits, pos, size):
    """Decode one square power-of-2 block starting at pos; return (block, next_pos)."""
    if not isinstance(size, (int, np.integer)) or int(size) <= 0 or (int(size) & (int(size) - 1)):
        raise ValueError("Block size must be a positive power of 2.")
    size_int = int(size)
    total_len = len(bits)
    if pos < 0 or pos > total_len:
        raise ValueError("Invalid bit position.")

    out = np.empty((size_int, size_int), dtype=np.uint8)

    def _recurse(cur_pos: int, row: int, col: int, cur_size: int) -> int:
        if cur_size == 1:
            end = cur_pos + 8
            if end > total_len:
                raise ValueError("Not enough bits to decode a single pixel.")
            out[row, col] = int(bits[cur_pos:end], 2)
            return end

        if cur_pos >= total_len:
            raise ValueError("Not enough bits to read block flag.")
        flag = bits[cur_pos]
        cur_pos += 1

        if flag == "0":
            end = cur_pos + 8
            if end > total_len:
                raise ValueError("Not enough bits to read leaf value.")
            out[row : row + cur_size, col : col + cur_size] = int(bits[cur_pos:end], 2)
            return end

        if flag == "1":
            half = cur_size // 2
            cur_pos = _recurse(cur_pos, row, col, half)                 # TL
            cur_pos = _recurse(cur_pos, row, col + half, half)          # TR
            cur_pos = _recurse(cur_pos, row + half, col, half)          # BL
            cur_pos = _recurse(cur_pos, row + half, col + half, half)   # BR
            return cur_pos

        raise ValueError(f"Invalid block flag: {flag}")

    next_pos = _recurse(pos, 0, 0, size_int)
    return out, next_pos


# =============================================================================
# Top-Level Codec Integration (Member 5)
# =============================================================================

def encode_image(img, path, setting):
    """Encode a 2-D uint8 grayscale image with quadtree compression and write to path."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Image cannot be empty")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {arr.dtype}")
    if isinstance(setting, bool) or not (0 <= int(setting) <= 255):
        raise ValueError(f"Setting (threshold) must be in [0, 255], got {setting}")

    height, width = arr.shape
    threshold = int(setting)
    tile_size = _TILE_SIZE
    padded = pad_image(arr, tile_size)

    tile_bitstrings: list[str] = [
        _encode_header(height=height, width=width, threshold=threshold, tile_size=tile_size)
    ]
    for row in range(0, padded.shape[0], tile_size):
        for col in range(0, padded.shape[1], tile_size):
            tile = padded[row : row + tile_size, col : col + tile_size]
            tile_bitstrings.append(encode_block(tile, threshold))

    return write_bits("".join(tile_bitstrings), path)


def decode_image(path):
    """Decode and return the 2-D uint8 image using only the compressed file at path."""
    bits = read_bits(path)
    metadata, pos = _decode_header(bits)

    height = metadata["height"]
    width = metadata["width"]
    tile_size = metadata["tile_size"]

    padded_height = ((height + tile_size - 1) // tile_size) * tile_size
    padded_width = ((width + tile_size - 1) // tile_size) * tile_size

    reconstructed = np.empty((padded_height, padded_width), dtype=np.uint8)
    for y_start in range(0, padded_height, tile_size):
        for x_start in range(0, padded_width, tile_size):
            tile, pos = decode_block(bits, pos, tile_size)
            reconstructed[y_start : y_start + tile_size, x_start : x_start + tile_size] = tile

    return reconstructed[:height, :width].copy()


# =============================================================================
# Baseline, Bit-Accounting & Evaluation Helpers (Members 1, 5, 6, 7)
# =============================================================================

def _resolve_project_root() -> Path:
    """Locate project root whether run from submission/team_33.py or repo root."""
    here = Path(__file__).resolve().parent
    if (here / "data" / "processed").exists():
        return here
    if (here.parent / "data" / "processed").exists():
        return here.parent
    return here.parent


def uniform_quantize(img: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply k-bit uniform quantization (step = 256 / 2^k) with midpoint reconstruction."""
    if not (1 <= k <= 7):
        raise ValueError(f"k must be between 1 and 7, got {k}")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {img.dtype}")
    step = 256 // (2 ** k)
    indices = img.astype(np.int32) // step
    recon = (indices * step + step // 2).astype(np.uint8)
    return indices, recon


def compute_sse_and_pixels(original: np.ndarray, reconstructed: np.ndarray) -> tuple[float, int]:
    """Return sum of squared errors and total pixel count for an image pair."""
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    return float(np.sum(diff * diff)), int(original.size)


def load_processed_dataset(processed_dir: Path) -> list[tuple[str, str, np.ndarray]]:
    """Load all preprocessed 8-bit grayscale PNG images sorted by category and filename."""
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")
    dataset: list[tuple[str, str, np.ndarray]] = []
    for category_dir in sorted(p for p in processed_dir.iterdir() if p.is_dir()):
        for image_path in sorted(category_dir.glob("*.png")):
            with Image.open(image_path) as img:
                arr = np.asarray(img.convert("L"), dtype=np.uint8)
            dataset.append((category_dir.name, image_path.name, arr))
    if not dataset:
        raise ValueError(f"No processed PNG images found in {processed_dir}")
    return dataset


def analyze_compressed_file(path: str | Path) -> dict[str, int | dict[str, int]]:
    """Audit a compressed .qtc file and partition every on-disk bit into exact categories."""
    bits = read_bits(path)
    total_bits = len(bits)
    metadata, pos = _decode_header(bits)
    header_bits = pos

    height = metadata["height"]
    width = metadata["width"]
    tile = metadata["tile_size"]
    padded_height = ((height + tile - 1) // tile) * tile
    padded_width = ((width + tile - 1) // tile) * tile

    split_bits = 0
    leaf_flag_bits = 0
    leaf_value_bits = 0
    single_pixel_leaves = 0

    def _walk(cur_pos: int, size: int) -> int:
        nonlocal split_bits, leaf_flag_bits, leaf_value_bits, single_pixel_leaves
        if size == 1:
            end = cur_pos + 8
            if end > total_bits:
                raise ValueError("Truncated 1x1 leaf pixel.")
            leaf_value_bits += 8
            single_pixel_leaves += 1
            return end
        if cur_pos >= total_bits:
            raise ValueError("Truncated block flag.")
        flag = bits[cur_pos]
        cur_pos += 1
        if flag == "0":
            end = cur_pos + 8
            if end > total_bits:
                raise ValueError("Truncated leaf average.")
            leaf_flag_bits += 1
            leaf_value_bits += 8
            return end
        if flag == "1":
            split_bits += 1
            half = size // 2
            cur_pos = _walk(cur_pos, half)
            cur_pos = _walk(cur_pos, half)
            cur_pos = _walk(cur_pos, half)
            cur_pos = _walk(cur_pos, half)
            return cur_pos
        raise ValueError(f"Invalid block flag: {flag!r}")

    for _row in range(0, padded_height, tile):
        for _col in range(0, padded_width, tile):
            pos = _walk(pos, tile)

    padding_bits = total_bits - pos
    if not (0 <= padding_bits <= 7):
        raise ValueError(f"Invalid trailing padding length: {padding_bits}")
    if any(ch != "0" for ch in bits[pos:]):
        raise ValueError("Trailing byte-padding bits must all be zero.")

    return {
        "metadata": metadata,
        "header_bits": header_bits,
        "split_bits": split_bits,
        "leaf_flag_bits": leaf_flag_bits,
        "leaf_value_bits": leaf_value_bits,
        "padding_bits": padding_bits,
        "single_pixel_leaves": single_pixel_leaves,
        "total_bits": total_bits,
    }


def evaluate_baseline_dataset(
    dataset: list[tuple[str, str, np.ndarray]],
) -> list[dict]:
    """Evaluate the uniform quantizer baseline (k = 1..7) across the dataset."""
    rows: list[dict] = []
    for k in range(1, 8):
        total_sse = 0.0
        total_pixels = 0
        worst_rmse = -1.0
        worst_file = ""
        for category, filename, img in dataset:
            _, recon = uniform_quantize(img, k)
            sse, pixels = compute_sse_and_pixels(img, recon)
            img_rmse = math.sqrt(sse / pixels)
            total_sse += sse
            total_pixels += pixels
            if img_rmse > worst_rmse:
                worst_rmse = img_rmse
                worst_file = f"{category}/{filename}"
        rows.append(
            {
                "k": k,
                "step": 256 // (2 ** k),
                "cr": (8.0 * total_pixels) / (k * total_pixels),
                "rmse": math.sqrt(total_sse / total_pixels),
                "worst_file": worst_file,
                "worst_rmse": worst_rmse,
            }
        )
    return rows


def evaluate_quadtree_dataset(
    dataset: list[tuple[str, str, np.ndarray]],
    settings: list[int],
    out_dir: Path,
) -> list[dict]:
    """Encode, decode standalone, and audit every image for each threshold setting."""
    rows: list[dict] = []
    for setting in settings:
        total_sse = 0.0
        total_pixels = 0
        total_file_bits = 0
        split_bits = 0
        leaf_flag_bits = 0
        leaf_value_bits = 0
        header_bits = 0
        padding_bits = 0

        worst_rmse = -1.0
        worst_rmse_file = ""
        worst_cr = float("inf")
        worst_cr_file = ""

        for category, filename, img in dataset:
            qtc_path = out_dir / f"threshold_{setting}" / category / f"{Path(filename).stem}.qtc"
            written_bits = encode_image(img, qtc_path, setting)
            disk_bits = qtc_path.stat().st_size * 8
            if written_bits != disk_bits:
                raise RuntimeError(
                    f"write_bits ({written_bits}) != disk size ({disk_bits}) for {qtc_path}"
                )

            recon = decode_image(qtc_path)
            if recon.shape != img.shape or recon.dtype != np.uint8:
                raise RuntimeError(f"Decoded shape/dtype mismatch for {qtc_path}")

            info = analyze_compressed_file(qtc_path)
            if info["total_bits"] != disk_bits:
                raise RuntimeError(f"Bit accounting mismatch for {qtc_path}")

            sse, pixels = compute_sse_and_pixels(img, recon)
            img_rmse = math.sqrt(sse / pixels)
            img_cr = (8.0 * pixels) / disk_bits

            total_sse += sse
            total_pixels += pixels
            total_file_bits += disk_bits
            split_bits += int(info["split_bits"])
            leaf_flag_bits += int(info["leaf_flag_bits"])
            leaf_value_bits += int(info["leaf_value_bits"])
            header_bits += int(info["header_bits"])
            padding_bits += int(info["padding_bits"])

            rel_name = f"{category}/{filename}"
            if img_rmse > worst_rmse:
                worst_rmse = img_rmse
                worst_rmse_file = rel_name
            if img_cr < worst_cr:
                worst_cr = img_cr
                worst_cr_file = rel_name

        rows.append(
            {
                "setting": setting,
                "images": len(dataset),
                "total_pixels": total_pixels,
                "original_bits": 8 * total_pixels,
                "file_bytes": total_file_bits // 8,
                "file_bits": total_file_bits,
                "cr": (8.0 * total_pixels) / total_file_bits,
                "rmse": math.sqrt(total_sse / total_pixels),
                "split_pct": 100.0 * split_bits / total_file_bits,
                "leaf_flag_pct": 100.0 * leaf_flag_bits / total_file_bits,
                "leaf_val_pct": 100.0 * leaf_value_bits / total_file_bits,
                "tree_pct": 100.0 * (split_bits + leaf_flag_bits) / total_file_bits,
                "header_bits": header_bits,
                "padding_bits": padding_bits,
                "worst_rmse_file": worst_rmse_file,
                "worst_rmse": worst_rmse,
                "worst_cr_file": worst_cr_file,
                "worst_cr": worst_cr,
            }
        )
    return rows


def _plot_overall_rd(qt_rows: list[dict], base_rows: list[dict], output_path: Path) -> None:
    """Lazily import matplotlib and save the overall RD comparison curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    ax.plot(
        [r["cr"] for r in base_rows],
        [r["rmse"] for r in base_rows],
        "--s",
        color="#6b7280",
        label="Uniform quantizer baseline (k = 1..7)",
    )
    ax.plot(
        [r["cr"] for r in qt_rows],
        [r["rmse"] for r in qt_rows],
        "-o",
        color="#1d4ed8",
        label="Quadtree compression (T = 0..64)",
    )
    for r in qt_rows:
        ax.annotate(f"T={r['setting']}", (r["cr"], r["rmse"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    for r in base_rows:
        ax.annotate(f"k={r['k']}", (r["cr"], r["rmse"]), xytext=(5, -10), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Compression Ratio CR (8 × pixels / file bits)")
    ax.set_ylabel("Global RMSE (gray levels)")
    ax.set_title(f"Team {TEAM} — Rate–Distortion Curve (Problem {PROBLEM}: Quadtree vs Baseline)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=f"Team {TEAM} — Problem {PROBLEM} Quadtree Image Compression Runner"
    )
    default_processed = _resolve_project_root() / "data" / "processed"
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=default_processed,
        help="Path to preprocessed 8-bit grayscale PNG dataset.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to keep encoded .qtc files (otherwise uses a temp dir).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to write overall quadtree summary CSV.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        nargs="?",
        const=_resolve_project_root() / "outputs" / "figures" / "team_33_live_rd.png",
        default=None,
        help="Optional path to save an RD curve figure (matplotlib imported lazily).",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    dataset = load_processed_dataset(args.processed_dir)
    base_rows = evaluate_baseline_dataset(dataset)
    t_base = time.perf_counter() - t0

    t1 = time.perf_counter()
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        qt_rows = evaluate_quadtree_dataset(dataset, SETTINGS, args.save_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            qt_rows = evaluate_quadtree_dataset(dataset, SETTINGS, Path(tmp))
    t_qt = time.perf_counter() - t1

    print(f"Team {TEAM} | Problem {PROBLEM} (Quadtree Compression) | Data: {DATA} | Settings: {SETTINGS}")
    print(f"Dataset: {len(dataset)} images | {qt_rows[0]['total_pixels']:,} total pixels")
    print()
    print("Uniform Quantizer Baseline (k = 1..7)")
    print(f"{'k':>2} | {'Step':>4} | {'CR':>8} | {'RMSE':>8} | {'Worst File':<42} | {'W.RMSE':>8}")
    print("-" * 86)
    for r in base_rows:
        print(
            f"{r['k']:>2} | {r['step']:>4} | {r['cr']:>8.4f} | {r['rmse']:>8.4f} | "
            f"{r['worst_file']:<42} | {r['worst_rmse']:>8.4f}"
        )

    print()
    print("Quadtree Compression (real on-disk .qtc files, standalone decode verified)")
    print(
        f"{'T':>3} | {'Size(KB)':>8} | {'CR':>7} | {'RMSE':>7} | {'Split%':>6} | "
        f"{'Leaf%':>6} | {'Tree%':>6} | {'Worst RMSE File':<36} | {'W.RMSE':>7} | {'Worst CR File':<32} | {'W.CR':>6}"
    )
    print("-" * 150)
    for r in qt_rows:
        print(
            f"{r['setting']:>3} | {r['file_bytes'] / 1024.0:>8.1f} | {r['cr']:>7.4f} | "
            f"{r['rmse']:>7.4f} | {r['split_pct']:>6.2f} | {r['leaf_flag_pct']:>6.2f} | "
            f"{r['tree_pct']:>6.2f} | {r['worst_rmse_file']:<36} | {r['worst_rmse']:>7.4f} | "
            f"{r['worst_cr_file']:<32} | {r['worst_cr']:>6.4f}"
        )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(qt_rows[0].keys()))
            writer.writeheader()
            writer.writerows(qt_rows)
        print(f"\nWrote CSV summary to: {args.csv}")

    if args.plot is not None:
        _plot_overall_rd(qt_rows, base_rows, args.plot)
        print(f"Wrote RD plot to: {args.plot}")

    print(f"\nRuntime: baseline={t_base:.2f}s | quadtree encode+decode+audit={t_qt:.2f}s | total={t_base + t_qt:.2f}s")


if __name__ == "__main__":
    main()
