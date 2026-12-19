"""Member 6: visualization and analysis for the quadtree compressor.

This module evaluates the integrated quadtree codec (Member 5) on the
preprocessed dataset and turns the resulting files into the Member 6
deliverables:

* rate-distortion (RD) curves for the whole dataset and for every category,
  compared with the uniform-quantizer baseline (Member 1);
* real compressed files (``.qtc``) and decoded reconstructions on disk;
* CSV tables of CR, RMSE, worst file, block statistics, bit breakdown, and
  blockiness indicators;
* block-outline visualizations for three representative images;
* split/leaf bit-share plots and quantitative support for the blockiness and
  RMSE discussion.

Run from the repository root with::

    python src/member6_visualization.py

All compressed sizes used for CR are real on-disk file sizes (header, tree
flags, 8-bit leaf values, and final byte padding included).
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.member1_baseline import evaluate_baseline, load_processed_dataset
from src.member2_bitstream import decode_header, read_bits
from src.member5_integration import TILE_SIZE, decode_image, encode_image

PROJECT_ROOT = _REPO_ROOT
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COMPRESSED_DIR = PROJECT_ROOT / "outputs" / "compressed"
RECONSTRUCTED_DIR = PROJECT_ROOT / "outputs" / "reconstructed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

#: Threshold settings required by the project specification.
SETTINGS = [0, 8, 16, 32, 64]

#: Threshold used for the main block-outline figures (T=32 keeps the hierarchy
#: of large flat blocks readable while detailed areas remain visible).
OUTLINE_THRESHOLD = 32

#: Three representative images (three different content categories).
REPRESENTATIVE_IMAGES: tuple[tuple[str, str], ...] = (
    ("category_1_outdoor", "outdoor_05.png"),
    ("category_3_text_documents", "text_02.png"),
    ("category_4_low_light", "lowlight_05.png"),
)

#: Image and crop used for the reconstructed blockiness comparison figure.
#: The crop box is ``(x0, y0, x1, y1)`` in original pixel coordinates.
BLOCKINESS_EXAMPLE: tuple[str, str] = ("category_1_outdoor", "outdoor_05.png")
BLOCKINESS_EXAMPLE_CROP: tuple[int, int, int, int] = (140, 150, 350, 360)
BLOCKINESS_THRESHOLDS = [8, 16, 32, 64]

CATEGORY_LABELS = {
    "category_1_outdoor": "Outdoor",
    "category_2_indoor": "Indoor",
    "category_3_text_documents": "Text / documents",
    "category_4_low_light": "Low light",
}

CATEGORY_ORDER = list(CATEGORY_LABELS)

BASELINE_COLOR = "#6b7280"
QUADTREE_COLOR = "#1d4ed8"
SPLIT_COLOR = "#d62728"
LEAF_FLAG_COLOR = "#f59e0b"
TREE_COLOR = "#6d28d9"
LEAF_VALUE_COLOR = "#2563eb"
OVERHEAD_COLOR = "#9ca3af"
SEAM_COLOR = "#dc2626"
GRID_KW = {"color": "#9ca3af", "alpha": 0.3, "linewidth": 0.6}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID_KW["color"],
        "grid.alpha": GRID_KW["alpha"],
        "grid.linewidth": GRID_KW["linewidth"],
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

LEAF_SIZE_COLUMNS = (
    (64, "leaf_64_blocks"),
    (32, "leaf_32_blocks"),
    (16, "leaf_16_blocks"),
    (8, "leaf_8_blocks"),
    (4, "leaf_4_blocks"),
    (2, "leaf_2_blocks"),
    (1, "leaf_1_blocks"),
)


# ---------------------------------------------------------------------------
# Bitstream parsing and statistics
# ---------------------------------------------------------------------------


@dataclass
class QuadtreeInfo:
    """Counts collected while walking one or more encoded quadtree blocks."""

    split_bits: int = 0
    leaf_flag_bits: int = 0
    leaf_value_bits: int = 0
    split_nodes: int = 0
    leaf_nodes: int = 0
    single_pixel_leaves: int = 0
    leaf_size_counts: dict[int, int] = field(default_factory=dict)
    leaves: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def tree_bits(self) -> int:
        return self.split_bits + self.leaf_flag_bits


def _parse_block_into(
    bits: str,
    pos: int,
    size: int,
    row: int,
    col: int,
    info: QuadtreeInfo,
    collect_leaves: bool,
) -> int:
    """Walk one block starting at ``pos`` and accumulate counts into ``info``."""
    total = len(bits)

    # A 1x1 block stores its pixel directly in 8 bits (no flag bit).
    if size == 1:
        end = pos + 8
        if end > total:
            raise ValueError("Not enough bits to decode a single pixel.")
        value = int(bits[pos:end], 2)
        info.leaf_value_bits += 8
        info.leaf_nodes += 1
        info.single_pixel_leaves += 1
        info.leaf_size_counts[1] = info.leaf_size_counts.get(1, 0) + 1
        if collect_leaves:
            info.leaves.append((row, col, 1, value))
        return end

    if pos >= total:
        raise ValueError("Not enough bits to read a block flag.")
    flag = bits[pos]
    pos += 1

    if flag == "0":
        # Leaf: 1 flag bit + 8-bit rounded average.
        end = pos + 8
        if end > total:
            raise ValueError("Not enough bits to read a leaf value.")
        value = int(bits[pos:end], 2)
        info.leaf_flag_bits += 1
        info.leaf_value_bits += 8
        info.leaf_nodes += 1
        info.leaf_size_counts[size] = info.leaf_size_counts.get(size, 0) + 1
        if collect_leaves:
            info.leaves.append((row, col, size, value))
        return end

    if flag == "1":
        # Split: 1 flag bit followed by TL, TR, BL, BR children.
        info.split_bits += 1
        info.split_nodes += 1
        half = size // 2
        pos = _parse_block_into(bits, pos, half, row, col, info, collect_leaves)
        pos = _parse_block_into(bits, pos, half, row, col + half, info, collect_leaves)
        pos = _parse_block_into(bits, pos, half, row + half, col, info, collect_leaves)
        pos = _parse_block_into(
            bits, pos, half, row + half, col + half, info, collect_leaves
        )
        return pos

    raise ValueError(f"Invalid block flag: {flag!r}")


def parse_quadtree_block(
    bits: str,
    pos: int,
    size: int,
    row: int = 0,
    col: int = 0,
    *,
    collect_leaves: bool = False,
) -> tuple[QuadtreeInfo, int]:
    """Parse one square quadtree block and return ``(info, next_pos)``.

    This is the analysis counterpart of ``decode_block``: it walks the same
    depth-first bitstream (1 = split, 0 = leaf, 1x1 = raw 8-bit pixel) and
    records where every bit went.  ``row`` and ``col`` are the block's top-left
    coordinates in the padded image and are only needed for leaf outlines.
    """
    if not isinstance(size, int) or size <= 0 or (size & (size - 1)):
        raise ValueError("Block size must be a positive power of two.")
    if pos < 0 or pos > len(bits):
        raise ValueError("Invalid bit position.")

    info = QuadtreeInfo()
    next_pos = _parse_block_into(bits, pos, size, row, col, info, collect_leaves)
    return info, next_pos


def parse_compressed_file(
    path: str | Path, *, collect_leaves: bool = False
) -> dict:
    """Parse a ``.qtc`` file and break its on-disk bits into categories.

    The returned dictionary includes:

    * ``metadata``: decoded header fields;
    * ``total_bits``: file size on disk in bits (multiple of 8);
    * ``header_bits``, ``split_bits``, ``leaf_flag_bits``, ``leaf_value_bits``,
      ``padding_bits``: disjoint bit categories that sum to ``total_bits``;
    * block counts and leaf-size histogram;
    * ``leaves``: ``(row, col, size, value)`` tuples when requested.
    """
    path = Path(path)
    bits = read_bits(path)
    metadata, pos = decode_header(bits)
    header_bits = pos

    height = metadata["height"]
    width = metadata["width"]
    tile = metadata["tile_size"]
    padded_height = ((height + tile - 1) // tile) * tile
    padded_width = ((width + tile - 1) // tile) * tile

    info = QuadtreeInfo()
    for row_start in range(0, padded_height, tile):
        for col_start in range(0, padded_width, tile):
            pos = _parse_block_into(
                bits, pos, tile, row_start, col_start, info, collect_leaves
            )

    padding_bits = len(bits) - pos
    if not 0 <= padding_bits <= 7:
        raise ValueError(
            f"Invalid trailing bit count {padding_bits} (payload ends at {pos}, "
            f"file has {len(bits)} bits)"
        )
    if any(bit != "0" for bit in bits[pos:]):
        raise ValueError("Trailing byte-padding bits must all be zero")

    expected = header_bits + info.split_bits + info.leaf_flag_bits + info.leaf_value_bits + padding_bits
    if expected != len(bits):
        raise ValueError(f"Bit accounting mismatch: {expected} != {len(bits)}")

    result = {
        "metadata": metadata,
        "header_bits": header_bits,
        "split_bits": info.split_bits,
        "leaf_flag_bits": info.leaf_flag_bits,
        "leaf_value_bits": info.leaf_value_bits,
        "padding_bits": padding_bits,
        "total_bits": len(bits),
        "tree_bits": info.tree_bits,
        "split_nodes": info.split_nodes,
        "leaf_nodes": info.leaf_nodes,
        "single_pixel_leaves": info.single_pixel_leaves,
        "leaf_size_counts": dict(info.leaf_size_counts),
    }
    if collect_leaves:
        result["leaves"] = info.leaves
    return result


# ---------------------------------------------------------------------------
# Blockiness indicators
# ---------------------------------------------------------------------------


def build_leaf_maps(
    leaves: Sequence[tuple[int, int, int, int]], height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize leaf rectangles into a leaf-label map and leaf-size map.

    Both maps have shape ``(height, width)`` and cover only the original image
    (padding-only leaves are ignored, partially padded leaves are clipped).
    """
    labels = np.zeros((height, width), dtype=np.int32)
    sizes = np.zeros((height, width), dtype=np.uint16)

    for leaf_id, (row, col, size, _value) in enumerate(leaves, start=1):
        r0 = max(row, 0)
        c0 = max(col, 0)
        r1 = min(row + size, height)
        c1 = min(col + size, width)
        if r0 >= r1 or c0 >= c1:
            continue
        labels[r0:r1, c0:c1] = leaf_id
        sizes[r0:r1, c0:c1] = size

    if np.any(labels == 0):
        raise ValueError("Leaves do not cover every pixel of the image")
    return labels, sizes


def compute_blockiness_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    leaves: Sequence[tuple[int, int, int, int]],
) -> dict[str, float | int]:
    """Compute structural blockiness indicators for one decoded image.

    Definitions
    -----------
    * ``pixel_weighted_leaf_size``: average leaf side length seen by a random
      pixel (``sum(size^2 * size) / total_pixels``).  It grows when large
      blocks cover a large share of the picture.
    * ``large16_pixel_fraction`` / ``large32_pixel_fraction``: share of pixels
      that belong to leaves of side >= 16 / >= 32 pixels.
    * ``seam_error_jump``: mean absolute *introduced* jump across leaf
      boundaries, i.e. ``mean(|(R_a - R_b) - (O_a - O_b)|) = mean(|e_a - e_b|)``
      for every pair of horizontally/vertically adjacent pixels that lie in
      different leaves.  A flat leaf has zero error variation inside it, so
      any value here is a visible step created between two blocks.
    * ``boundary_edge_fraction``: share of all adjacent-pixel edges that cross a
      leaf boundary (how much of the image is covered by block seams).
    """
    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)
    if original.ndim != 2 or reconstructed.shape != original.shape:
        raise ValueError("original and reconstructed must be 2-D arrays of equal shape")
    height, width = original.shape
    total_pixels = height * width
    labels, sizes = build_leaf_maps(leaves, height, width)

    pixel_weighted_leaf_size = float(sizes.sum(dtype=np.float64) / total_pixels)
    large16_fraction = float(np.count_nonzero(sizes >= 16) / total_pixels)
    large32_fraction = float(np.count_nonzero(sizes >= 32) / total_pixels)
    max_leaf_size = int(sizes.max())

    horizontal_boundary = labels[:, :-1] != labels[:, 1:]
    vertical_boundary = labels[:-1, :] != labels[1:, :]
    boundary_edges = int(horizontal_boundary.sum()) + int(vertical_boundary.sum())
    total_adjacent_edges = height * max(width - 1, 0) + max(height - 1, 0) * width
    boundary_edge_fraction = (
        boundary_edges / total_adjacent_edges if total_adjacent_edges else 0.0
    )

    error = reconstructed.astype(np.int32) - original.astype(np.int32)
    seam_sum = 0.0
    if width > 1:
        jumps = np.abs(error[:, :-1] - error[:, 1:])
        seam_sum += float(jumps[horizontal_boundary].sum())
    if height > 1:
        jumps = np.abs(error[:-1, :] - error[1:, :])
        seam_sum += float(jumps[vertical_boundary].sum())
    seam_error_jump = seam_sum / boundary_edges if boundary_edges else 0.0

    return {
        "seam_error_jump": seam_error_jump,
        "boundary_edges": boundary_edges,
        "total_adjacent_edges": total_adjacent_edges,
        "boundary_edge_fraction": boundary_edge_fraction,
        "pixel_weighted_leaf_size": pixel_weighted_leaf_size,
        "large16_pixel_fraction": large16_fraction,
        "large32_pixel_fraction": large32_fraction,
        "max_leaf_size": max_leaf_size,
        "max_abs_error": int(np.max(np.abs(error))),
    }


def build_outline_segments(
    leaves: Sequence[tuple[int, int, int, int]], height: int, width: int
) -> list[list[tuple[float, float]]]:
    """Return unique leaf-border line segments clipped to the original image.

    Pixel centers are at integer coordinates, so pixel ``(row, col)`` occupies
    ``[col - 0.5, col + 0.5] x [row - 0.5, row + 0.5]`` (matching ``imshow``).
    """
    segments: set[tuple[float, float, float, float]] = set()
    for row, col, size, _value in leaves:
        r0 = max(row, 0)
        c0 = max(col, 0)
        r1 = min(row + size, height)
        c1 = min(col + size, width)
        if r0 >= r1 or c0 >= c1:
            continue
        x0, x1 = c0 - 0.5, c1 - 0.5
        y0, y1 = r0 - 0.5, r1 - 0.5
        segments.add((x0, y0, x1, y0))
        segments.add((x0, y1, x1, y1))
        segments.add((x0, y0, x0, y1))
        segments.add((x1, y0, x1, y1))
    return [[(x0, y0), (x1, y1)] for x0, y0, x1, y1 in sorted(segments)]


# ---------------------------------------------------------------------------
# Dataset evaluation and aggregation
# ---------------------------------------------------------------------------


def _pct(part: float, whole: float) -> float:
    """Return ``part`` as a percentage of ``whole`` (0 when whole is 0)."""
    return 100.0 * part / whole if whole else 0.0


def _bit_breakdown_fields(
    header_bits: int,
    split_bits: int,
    leaf_flag_bits: int,
    leaf_value_bits: int,
    padding_bits: int,
) -> dict[str, float | int]:
    """Return bit totals and percentages that add up to 100% of the file."""
    tree_bits = split_bits + leaf_flag_bits
    total = header_bits + tree_bits + leaf_value_bits + padding_bits
    return {
        "header_bits": header_bits,
        "split_bits": split_bits,
        "leaf_flag_bits": leaf_flag_bits,
        "leaf_value_bits": leaf_value_bits,
        "padding_bits": padding_bits,
        "tree_bits": tree_bits,
        "split_bit_pct": round(_pct(split_bits, total), 6),
        "leaf_flag_pct": round(_pct(leaf_flag_bits, total), 6),
        "leaf_value_pct": round(_pct(leaf_value_bits, total), 6),
        "header_pct": round(_pct(header_bits, total), 6),
        "padding_pct": round(_pct(padding_bits, total), 6),
        "tree_bit_pct": round(_pct(tree_bits, total), 6),
    }


def _load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a 2-D uint8 grayscale array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def evaluate_quadtree(
    dataset: Sequence[tuple[str, str, np.ndarray]] | None = None,
    settings: Sequence[int] | None = None,
    compressed_dir: str | Path = COMPRESSED_DIR,
    reconstructed_dir: str | Path = RECONSTRUCTED_DIR,
) -> list[dict]:
    """Compress, decode, and analyze the dataset for every threshold.

    Real ``.qtc`` files and decoded PNG reconstructions are written to disk.
    Every size used for CR is ``file.stat().st_size * 8``.  Returns one record
    per ``(setting, image)`` with CR, RMSE, exact bit accounting, leaf-size
    counts, and blockiness indicators.
    """
    if dataset is None:
        dataset = load_processed_dataset(PROCESSED_DIR)
    if settings is None:
        settings = SETTINGS

    compressed_dir = Path(compressed_dir)
    reconstructed_dir = Path(reconstructed_dir)
    records: list[dict] = []

    for setting in settings:
        for category, filename, image in dataset:
            image = np.asarray(image, dtype=np.uint8)
            if image.ndim != 2:
                raise ValueError(f"{category}/{filename} is not a 2-D grayscale image")
            height, width = image.shape
            pixels = int(image.size)
            original_bits = 8 * pixels

            stem = Path(filename).stem
            qtc_rel = Path(category) / f"{stem}_t{setting}.qtc"
            recon_rel = Path(category) / f"{stem}_t{setting}.png"
            qtc_path = compressed_dir / qtc_rel
            recon_path = reconstructed_dir / recon_rel

            encode_image(image, qtc_path, setting)
            disk_bits = qtc_path.stat().st_size * 8

            reconstructed = decode_image(qtc_path)
            if reconstructed.shape != image.shape or reconstructed.dtype != np.uint8:
                raise RuntimeError(
                    f"Decoded {category}/{filename} at T={setting} has wrong "
                    f"shape/dtype: {reconstructed.shape}, {reconstructed.dtype}"
                )
            recon_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(reconstructed).save(recon_path)

            analysis = parse_compressed_file(qtc_path, collect_leaves=True)
            if analysis["total_bits"] != disk_bits:
                raise RuntimeError("Parsed bit count does not match on-disk file size")
            meta = analysis["metadata"]
            if (meta["height"], meta["width"], meta["threshold"]) != (
                height,
                width,
                setting,
            ):
                raise RuntimeError(f"Header mismatch in {qtc_path}")

            diff = image.astype(np.int32) - reconstructed.astype(np.int32)
            sse = float(np.sum(diff * diff))
            rmse = math.sqrt(sse / pixels)
            cr = original_bits / disk_bits

            bits = _bit_breakdown_fields(
                analysis["header_bits"],
                analysis["split_bits"],
                analysis["leaf_flag_bits"],
                analysis["leaf_value_bits"],
                analysis["padding_bits"],
            )
            leaves = analysis["leaves"]
            blockiness = compute_blockiness_metrics(image, reconstructed, leaves)

            record: dict = {
                "setting": int(setting),
                "category": category,
                "filename": filename,
                "pixels": pixels,
                "original_bits": original_bits,
                "file_bytes": disk_bits // 8,
                "file_bits": disk_bits,
                "cr": round(cr, 6),
                "sse": round(sse, 6),
                "rmse": round(rmse, 6),
            }
            record.update(bits)
            record.update(
                {
                    "split_nodes": analysis["split_nodes"],
                    "leaf_nodes": analysis["leaf_nodes"],
                    "single_pixel_leaves": analysis["single_pixel_leaves"],
                }
            )
            for size, column in LEAF_SIZE_COLUMNS:
                record[column] = int(analysis["leaf_size_counts"].get(size, 0))
            record.update(
                {
                    "seam_error_jump": round(blockiness["seam_error_jump"], 6),
                    "boundary_edges": blockiness["boundary_edges"],
                    "total_adjacent_edges": blockiness["total_adjacent_edges"],
                    "boundary_edge_fraction": round(
                        blockiness["boundary_edge_fraction"], 6
                    ),
                    "pixel_weighted_leaf_size": round(
                        blockiness["pixel_weighted_leaf_size"], 6
                    ),
                    "large16_pixel_fraction": round(
                        blockiness["large16_pixel_fraction"], 6
                    ),
                    "large32_pixel_fraction": round(
                        blockiness["large32_pixel_fraction"], 6
                    ),
                    "max_leaf_size": blockiness["max_leaf_size"],
                    "max_abs_error": blockiness["max_abs_error"],
                }
            )
            records.append(record)

    return records


def _new_accumulator() -> dict:
    return {
        "images": 0,
        "total_pixels": 0,
        "original_bits": 0,
        "file_bits": 0,
        "sse": 0.0,
        "worst_file": "",
        "worst_rmse": -1.0,
        "header_bits": 0,
        "split_bits": 0,
        "leaf_flag_bits": 0,
        "leaf_value_bits": 0,
        "padding_bits": 0,
        "split_nodes": 0,
        "leaf_nodes": 0,
        "single_pixel_leaves": 0,
        "seam_weighted_sum": 0.0,
        "boundary_edges": 0,
        "total_adjacent_edges": 0,
        "pwl_sum": 0.0,
        "large16_sum": 0.0,
        "large32_sum": 0.0,
        "max_leaf_size": 0,
        "max_abs_error": 0,
    }


def _accumulate_record(acc: dict, record: dict) -> None:
    pixels = int(record["pixels"])
    acc["images"] += 1
    acc["total_pixels"] += pixels
    acc["original_bits"] += int(record["original_bits"])
    acc["file_bits"] += int(record["file_bits"])
    acc["sse"] += float(record["sse"])

    if float(record["rmse"]) > acc["worst_rmse"]:
        acc["worst_rmse"] = float(record["rmse"])
        acc["worst_file"] = f"{record['category']}/{record['filename']}"

    for key in (
        "header_bits",
        "split_bits",
        "leaf_flag_bits",
        "leaf_value_bits",
        "padding_bits",
        "split_nodes",
        "leaf_nodes",
        "single_pixel_leaves",
        "boundary_edges",
        "total_adjacent_edges",
    ):
        acc[key] += int(record[key])

    acc["seam_weighted_sum"] += float(record["seam_error_jump"]) * int(
        record["boundary_edges"]
    )
    acc["pwl_sum"] += float(record["pixel_weighted_leaf_size"]) * pixels
    acc["large16_sum"] += float(record["large16_pixel_fraction"]) * pixels
    acc["large32_sum"] += float(record["large32_pixel_fraction"]) * pixels
    acc["max_leaf_size"] = max(acc["max_leaf_size"], int(record["max_leaf_size"]))
    acc["max_abs_error"] = max(acc["max_abs_error"], int(record["max_abs_error"]))


def _finalize_accumulator(
    acc: dict, setting: int, category: str | None
) -> dict:
    pixels = acc["total_pixels"]
    file_bits = acc["file_bits"]
    row: dict = {"setting": int(setting)}
    if category is not None:
        row["category"] = category
    row.update(
        {
            "images": acc["images"],
            "total_pixels": pixels,
            "original_bits": acc["original_bits"],
            "file_bytes": file_bits // 8,
            "file_bits": file_bits,
            "cr": round(acc["original_bits"] / file_bits, 6),
            "rmse": round(math.sqrt(acc["sse"] / pixels), 6),
            "worst_file": acc["worst_file"],
            "worst_rmse": round(acc["worst_rmse"], 6),
        }
    )
    row.update(
        _bit_breakdown_fields(
            acc["header_bits"],
            acc["split_bits"],
            acc["leaf_flag_bits"],
            acc["leaf_value_bits"],
            acc["padding_bits"],
        )
    )
    row.update(
        {
            "split_nodes": acc["split_nodes"],
            "leaf_nodes": acc["leaf_nodes"],
            "single_pixel_leaves": acc["single_pixel_leaves"],
            "pixel_weighted_leaf_size": round(acc["pwl_sum"] / pixels, 6),
            "large16_pixel_fraction": round(acc["large16_sum"] / pixels, 6),
            "large32_pixel_fraction": round(acc["large32_sum"] / pixels, 6),
            "max_leaf_size": acc["max_leaf_size"],
            "seam_error_jump": round(
                acc["seam_weighted_sum"] / acc["boundary_edges"], 6
            )
            if acc["boundary_edges"]
            else 0.0,
            "boundary_edge_fraction": round(
                acc["boundary_edges"] / acc["total_adjacent_edges"], 6
            )
            if acc["total_adjacent_edges"]
            else 0.0,
            "max_abs_error": acc["max_abs_error"],
        }
    )
    return row


def aggregate_overall(records: Sequence[dict]) -> list[dict]:
    """Aggregate per-image records into one row per threshold (whole dataset)."""
    groups: dict[int, dict] = {}
    for record in records:
        key = int(record["setting"])
        acc = groups.setdefault(key, _new_accumulator())
        _accumulate_record(acc, record)
    return [
        _finalize_accumulator(acc, setting, None)
        for setting, acc in groups.items()
    ]


def aggregate_by_category(records: Sequence[dict]) -> list[dict]:
    """Aggregate per-image records into one row per ``(threshold, category)``."""
    groups: dict[tuple[int, str], dict] = {}
    for record in records:
        key = (int(record["setting"]), record["category"])
        acc = groups.setdefault(key, _new_accumulator())
        _accumulate_record(acc, record)
    return [
        _finalize_accumulator(acc, setting, category)
        for (setting, category), acc in groups.items()
    ]


# ---------------------------------------------------------------------------
# CSV tables
# ---------------------------------------------------------------------------


def write_csv(path: str | Path, rows: Sequence[dict]) -> None:
    """Write a non-empty list of dictionaries as a CSV file."""
    path = Path(path)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_bit_breakdown_rows(rows: Sequence[dict]) -> list[dict]:
    """Build compact bit-share tables from overall or per-category rows."""
    out: list[dict] = []
    for row in rows:
        tree_bits = int(row["split_bits"]) + int(row["leaf_flag_bits"])
        item: dict = {"setting": int(row["setting"])}
        if "category" in row:
            item["category"] = row["category"]
        item.update(
            {
                "images": int(row["images"]),
                "file_bits": int(row["file_bits"]),
                "header_bits": int(row["header_bits"]),
                "split_bits": int(row["split_bits"]),
                "leaf_flag_bits": int(row["leaf_flag_bits"]),
                "leaf_value_bits": int(row["leaf_value_bits"]),
                "padding_bits": int(row["padding_bits"]),
                "tree_bits": tree_bits,
                "split_bit_pct": round(_pct(row["split_bits"], row["file_bits"]), 6),
                "leaf_flag_pct": round(
                    _pct(row["leaf_flag_bits"], row["file_bits"]), 6
                ),
                "leaf_value_pct": round(
                    _pct(row["leaf_value_bits"], row["file_bits"]), 6
                ),
                "header_pct": round(_pct(row["header_bits"], row["file_bits"]), 6),
                "padding_pct": round(_pct(row["padding_bits"], row["file_bits"]), 6),
                "tree_bit_pct": round(_pct(tree_bits, row["file_bits"]), 6),
                "split_nodes": int(row["split_nodes"]),
                "leaf_nodes": int(row["leaf_nodes"]),
                "single_pixel_leaves": int(row["single_pixel_leaves"]),
                "split_share_of_tree_pct": round(
                    _pct(row["split_bits"], tree_bits), 6
                ),
                "leaf_flag_share_of_tree_pct": round(
                    _pct(row["leaf_flag_bits"], tree_bits), 6
                ),
            }
        )
        out.append(item)
    return out


def make_blockiness_rows(rows: Sequence[dict]) -> list[dict]:
    """Extract the blockiness / RMSE table from overall or category rows."""
    out: list[dict] = []
    for row in rows:
        item: dict = {"setting": int(row["setting"])}
        if "category" in row:
            item["category"] = row["category"]
        item.update(
            {
                "images": int(row["images"]),
                "total_pixels": int(row["total_pixels"]),
                "cr": row["cr"],
                "rmse": row["rmse"],
                "seam_error_jump": row["seam_error_jump"],
                "boundary_edge_fraction": row["boundary_edge_fraction"],
                "pixel_weighted_leaf_size": row["pixel_weighted_leaf_size"],
                "large16_pixel_fraction": row["large16_pixel_fraction"],
                "large32_pixel_fraction": row["large32_pixel_fraction"],
                "max_leaf_size": row["max_leaf_size"],
                "max_abs_error": row["max_abs_error"],
            }
        )
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Rate-distortion curves
# ---------------------------------------------------------------------------


def _save_figure(fig: plt.Figure, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _rd_limits(
    baseline_rows: Sequence[dict], quadtree_rows: Sequence[dict]
) -> tuple[tuple[float, float], tuple[float, float]]:
    xs = [float(r["cr"]) for r in baseline_rows] + [
        float(r["cr"]) for r in quadtree_rows
    ]
    ys = [float(r["rmse"]) for r in baseline_rows] + [
        float(r["rmse"]) for r in quadtree_rows
    ]
    xmin, xmax = min(xs), max(xs)
    ymax = max(ys)
    left = max(0.0, min(xmin * 0.85, xmin - 0.25))
    right = xmax + (xmax - xmin) * 0.16 + 0.25
    top = ymax * 1.12 if ymax > 0 else 1.0
    return (left, right), (0.0, top)


_BASELINE_LABEL_OFFSETS = {
    1: (-30, 7),
    2: (9, 6),
    3: (9, 7),
    4: (9, 8),
    5: (9, 10),
    6: (9, 12),
    7: (-33, 9),
}


def _plot_rd_on_axis(
    ax: plt.Axes,
    baseline_rows: Sequence[dict],
    quadtree_rows: Sequence[dict],
    *,
    annotate: bool = True,
    legend: bool = True,
) -> None:
    baseline = sorted(baseline_rows, key=lambda r: float(r["cr"]))
    quadtree = sorted(quadtree_rows, key=lambda r: float(r["cr"]))

    ax.plot(
        [float(r["cr"]) for r in baseline],
        [float(r["rmse"]) for r in baseline],
        color=BASELINE_COLOR,
        linestyle="--",
        marker="s",
        markersize=5.5,
        linewidth=1.6,
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="Uniform quantizer baseline (k = 1–7)",
        zorder=2,
    )
    ax.plot(
        [float(r["cr"]) for r in quadtree],
        [float(r["rmse"]) for r in quadtree],
        color=QUADTREE_COLOR,
        linestyle="-",
        marker="o",
        markersize=6.5,
        linewidth=2.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Quadtree (thresholds T = 0–64)",
        zorder=3,
    )

    if annotate:
        for row in baseline:
            k = int(row["k"])
            dx, dy = _BASELINE_LABEL_OFFSETS.get(k, (6, 5))
            ax.annotate(
                f"k={k}",
                (float(row["cr"]), float(row["rmse"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                color=BASELINE_COLOR,
                fontweight="semibold",
            )
        for row in quadtree:
            setting = int(row["setting"])
            dx, dy = (-34, 6) if setting == 0 else (6, 5)
            ax.annotate(
                f"T={setting}",
                (float(row["cr"]), float(row["rmse"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                color=QUADTREE_COLOR,
                fontweight="semibold",
            )

    ax.set_xlabel("Compression ratio CR (8 × pixels / file bits)")
    ax.set_ylabel("RMSE (gray levels)")
    if legend:
        ax.legend(loc="upper left", fontsize=8.8)


def _add_rd_note(ax: plt.Axes) -> None:
    ax.text(
        0.985,
        0.02,
        "better: lower / further left",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#4b5563",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
    )


def plot_rd_curve_overall(
    quadtree_overall: Sequence[dict],
    baseline_overall: Sequence[dict],
    output_path: str | Path,
) -> Path:
    """Plot the whole-dataset RD curve: quadtree vs uniform quantizer."""
    fig, ax = plt.subplots(figsize=(8.8, 5.9))
    _plot_rd_on_axis(ax, baseline_overall, quadtree_overall, annotate=True)
    xlim, ylim = _rd_limits(baseline_overall, quadtree_overall)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    images = int(quadtree_overall[0]["images"])
    ax.set_title(
        f"Rate–distortion: quadtree vs uniform quantizer — whole dataset ({images} images)",
        fontweight="bold",
    )
    _add_rd_note(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def _category_list(
    quadtree_by_category: Sequence[dict],
    categories: Sequence[str] | None,
) -> list[str]:
    if categories is not None:
        return list(categories)
    present = {row["category"] for row in quadtree_by_category}
    ordered = [cat for cat in CATEGORY_ORDER if cat in present]
    ordered += sorted(present - set(ordered))
    return ordered


def plot_rd_curves_by_category(
    quadtree_by_category: Sequence[dict],
    baseline_by_category: Sequence[dict],
    output_path: str | Path,
    categories: Sequence[str] | None = None,
) -> Path:
    """Plot a 2x2 panel of category RD curves with a shared RMSE axis."""
    cats = _category_list(quadtree_by_category, categories)
    # Each category gets its own CR range (low-light reaches much higher CR),
    # while the RMSE axis is shared so distortion levels stay comparable.
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.9), sharey=True)
    flat_axes = list(axes.flat)

    all_baseline: list[dict] = []
    all_quadtree: list[dict] = []
    for ax, category in zip(flat_axes, cats):
        baseline = [r for r in baseline_by_category if r["category"] == category]
        quadtree = [r for r in quadtree_by_category if r["category"] == category]
        all_baseline.extend(baseline)
        all_quadtree.extend(quadtree)
        _plot_rd_on_axis(
            ax, baseline, quadtree, annotate=False, legend=False
        )
        local_xlim, _ = _rd_limits(baseline, quadtree)
        ax.set_xlim(*local_xlim)
        images = int(quadtree[0]["images"]) if quadtree else 0
        label = CATEGORY_LABELS.get(category, category)
        ax.set_title(f"{label} ({images} images)", fontweight="semibold")
        if ax in flat_axes[:2]:
            ax.set_xlabel("")
        if ax not in (flat_axes[0], flat_axes[2]):
            ax.set_ylabel("")

    _, global_ylim = _rd_limits(all_baseline, all_quadtree)
    for idx, ax in enumerate(flat_axes):
        if idx >= len(cats):
            ax.set_visible(False)
            continue
        ax.set_ylim(*global_ylim)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Rate–distortion by image category (each category vs uniform quantizer)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.supylabel("RMSE (gray levels)", x=0.015)
    fig.tight_layout(rect=(0.025, 0.0, 1.0, 0.90))
    return _save_figure(fig, output_path)


def plot_rd_curves_individual_categories(
    quadtree_by_category: Sequence[dict],
    baseline_by_category: Sequence[dict],
    figures_dir: str | Path,
    categories: Sequence[str] | None = None,
) -> list[Path]:
    """Save one annotated RD curve per category as a standalone figure."""
    figures_dir = Path(figures_dir)
    cats = _category_list(quadtree_by_category, categories)
    paths: list[Path] = []
    for category in cats:
        baseline = [r for r in baseline_by_category if r["category"] == category]
        quadtree = [r for r in quadtree_by_category if r["category"] == category]
        fig, ax = plt.subplots(figsize=(8.6, 5.7))
        _plot_rd_on_axis(ax, baseline, quadtree, annotate=True)
        xlim, ylim = _rd_limits(baseline, quadtree)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        images = int(quadtree[0]["images"]) if quadtree else 0
        label = CATEGORY_LABELS.get(category, category)
        ax.set_title(
            f"Rate–distortion — {label} ({images} images, {category})",
            fontweight="bold",
        )
        _add_rd_note(ax)
        fig.tight_layout()
        paths.append(_save_figure(fig, figures_dir / f"rd_curve_{category}.png"))
    return paths


# ---------------------------------------------------------------------------
# Split / leaf bit-share plots
# ---------------------------------------------------------------------------


def _stacked_bit_bars(
    ax: plt.Axes, rows: Sequence[dict], *, annotate_flags: bool = True
) -> None:
    rows = sorted(rows, key=lambda r: int(r["setting"]))
    xs = np.arange(len(rows))
    split = np.array([float(r["split_bit_pct"]) for r in rows])
    leaf_flag = np.array([float(r["leaf_flag_pct"]) for r in rows])
    leaf_value = np.array([float(r["leaf_value_pct"]) for r in rows])
    overhead = np.array(
        [float(r["header_pct"]) + float(r["padding_pct"]) for r in rows]
    )
    settings = [int(r["setting"]) for r in rows]

    bottom = np.zeros(len(rows))
    for values, label, color in (
        (split, "Split flag bits (1 = split)", SPLIT_COLOR),
        (leaf_flag, "Leaf flag bits (0 = leaf)", LEAF_FLAG_COLOR),
        (leaf_value, "Leaf value bits (8-bit averages / pixels)", LEAF_VALUE_COLOR),
        (overhead, "Header (72 bits) + byte padding", OVERHEAD_COLOR),
    ):
        ax.bar(
            xs,
            values,
            bottom=bottom,
            width=0.62,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=label,
        )
        bottom += values

    if annotate_flags:
        for x, row, tree in zip(xs, rows, split + leaf_flag):
            ax.text(
                x,
                tree + 2.2,
                f"{tree:.1f}% flags",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="white",
                fontweight="semibold",
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([f"T={s}" for s in settings])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Threshold T")


def plot_bit_breakdown_overall(
    overall_rows: Sequence[dict], output_path: str | Path
) -> Path:
    """Plot overall 100% stacked bit shares and zoomed tree-flag shares."""
    rows = sorted(overall_rows, key=lambda r: int(r["setting"]))
    settings = [int(r["setting"]) for r in rows]
    split = [float(r["split_bit_pct"]) for r in rows]
    leaf_flag = [float(r["leaf_flag_pct"]) for r in rows]
    tree = [float(r["tree_bit_pct"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    _stacked_bit_bars(ax1, rows)
    ax1.set_ylabel("Share of on-disk file bits (%)")
    ax1.set_title("(a) Where every file bit goes (100% stacked)", fontweight="semibold")

    ax2.plot(
        settings,
        split,
        color=SPLIT_COLOR,
        marker="o",
        linewidth=2.0,
        markersize=6,
        label="Split flag bits",
    )
    ax2.plot(
        settings,
        leaf_flag,
        color=LEAF_FLAG_COLOR,
        marker="s",
        linewidth=2.0,
        markersize=6,
        label="Leaf flag bits",
    )
    ax2.plot(
        settings,
        tree,
        color=TREE_COLOR,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        markersize=6.5,
        label="All tree flags (split + leaf)",
    )

    for series_index, (values, color, dy, va) in enumerate(
        (
            (split, SPLIT_COLOR, 6, "bottom"),
            (leaf_flag, LEAF_FLAG_COLOR, -7, "top"),
            (tree, TREE_COLOR, 6, "bottom"),
        )
    ):
        for x, y in zip(settings, values):
            point_dy, point_va = dy, va
            # The T=0 leaf-flag share is tiny; label it above the point so it
            # stays inside the axes instead of sitting on the x-axis.
            if series_index == 1 and y < 0.6:
                point_dy, point_va = 6, "bottom"
            ax2.annotate(
                f"{y:.2f}%",
                (x, y),
                xytext=(0, point_dy),
                textcoords="offset points",
                ha="center",
                va=point_va,
                fontsize=7.8,
                color=color,
                fontweight="semibold",
            )

    ax2.set_xticks(settings)
    ax2.set_xlim(min(settings) - 5, max(settings) + 5)
    ax2.set_ylim(0, max(max(tree) * 1.28, 1.0))
    ax2.set_xlabel("Threshold T")
    ax2.set_ylabel("Share of on-disk file bits (%)")
    ax2.set_title("(b) Split / leaf flag share vs threshold", fontweight="semibold")
    ax2.legend(loc="best", fontsize=8.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle(
        "Bit breakdown of the quadtree files (whole dataset)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.94))
    return _save_figure(fig, output_path)


def plot_bit_breakdown_by_category(
    by_category_rows: Sequence[dict],
    output_path: str | Path,
    categories: Sequence[str] | None = None,
) -> Path:
    """Plot 100% stacked bit breakdowns for each image category."""
    cats = _category_list(by_category_rows, categories)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8), sharey=True)
    flat_axes = list(axes.flat)

    first_handles = None
    first_labels = None
    for ax, category in zip(flat_axes, cats):
        rows = [r for r in by_category_rows if r["category"] == category]
        _stacked_bit_bars(ax, rows, annotate_flags=True)
        images = int(rows[0]["images"]) if rows else 0
        label = CATEGORY_LABELS.get(category, category)
        ax.set_title(f"{label} ({images} images)", fontweight="semibold")
        if first_handles is None:
            first_handles, first_labels = ax.get_legend_handles_labels()
    for idx, ax in enumerate(flat_axes):
        if idx >= len(cats):
            ax.set_visible(False)
        elif idx < 2:
            ax.set_xlabel("")

    if first_handles is not None and first_labels is not None:
        fig.legend(
            first_handles,
            first_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=4,
            frameon=False,
            fontsize=8.8,
        )
    fig.suptitle(
        "Bit breakdown of quadtree files by image category",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return _save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# Quadtree leaf-outline visualizations
# ---------------------------------------------------------------------------


def plot_quadtree_outlines(
    processed_dir: str | Path = PROCESSED_DIR,
    compressed_dir: str | Path = COMPRESSED_DIR,
    reconstructed_dir: str | Path = RECONSTRUCTED_DIR,
    figures_dir: str | Path = FIGURES_DIR,
    selections: Sequence[tuple[str, str]] = REPRESENTATIVE_IMAGES,
    threshold: int = OUTLINE_THRESHOLD,
) -> list[Path]:
    """Draw leaf-block outlines on three representative images.

    Produces ``quadtree_outlines.png`` (three originals with leaf boundaries)
    plus one ``quadtree_outline_<stem>.png`` per image comparing the outlined
    original with its decoded reconstruction at the same threshold.
    """
    processed_dir = Path(processed_dir)
    compressed_dir = Path(compressed_dir)
    reconstructed_dir = Path(reconstructed_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[dict] = []
    for category, filename in selections:
        stem = Path(filename).stem
        original = _load_gray(processed_dir / category / filename)
        qtc_path = compressed_dir / category / f"{stem}_t{threshold}.qtc"
        recon_path = reconstructed_dir / category / f"{stem}_t{threshold}.png"
        if not qtc_path.exists():
            raise FileNotFoundError(
                f"Compressed file not found: {qtc_path}. Run evaluate_quadtree first."
            )
        if not recon_path.exists():
            raise FileNotFoundError(
                f"Reconstruction not found: {recon_path}. Run evaluate_quadtree first."
            )
        recon = _load_gray(recon_path)
        analysis = parse_compressed_file(qtc_path, collect_leaves=True)
        leaves = analysis["leaves"]
        height, width = original.shape
        diff = original.astype(np.int32) - recon.astype(np.int32)
        rmse = math.sqrt(float(np.mean(diff * diff)))
        cr = 8.0 * original.size / analysis["total_bits"]
        visible_leaves = sum(
            1
            for row, col, size, _value in leaves
            if row < height and col < width
        )
        prepared.append(
            {
                "category": category,
                "filename": filename,
                "stem": stem,
                "label": CATEGORY_LABELS.get(category, category),
                "original": original,
                "recon": recon,
                "segments": build_outline_segments(leaves, height, width),
                "visible_leaves": visible_leaves,
                "cr": cr,
                "rmse": rmse,
            }
        )

    paths: list[Path] = []

    # Combined figure: the three originals with outlines.
    count = len(prepared)
    fig, axes = plt.subplots(1, count, figsize=(5.2 * count, 7.8), squeeze=False)
    for ax, item in zip(axes[0], prepared):
        height, width = item["original"].shape
        ax.imshow(
            item["original"], cmap="gray", vmin=0, vmax=255, interpolation="nearest"
        )
        ax.add_collection(
            LineCollection(
                item["segments"], colors="#ff2d55", linewidths=0.55, alpha=0.9
            )
        )
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.set_title(
            f"{item['label']} — {item['filename']}\n"
            f"{item['visible_leaves']:,} leaves | CR {item['cr']:.2f} | "
            f"RMSE {item['rmse']:.2f}",
            fontsize=9.5,
        )
        ax.axis("off")
    fig.suptitle(
        f"Quadtree leaf outlines at threshold T = {threshold} on three representative images",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths.append(_save_figure(fig, figures_dir / "quadtree_outlines.png"))

    # Individual figures: outlined original beside its decoded reconstruction.
    for item in prepared:
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.2, 7.0))
        height, width = item["original"].shape
        ax_left.imshow(
            item["original"], cmap="gray", vmin=0, vmax=255, interpolation="nearest"
        )
        ax_left.add_collection(
            LineCollection(
                item["segments"], colors="#ff2d55", linewidths=0.55, alpha=0.9
            )
        )
        ax_left.set_xlim(-0.5, width - 0.5)
        ax_left.set_ylim(height - 0.5, -0.5)
        ax_left.set_title(
            f"Original + leaf outlines ({item['visible_leaves']:,} leaves)",
            fontsize=10,
        )
        ax_left.axis("off")

        ax_right.imshow(
            item["recon"], cmap="gray", vmin=0, vmax=255, interpolation="nearest"
        )
        ax_right.set_title(
            f"Decoded reconstruction\nCR {item['cr']:.2f} | RMSE {item['rmse']:.2f}",
            fontsize=10,
        )
        ax_right.axis("off")
        fig.suptitle(
            f"{item['label']}: {item['filename']} — quadtree blocks at T = {threshold}",
            fontsize=13.5,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        paths.append(
            _save_figure(
                fig, figures_dir / f"quadtree_outline_{item['stem']}.png"
            )
        )

    return paths


# ---------------------------------------------------------------------------
# Blockiness vs RMSE analysis plots
# ---------------------------------------------------------------------------


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size < 2 or np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return float("nan")
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def plot_blockiness_summary(
    overall_rows: Sequence[dict],
    per_image_rows: Sequence[dict],
    output_path: str | Path,
) -> Path:
    """Plot threshold trends plus the per-image RMSE vs seam-jump scatter."""
    rows = sorted(overall_rows, key=lambda r: int(r["setting"]))
    thresholds = [int(r["setting"]) for r in rows]
    rmse = [float(r["rmse"]) for r in rows]
    seam = [float(r["seam_error_jump"]) for r in rows]
    pwl = [float(r["pixel_weighted_leaf_size"]) for r in rows]
    large16 = [100.0 * float(r["large16_pixel_fraction"]) for r in rows]

    img_rmse = [float(r["rmse"]) for r in per_image_rows]
    img_seam = [float(r["seam_error_jump"]) for r in per_image_rows]
    img_t = [int(r["setting"]) for r in per_image_rows]
    r_value = _pearson(img_rmse, img_seam)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.2))

    # (a) RMSE and introduced seam jump vs threshold.
    ax1.plot(
        thresholds,
        rmse,
        color=QUADTREE_COLOR,
        marker="o",
        linewidth=2.1,
        markersize=6,
        label="RMSE (gray levels)",
    )
    ax1.set_xlabel("Threshold T")
    ax1.set_ylabel("RMSE (gray levels)", color=QUADTREE_COLOR)
    ax1.tick_params(axis="y", labelcolor=QUADTREE_COLOR)
    ax1.set_xticks(thresholds)
    ax1.set_ylim(0, max(rmse) * 1.18 if max(rmse) > 0 else 1)
    ax1.set_title("(a) RMSE and seam jump grow with T", fontweight="semibold")

    ax1b = ax1.twinx()
    ax1b.plot(
        thresholds,
        seam,
        color=SEAM_COLOR,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=6,
        label="Introduced seam jump (gray levels)",
    )
    ax1b.set_ylabel("Seam jump at leaf edges (gray levels)", color=SEAM_COLOR)
    ax1b.tick_params(axis="y", labelcolor=SEAM_COLOR)
    ax1b.set_ylim(0, max(seam) * 1.22 if max(seam) > 0 else 1)
    ax1b.grid(False)
    for x, y in zip(thresholds, rmse):
        ax1.annotate(
            f"{y:.2f}",
            (x, y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=QUADTREE_COLOR,
            fontweight="semibold",
        )
    for x, y in zip(thresholds, seam):
        ax1b.annotate(
            f"{y:.2f}",
            (x, y),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=SEAM_COLOR,
            fontweight="semibold",
        )
    lines = ax1.get_lines() + ax1b.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left", fontsize=8)

    # (b) Per-image RMSE vs introduced seam jump.
    scatter = ax2.scatter(
        img_rmse,
        img_seam,
        c=img_t,
        cmap="viridis",
        s=42,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.5,
    )
    if len(img_rmse) >= 2 and np.ptp(img_rmse) > 0:
        slope, intercept = np.polyfit(img_rmse, img_seam, 1)
        x_line = np.linspace(min(img_rmse), max(img_rmse), 100)
        ax2.plot(
            x_line,
            slope * x_line + intercept,
            color="#111827",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
        )
    cbar = fig.colorbar(scatter, ax=ax2, pad=0.02)
    cbar.set_label("Threshold T")
    cbar.set_ticks(sorted(set(img_t)))
    ax2.set_xlabel("Per-image RMSE (gray levels)")
    ax2.set_ylabel("Introduced seam jump (gray levels)")
    ax2.set_title(
        f"(b) Per-image RMSE vs seam jump (r = {r_value:.2f})",
        fontweight="semibold",
    )
    ax2.grid(True, alpha=0.25)

    # (c) Leaf structure vs threshold.
    ax3.plot(
        thresholds,
        pwl,
        color="#047857",
        marker="o",
        linewidth=2.1,
        markersize=6,
        label="Pixel-weighted mean leaf side (px)",
    )
    ax3.set_xlabel("Threshold T")
    ax3.set_ylabel("Mean leaf side per pixel (px)", color="#047857")
    ax3.tick_params(axis="y", labelcolor="#047857")
    ax3.set_xticks(thresholds)
    ax3.set_ylim(0, max(pwl) * 1.18 if max(pwl) > 0 else 1)
    ax3.set_title("(c) Leaf structure vs threshold", fontweight="semibold")

    ax3b = ax3.twinx()
    ax3b.plot(
        thresholds,
        large16,
        color="#c2410c",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=6,
        label="Pixels in leaves ≥ 16 px (%)",
    )
    ax3b.set_ylabel("Pixels in leaves ≥ 16 px (%)", color="#c2410c")
    ax3b.tick_params(axis="y", labelcolor="#c2410c")
    ax3b.set_ylim(0, max(max(large16) * 1.22, 1.0))
    ax3b.grid(False)
    lines = ax3.get_lines() + ax3b.get_lines()
    ax3.legend(lines, [line.get_label() for line in lines], loc="upper left", fontsize=8)

    fig.suptitle(
        "Blockiness vs RMSE: thresholds, introduced seams, and leaf structure",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(fig, output_path)


def plot_blockiness_examples(
    per_image_rows: Sequence[dict],
    processed_dir: str | Path,
    reconstructed_dir: str | Path,
    output_path: str | Path,
    *,
    example: tuple[str, str] = BLOCKINESS_EXAMPLE,
    thresholds: Sequence[int] = BLOCKINESS_THRESHOLDS,
    crop_box: tuple[int, int, int, int] = BLOCKINESS_EXAMPLE_CROP,
) -> Path:
    """Show one image at increasing thresholds (full view + zoomed crop)."""
    category, filename = example
    stem = Path(filename).stem
    processed_dir = Path(processed_dir)
    reconstructed_dir = Path(reconstructed_dir)

    original = _load_gray(processed_dir / category / filename)
    height, width = original.shape
    x0, y0, x1, y1 = crop_box
    x0, x1 = max(0, min(x0, width - 1)), max(1, min(x1, width))
    y0, y1 = max(0, min(y0, height - 1)), max(1, min(y1, height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("crop_box must leave at least a 2x2 crop")

    lookup = {
        int(r["setting"]): r
        for r in per_image_rows
        if r["category"] == category and r["filename"] == filename
    }
    missing = [t for t in thresholds if int(t) not in lookup]
    if missing:
        raise ValueError(f"Missing per-image rows for thresholds {missing}")

    n_cols = len(thresholds) + 1
    fig = plt.figure(figsize=(3.25 * n_cols, 10.2))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.3, 1.0], hspace=0.18, wspace=0.06)

    ax_full = fig.add_subplot(gs[0, 0])
    ax_full.imshow(original, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_full.set_title("Original", fontweight="semibold")
    ax_full.axis("off")

    ax_crop = fig.add_subplot(gs[1, 0])
    ax_crop.imshow(
        original[y0:y1, x0:x1],
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
    )
    ax_crop.set_title(f"Original crop\nx={x0}:{x1}, y={y0}:{y1}", fontsize=9.5)
    ax_crop.axis("off")

    for column, threshold in enumerate(thresholds, start=1):
        threshold = int(threshold)
        recon_path = reconstructed_dir / category / f"{stem}_t{threshold}.png"
        if not recon_path.exists():
            raise FileNotFoundError(
                f"Reconstruction not found: {recon_path}. Run evaluate_quadtree first."
            )
        recon = _load_gray(recon_path)
        record = lookup[threshold]

        ax = fig.add_subplot(gs[0, column])
        ax.imshow(recon, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(
            f"T = {threshold}\nRMSE {float(record['rmse']):.2f} | CR {float(record['cr']):.2f}",
            fontsize=9.5,
            fontweight="semibold",
        )
        ax.axis("off")

        ax_zoom = fig.add_subplot(gs[1, column])
        ax_zoom.imshow(
            recon[y0:y1, x0:x1],
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )
        ax_zoom.set_title(
            f"seam jump {float(record['seam_error_jump']):.2f}\n"
            f"leaves ≥ 16 px: {100.0 * float(record['large16_pixel_fraction']):.0f}% of pixels",
            fontsize=8.8,
        )
        ax_zoom.axis("off")

    label = CATEGORY_LABELS.get(category, category)
    fig.suptitle(
        f"Visible blockiness vs threshold — {label}: {filename} "
        f"({stem}_t*.png, decoded reconstructions)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.99, top=0.89, bottom=0.025)
    return _save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# End-to-end Member 6 pipeline
# ---------------------------------------------------------------------------


def run_analysis(
    processed_dir: str | Path = PROCESSED_DIR,
    compressed_dir: str | Path = COMPRESSED_DIR,
    reconstructed_dir: str | Path = RECONSTRUCTED_DIR,
    figures_dir: str | Path = FIGURES_DIR,
    results_dir: str | Path = RESULTS_DIR,
    settings: Sequence[int] | None = None,
    *,
    make_figures: bool = True,
) -> dict:
    """Run the full Member 6 evaluation and write tables and figures."""
    processed_dir = Path(processed_dir)
    compressed_dir = Path(compressed_dir)
    reconstructed_dir = Path(reconstructed_dir)
    figures_dir = Path(figures_dir)
    results_dir = Path(results_dir)
    settings = list(SETTINGS if settings is None else settings)

    dataset = load_processed_dataset(processed_dir)
    baseline = evaluate_baseline(processed_dir, results_dir)

    per_image = evaluate_quadtree(
        dataset, settings, compressed_dir, reconstructed_dir
    )
    overall = aggregate_overall(per_image)
    by_category = aggregate_by_category(per_image)

    write_csv(results_dir / "quadtree_overall.csv", overall)
    write_csv(results_dir / "quadtree_by_category.csv", by_category)
    write_csv(results_dir / "quadtree_per_image.csv", per_image)

    bit_overall = make_bit_breakdown_rows(overall)
    bit_by_category = make_bit_breakdown_rows(by_category)
    write_csv(results_dir / "bit_breakdown_overall.csv", bit_overall)
    write_csv(results_dir / "bit_breakdown_by_category.csv", bit_by_category)

    blockiness_overall = make_blockiness_rows(overall)
    blockiness_by_category = make_blockiness_rows(by_category)
    write_csv(results_dir / "blockiness_overall.csv", blockiness_overall)
    write_csv(results_dir / "blockiness_by_category.csv", blockiness_by_category)

    figures: dict[str, Path | list[Path]] = {}
    if make_figures:
        figures["rd_overall"] = plot_rd_curve_overall(
            overall, baseline["overall"], figures_dir / "rd_curve_overall.png"
        )
        figures["rd_by_category"] = plot_rd_curves_by_category(
            by_category,
            baseline["by_category"],
            figures_dir / "rd_curve_by_category.png",
        )
        figures["rd_individual_categories"] = plot_rd_curves_individual_categories(
            by_category, baseline["by_category"], figures_dir
        )
        figures["bit_breakdown"] = plot_bit_breakdown_overall(
            overall, figures_dir / "bit_breakdown_overall.png"
        )
        figures["bit_breakdown_by_category"] = plot_bit_breakdown_by_category(
            by_category, figures_dir / "bit_breakdown_by_category.png"
        )
        figures["blockiness_summary"] = plot_blockiness_summary(
            overall, per_image, figures_dir / "blockiness_vs_rmse.png"
        )

        if all(
            (processed_dir / category / filename).exists()
            for category, filename in REPRESENTATIVE_IMAGES
        ):
            figures["quadtree_outlines"] = plot_quadtree_outlines(
                processed_dir,
                compressed_dir,
                reconstructed_dir,
                figures_dir,
            )

        example_cat, example_file = BLOCKINESS_EXAMPLE
        example_records = [
            r
            for r in per_image
            if r["category"] == example_cat and r["filename"] == example_file
        ]
        available_settings = {int(r["setting"]) for r in example_records}
        if (processed_dir / example_cat / example_file).exists() and set(
            BLOCKINESS_THRESHOLDS
        ).issubset(available_settings):
            figures["blockiness_examples"] = plot_blockiness_examples(
                per_image,
                processed_dir,
                reconstructed_dir,
                figures_dir / "blockiness_examples.png",
            )

    return {
        "baseline": baseline,
        "per_image": per_image,
        "overall": overall,
        "by_category": by_category,
        "bit_breakdown_overall": bit_overall,
        "bit_breakdown_by_category": bit_by_category,
        "blockiness_overall": blockiness_overall,
        "blockiness_by_category": blockiness_by_category,
        "figures": figures,
    }


def main() -> None:
    results = run_analysis()
    print("Quadtree evaluation (Member 6)")
    print(
        f"{'T':>3} | {'CR':>7} | {'RMSE':>8} | {'split%':>7} | {'leafFlag%':>9} | "
        f"{'leafVal%':>8} | {'tree%':>6} | {'seam':>6} | {'worst file':<44} | {'worst RMSE':>10}"
    )
    print("-" * 128)
    for row in results["overall"]:
        print(
            f"{row['setting']:>3} | {row['cr']:>7.4f} | {row['rmse']:>8.4f} | "
            f"{row['split_bit_pct']:>7.3f} | {row['leaf_flag_pct']:>9.3f} | "
            f"{row['leaf_value_pct']:>8.3f} | {row['tree_bit_pct']:>6.3f} | "
            f"{row['seam_error_jump']:>6.3f} | {row['worst_file']:<44} | "
            f"{row['worst_rmse']:>10.4f}"
        )
    print(f"\nFigures written to: {FIGURES_DIR}")
    print(f"Tables written to:  {RESULTS_DIR}")


if __name__ == "__main__":
    main()

