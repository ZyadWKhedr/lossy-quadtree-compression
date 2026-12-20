from pathlib import Path
import csv
import math
import sys
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member1_baseline import compute_sse_and_pixels, load_processed_dataset
from src.member2_bitstream import encode_header, write_bits
from src.member3_encoder import encode_block, pad_image
from src.member4_decoder import decode_image

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COMPRESSED_DIR = PROJECT_ROOT / "outputs" / "compressed"
RECONSTRUCTED_DIR = PROJECT_ROOT / "outputs" / "reconstructed"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

SETTINGS = [0, 8, 16, 32, 64] # threshold values
TILE_SIZE = 64 # tile size for quadtree compression


def encode_image(img: np.ndarray, path, setting: int) -> int:
    """Encode a 2-D uint8 image with Quadtree compression and write to a binary file."""
    tile_size = TILE_SIZE
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Image cannot be empty")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {arr.dtype}")
    if not (0 <= int(setting) <= 255):
        raise ValueError(f"Setting (threshold) must be in [0, 255], got {setting}")

    height, width = arr.shape
    threshold = int(setting)
    padded = pad_image(arr, tile_size)

    tile_bitstrings: list[str] = []
    for row in range(0, padded.shape[0], tile_size):
        for col in range(0, padded.shape[1], tile_size):
            tile = padded[row : row + tile_size, col : col + tile_size]
            tile_bitstrings.append(encode_block(tile, threshold))

    header = encode_header(
        height=height,
        width=width,
        threshold=threshold,
        tile_size=tile_size,
    )
    bitstream = header + "".join(tile_bitstrings)
    return write_bits(bitstream, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write a non-empty list of dicts to a CSV file."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_quadtree(
    processed_dir: Path = PROCESSED_DIR,
    compressed_dir: Path = COMPRESSED_DIR,
    reconstructed_dir: Path = RECONSTRUCTED_DIR,
    results_dir: Path = RESULTS_DIR,
    settings: list[int] = SETTINGS,
    save_reconstructed: bool = True,
) -> dict[str, list[dict]]:
    """Encode and decode the full dataset for every setting and compute CR, RMSE, and worst files."""
    dataset = load_processed_dataset(processed_dir)
    categories = sorted({category for category, _, _ in dataset})

    overall_rows: list[dict] = []
    category_rows: list[dict] = []
    per_image_rows: list[dict] = []

    for setting in settings:
        total_sse = 0.0
        total_pixels = 0
        total_file_bits = 0

        worst_rmse_file = ""
        worst_rmse = -1.0
        worst_cr_file = ""
        worst_cr = float("inf")

        cat_sse = {cat: 0.0 for cat in categories}
        cat_pixels = {cat: 0 for cat in categories}
        cat_bits = {cat: 0 for cat in categories}

        for category, filename, img in dataset:
            stem = Path(filename).stem
            comp_path = compressed_dir / f"threshold_{setting}" / category / f"{stem}.qtc"
            encode_image(img, comp_path, setting)

            # Compute CR strictly from actual file size on disk.
            file_bits = comp_path.stat().st_size * 8
            recon = decode_image(comp_path)

            if save_reconstructed:
                recon_path = reconstructed_dir / f"threshold_{setting}" / category / filename
                recon_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(recon, mode="L").save(recon_path, format="PNG")

            sse, pixels = compute_sse_and_pixels(img, recon)
            orig_bits = 8 * pixels
            img_cr = orig_bits / file_bits
            img_rmse = math.sqrt(sse / pixels)

            total_sse += sse
            total_pixels += pixels
            total_file_bits += file_bits

            cat_sse[category] += sse
            cat_pixels[category] += pixels
            cat_bits[category] += file_bits

            rel_name = f"{category}/{filename}"
            if img_rmse > worst_rmse:
                worst_rmse = img_rmse
                worst_rmse_file = rel_name
            if img_cr < worst_cr:
                worst_cr = img_cr
                worst_cr_file = rel_name

            per_image_rows.append({
                "setting": setting,
                "category": category,
                "filename": filename,
                "height": img.shape[0],
                "width": img.shape[1],
                "pixels": pixels,
                "original_bits": orig_bits,
                "file_bytes": file_bits // 8,
                "file_bits": file_bits,
                "cr": round(img_cr, 6),
                "rmse": round(img_rmse, 6),
            })

        overall_cr = (8.0 * total_pixels) / total_file_bits
        overall_rmse = math.sqrt(total_sse / total_pixels)

        overall_rows.append({
            "setting": setting,
            "images": len(dataset),
            "total_pixels": total_pixels,
            "original_bits": 8 * total_pixels,
            "total_file_bytes": total_file_bits // 8,
            "total_file_bits": total_file_bits,
            "cr": round(overall_cr, 6),
            "rmse": round(overall_rmse, 6),
            "worst_rmse_file": worst_rmse_file,
            "worst_rmse": round(worst_rmse, 6),
            "worst_cr_file": worst_cr_file,
            "worst_cr": round(worst_cr, 6),
        })

        for category in categories:
            c_pixels = cat_pixels[category]
            c_bits = cat_bits[category]
            c_cr = (8.0 * c_pixels) / c_bits
            c_rmse = math.sqrt(cat_sse[category] / c_pixels)
            category_rows.append({
                "setting": setting,
                "category": category,
                "pixels": c_pixels,
                "original_bits": 8 * c_pixels,
                "file_bits": c_bits,
                "cr": round(c_cr, 6),
                "rmse": round(c_rmse, 6),
            })

    _write_csv(results_dir / "quadtree_overall.csv", overall_rows)
    _write_csv(results_dir / "quadtree_by_category.csv", category_rows)
    _write_csv(results_dir / "quadtree_per_image.csv", per_image_rows)

    return {
        "overall": overall_rows,
        "by_category": category_rows,
        "per_image": per_image_rows,
    }


def main() -> None:
    results = evaluate_quadtree()
    print("Quadtree Compression Evaluation (SETTINGS = [0, 8, 16, 32, 64])")
    print(
        f"{'T':>3} | {'CR':>8} | {'RMSE':>8} | {'Size (KB)':>10} | "
        f"{'Worst RMSE File':<40} | {'W.RMSE':>7} | {'Worst CR File':<40} | {'W.CR':>6}"
    )
    print("-" * 140)
    for row in results["overall"]:
        size_kb = row["total_file_bytes"] / 1024.0
        print(
            f"{row['setting']:>3} | {row['cr']:>8.4f} | {row['rmse']:>8.4f} | {size_kb:>10.1f} | "
            f"{row['worst_rmse_file']:<40} | {row['worst_rmse']:>7.4f} | "
            f"{row['worst_cr_file']:<40} | {row['worst_cr']:>6.4f}"
        )


if __name__ == "__main__":
    main()
