from pathlib import Path
import csv
import math
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def load_processed_dataset(
    processed_dir: Path = PROCESSED_DIR,
) -> list[tuple[str, str, np.ndarray]]:
    """Load all preprocessed 8-bit grayscale PNG images sorted by category and name."""
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    dataset: list[tuple[str, str, np.ndarray]] = [] # list to store the dataset -> (category, filename, numpy array)
    for category_dir in sorted(p for p in processed_dir.iterdir() if p.is_dir()): # iterate through categories 
        for image_path in sorted(category_dir.glob("*.png")):# iterate through images in each category 
            with Image.open(image_path) as img: # open image
                gray = img.convert("L") # convert to grayscale if not converted
                arr = np.asarray(gray, dtype=np.uint8)
            dataset.append((category_dir.name, image_path.name, arr))

    if not dataset:
        raise ValueError(f"No processed PNG images found in {processed_dir}")

    return dataset


def uniform_quantize(img: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply k-bit uniform quantization (step = 256 / 2^k) and midpoint reconstruction."""
    if not (1 <= k <= 7):
        raise ValueError(f"k must be between 1 and 7, got {k}")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {img.dtype}")

    step = 256 // (2 ** k)
    indices = img.astype(np.int32) // step
    reconstructed = (indices * step + step // 2).astype(np.uint8)
    return indices, reconstructed


def compute_sse_and_pixels(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> tuple[float, int]:
    """Return sum of squared errors and total pixel count for an image pair."""
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    return float(np.sum(diff * diff)), int(original.size)


def compute_rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Root Mean Squared Error between two images."""
    sse, pixels = compute_sse_and_pixels(original, reconstructed)
    return math.sqrt(sse / pixels)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write a non-empty list of dicts to a CSV file."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_baseline(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    k_values: range = range(1, 8),
) -> dict[str, list[dict]]:
    """Evaluate uniform quantizer (k = 1..7) over the whole dataset and per category."""
    dataset = load_processed_dataset(processed_dir)
    categories = sorted({category for category, _, _ in dataset})

    overall_rows: list[dict] = []
    category_rows: list[dict] = []
    per_image_rows: list[dict] = []

    for k in k_values:
        step = 256 // (2 ** k)
        total_sse = 0.0
        total_pixels = 0
        worst_file = ""
        worst_rmse = -1.0

        cat_sse = {cat: 0.0 for cat in categories}
        cat_pixels = {cat: 0 for cat in categories}

        for category, filename, img in dataset:
            _, recon = uniform_quantize(img, k)
            sse, pixels = compute_sse_and_pixels(img, recon)
            img_rmse = math.sqrt(sse / pixels)
            img_cr = 8.0 / k

            total_sse += sse
            total_pixels += pixels
            cat_sse[category] += sse
            cat_pixels[category] += pixels

            if img_rmse > worst_rmse:
                worst_rmse = img_rmse
                worst_file = f"{category}/{filename}"

            per_image_rows.append({
                "k": k,
                "step": step,
                "category": category,
                "filename": filename,
                "pixels": pixels,
                "original_bits": 8 * pixels,
                "compressed_bits": k * pixels,
                "cr": round(img_cr, 6),
                "rmse": round(img_rmse, 6),
            })

        overall_cr = (8.0 * total_pixels) / (k * total_pixels)
        overall_rmse = math.sqrt(total_sse / total_pixels)

        overall_rows.append({
            "k": k,
            "step": step,
            "images": len(dataset),
            "total_pixels": total_pixels,
            "original_bits": 8 * total_pixels,
            "compressed_bits": k * total_pixels,
            "cr": round(overall_cr, 6),
            "rmse": round(overall_rmse, 6),
            "worst_file": worst_file,
            "worst_rmse": round(worst_rmse, 6),
        })

        for category in categories:
            c_pixels = cat_pixels[category]
            c_cr = (8.0 * c_pixels) / (k * c_pixels)
            c_rmse = math.sqrt(cat_sse[category] / c_pixels)
            category_rows.append({
                "k": k,
                "step": step,
                "category": category,
                "pixels": c_pixels,
                "cr": round(c_cr, 6),
                "rmse": round(c_rmse, 6),
            })

    _write_csv(results_dir / "baseline_overall.csv", overall_rows)
    _write_csv(results_dir / "baseline_by_category.csv", category_rows)
    _write_csv(results_dir / "baseline_per_image.csv", per_image_rows)

    return {
        "overall": overall_rows,
        "by_category": category_rows,
        "per_image": per_image_rows,
    }


def main() -> None:
    results = evaluate_baseline()
    print("Uniform Quantizer Baseline (k = 1..7)")
    print(f"{'k':>2} | {'step':>4} | {'CR':>8} | {'RMSE':>8} | {'Worst File':<42} | {'Worst RMSE':>10}")
    print("-" * 88)
    for row in results["overall"]:
        print(
            f"{row['k']:>2} | {row['step']:>4} | {row['cr']:>8.4f} | "
            f"{row['rmse']:>8.4f} | {row['worst_file']:<42} | {row['worst_rmse']:>10.4f}"
        )


if __name__ == "__main__":
    main()
