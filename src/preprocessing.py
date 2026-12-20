
from pathlib import Path
from PIL import Image, ImageOps # Pillow for image coordinates, dimensions, or scaling
import csv

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAX_DIMENSION = 512

SUPPORTED_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}


# ============================================================
# Image Processing
# ============================================================

def resize_image(image: Image.Image) -> Image.Image:
    """Resize an image while preserving its aspect ratio."""

    width, height = image.size

    longest_side = max(width, height)

    if longest_side <= MAX_DIMENSION:
        return image

    scale = MAX_DIMENSION / longest_side

    new_width = round(width * scale)
    new_height = round(height * scale)

    return image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS, #  mathematical filter used to calculate new pixel values when resizing an image
    )


def preprocess_image(
    source_path: Path,
    destination_path: Path,
) -> dict:
    """Convert an image to grayscale and resize it."""

    with Image.open(source_path) as opened:
        original = ImageOps.exif_transpose(opened) # Physically rotate the image pixels to match its EXIF orientation tag (common in phone photos to save processing power) before stripping metadata
        original_width, original_height = original.size

        # Convert to 8-bit grayscale.
        grayscale = original.convert("L") 

        # Resize if necessary.
        processed = resize_image(grayscale)

        # Save as PNG
        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        processed.save(destination_path, format="PNG")

        return {
            "filename": source_path.name,
            "category": source_path.parent.name,
            "original_width": original_width,
            "original_height": original_height,
            "processed_width": processed.width,
            "processed_height": processed.height,
            "mode": processed.mode,
            "pixels": processed.width * processed.height,
            "output": str(destination_path.relative_to(PROJECT_ROOT)),
        }


# ============================================================
# Dataset Processing
# ============================================================

def process_dataset() -> None:

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {RAW_DIR}"
        )

    categories = sorted(
        folder for folder in RAW_DIR.iterdir()
        if folder.is_dir()
    )

    if len(categories) < 4:
        raise ValueError(
            f"Expected at least 4 categories, found {len(categories)}."
        )

    records = []
    unsupported = []
    failed = []

    for category in categories:

        print(f"\nProcessing category: {category.name}")

        image_paths = sorted(
            path for path in category.iterdir()
            if path.is_file()
        )

        for source_path in image_paths:

            if source_path.name.startswith("."):
                continue

            if source_path.suffix.lower() not in SUPPORTED_FORMATS:
                unsupported.append(source_path)
                continue

            destination_path = (
                PROCESSED_DIR
                / category.name
                / f"{source_path.stem}.png"
            )

            try:
                record = preprocess_image(
                    source_path,
                    destination_path,
                )

                records.append(record)

                print(
                    f"  [OK] {source_path.name}: "
                    f"{record['original_width']}x"
                    f"{record['original_height']} -> "
                    f"{record['processed_width']}x"
                    f"{record['processed_height']}"
                )

            except Exception as error:
                failed.append((source_path, str(error)))
                print(f"  [ERROR] {source_path.name}: {error}")

    # Save dataset summary.
    if records:
        summary_path = PROCESSED_DIR / "dataset_summary.csv"

        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=records[0].keys(),
            )

            writer.writeheader()
            writer.writerows(records)

    # Final report.
    print("\n" + "=" * 50)
    print("DATASET PREPROCESSING SUMMARY")
    print("=" * 50)

    print(f"Categories:          {len(categories)}")
    print(f"Successfully processed: {len(records)}")
    print(f"Unsupported files:   {len(unsupported)}")
    print(f"Failed files:        {len(failed)}")

    if records:
        print(f"Summary: {PROCESSED_DIR / 'dataset_summary.csv'}")

    if unsupported:
        print("\nUnsupported files:")
        for path in unsupported:
            print(f"  - {path}")

    if failed:
        print("\nFailed files:")
        for path, error in failed:
            print(f"  - {path}: {error}")

    if len(records) < 20:
        print("\nWARNING: Fewer than 20 images were processed.")

    elif len(records) >= 20:
        print("\nSUCCESS: Minimum image requirement satisfied")


if __name__ == "__main__":
    process_dataset()
