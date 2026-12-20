
from pathlib import Path
import sys
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.member2_bitstream import read_bits, decode_header


def decode_block(bits, pos, size):
    """
    Decode one quadtree block from the bitstream.

    Parameters:
        bits: Complete bitstream as a string of '0' and '1'.
        pos: Current reading position in the bitstream.
        size: Width and height of the square block.

    Returns:
        reconstructed_block: A 2-D uint8 NumPy array.
        next_pos: Position immediately after the decoded block.
    """

    if size <= 0 or (size & (size - 1)):
        raise ValueError("Block size must be a positive power of 2.")

    if pos < 0 or pos > len(bits):
        raise ValueError("Invalid bit position.")

    # Base case: a 1x1 block stores its pixel directly in 8 bits.
    if size == 1:
        end = pos + 8

        if end > len(bits):
            raise ValueError("Not enough bits to decode a single pixel.")

        pixel_value = int(bits[pos:end], 2)

        block = np.array([[pixel_value]], dtype=np.uint8)

        return block, end

    # Read the split/leaf flag.
    if pos >= len(bits):
        raise ValueError("Not enough bits to read block flag.")

    flag = bits[pos]
    pos += 1

    # Leaf block: read its average pixel value.
    if flag == "0":
        end = pos + 8

        if end > len(bits):
            raise ValueError("Not enough bits to read leaf value.")

        average = int(bits[pos:end], 2)

        block = np.full(
            (size, size),
            average,
            dtype=np.uint8
        )

        return block, end

    # Split block: decode four child blocks.
    if flag == "1":

        half = size // 2

        top_left, pos = decode_block(bits, pos, half)
        top_right, pos = decode_block(bits, pos, half)
        bottom_left, pos = decode_block(bits, pos, half)
        bottom_right, pos = decode_block(bits, pos, half)

        # Reconstruct the original block in TL, TR, BL, BR order.
        top = np.hstack((top_left, top_right))
        bottom = np.hstack((bottom_left, bottom_right))

        reconstructed_block = np.vstack((top, bottom))

        return reconstructed_block, pos

    raise ValueError(f"Invalid block flag: {flag}")


def decode_image(path):
    """
    Decode a complete compressed image using only its compressed file.

    The file contains:
        - Original image height and width.
        - Compression threshold.
        - Tile size.
        - Quadtree encoded data.

    The image is reconstructed tile by tile and then cropped
    to remove the padding added by the encoder.
    """

    # Read the complete binary file as a bitstring.
    bits = read_bits(path)

    # Decode the 72-bit header.
    metadata, pos = decode_header(bits)

    height = metadata["height"]
    width = metadata["width"]
    tile_size = metadata["tile_size"]

    # Calculate padded dimensions.
    padded_height = (
        (height + tile_size - 1) // tile_size
    ) * tile_size

    padded_width = (
        (width + tile_size - 1) // tile_size
    ) * tile_size

    # Number of tiles in each direction.
    rows = padded_height // tile_size
    cols = padded_width // tile_size

    # Allocate the padded reconstructed image.
    reconstructed = np.zeros(
        (padded_height, padded_width),
        dtype=np.uint8
    )

    # Decode tiles in reading order: left to right, top to bottom.
    for row in range(rows):
        for col in range(cols):

            tile, pos = decode_block(
                bits,
                pos,
                tile_size
            )

            y_start = row * tile_size
            y_end = y_start + tile_size

            x_start = col * tile_size
            x_end = x_start + tile_size

            reconstructed[y_start:y_end, x_start:x_end] = tile

    # Remove the padding and restore original dimensions.
    reconstructed = reconstructed[:height, :width]

    return reconstructed

