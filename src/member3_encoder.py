
import numpy as np


def pad_image(img, tile):
    """
    Pad a grayscale image to multiples of tile size.
    Edge pixels are repeated instead of adding zeros.
    """

    img = np.asarray(img)

    if img.ndim != 2:
        raise ValueError("Image must be a 2-D grayscale array")

    if img.size == 0:
        raise ValueError("Image cannot be empty")

    if tile <= 0:
        raise ValueError("Tile size must be positive")

    height, width = img.shape

    # Calculate required padding
    pad_bottom = (tile - height % tile) % tile
    pad_right = (tile - width % tile) % tile

    # Repeat the last row and column
    padded_img = np.pad(
        img,
        ((0, pad_bottom), (0, pad_right)),
        mode="edge" # copies border pixels instead of adding black(0) pixels
    )

    return padded_img.astype(np.uint8)


def encode_block(block, threshold):
    """
    Encode one square block using recursive quadtree compression.

    1 = Split
    0 = Leaf
    Leaf value = rounded average stored using 8 bits.

    A 1x1 block stores its pixel value directly.
    """

    block = np.asarray(block)

    if block.ndim != 2:
        raise ValueError("Block must be a 2-D array")

    height, width = block.shape

    if height != width:
        raise ValueError("Block must be square")

    if height == 0:
        raise ValueError("Block cannot be empty")

    if height & (height - 1):
        raise ValueError("Block size must be a power of 2")

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255")

    def recursive_encode(current_block):

        size = current_block.shape[0]

        # Base case: a single pixel cannot be split
        if size == 1:
            pixel_value = int(current_block[0, 0])
            return format(pixel_value, "08b")

        # Calculate the intensity range
        min_value = int(np.min(current_block))
        max_value = int(np.max(current_block))

        difference = max_value - min_value

        # Leaf detection
        if difference <= threshold:

            # Calculate rounded average
            average = np.mean(current_block)
            average = int(np.floor(average + 0.5))

            # 0 = Leaf, followed by 8-bit average
            return "0" + format(average, "08b")

        # Split the block into four quadrants
        half = size // 2

        top_left = current_block[:half, :half]
        top_right = current_block[:half, half:]
        bottom_left = current_block[half:, :half]
        bottom_right = current_block[half:, half:]

        # 1 = Split
        # Required order: TL, TR, BL, BR
        bits = "1"

        bits += recursive_encode(top_left)
        bits += recursive_encode(top_right)
        bits += recursive_encode(bottom_left)
        bits += recursive_encode(bottom_right)

        return bits

    return recursive_encode(block)

