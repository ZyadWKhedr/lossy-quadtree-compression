
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.member3_encoder import pad_image, encode_block


# Test 1: Padding
img = np.zeros((100, 150), dtype=np.uint8)

padded = pad_image(img, 64)

print("Original shape:", img.shape)
print("Padded shape:", padded.shape)

assert padded.shape == (128, 192)


# Test 2: Official PDF example
block = np.array([
    [50, 50, 52, 51],
    [50, 51, 200, 10],
    [90, 90, 92, 91],
    [91, 90, 90, 92]
], dtype=np.uint8)

bits = encode_block(block, 5)

print("Encoded bits:", bits)
print("Number of bits:", len(bits))

assert len(bits) == 61

print("All tests passed!")
