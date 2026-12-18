from pathlib import Path

HEADER_MAGIC = "0101000101010100"  # ASCII 'QT' (16 bits)
HEADER_BITS = 72  # 16b magic + 16b height + 16b width + 8b threshold + 16b tile_size

_BYTE_TO_BITS = tuple(f"{byte:08b}" for byte in range(256))


def int_to_bits(value: int, width: int) -> str:
    """Encode a non-negative integer into a fixed-width MSB-first bitstring."""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"Value {value} does not fit in {width} unsigned bits")
    return f"{value:0{width}b}"


def bits_to_int(bits: str, pos: int, width: int) -> tuple[int, int]:
    """Decode a fixed-width MSB-first unsigned integer starting at pos."""
    end = pos + width
    if pos < 0 or end > len(bits):
        raise ValueError(
            f"Not enough bits to read {width}-bit integer at pos={pos} (len={len(bits)})"
        )
    return int(bits[pos:end], 2), end


def write_bits(bits: str, path) -> int:
    """Pack a '0'/'1' bitstring into bytes (0-padded at end), write to disk, return bits written."""
    if not isinstance(bits, str):
        raise TypeError(f"bits must be a str of '0'/'1', got {type(bits).__name__}")
    if any(ch not in ("0", "1") for ch in bits):
        raise ValueError("bits must contain only '0' and '1' characters")

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    pad_len = (-len(bits)) % 8
    padded = bits + ("0" * pad_len)
    payload = bytes(
        int(padded[i : i + 8], 2) for i in range(0, len(padded), 8)
    )

    with file_path.open("wb") as file:
        file.write(payload)

    return len(payload) * 8


def read_bits(path) -> str:
    """Read all bytes from a binary file and return them as a '0'/'1' bitstring."""
    file_path = Path(path)
    with file_path.open("rb") as file:
        data = file.read()
    return "".join(_BYTE_TO_BITS[byte] for byte in data)


def encode_header(
    height: int,
    width: int,
    threshold: int,
    tile_size: int = 64,
) -> str:
    """Encode image dimensions and compression settings into a 72-bit binary header."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got {height}x{width}")
    if not (0 <= threshold <= 255):
        raise ValueError(f"Threshold must be in [0, 255], got {threshold}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    return (
        HEADER_MAGIC
        + int_to_bits(height, 16)
        + int_to_bits(width, 16)
        + int_to_bits(threshold, 8)
        + int_to_bits(tile_size, 16)
    )


def decode_header(bits: str, pos: int = 0) -> tuple[dict[str, int], int]:
    """Decode the 72-bit binary header starting at pos and return (metadata, next_pos)."""
    if pos + HEADER_BITS > len(bits):
        raise ValueError(
            f"Bitstream too short for {HEADER_BITS}-bit header (len={len(bits)}, pos={pos})"
        )

    magic = bits[pos : pos + 16]
    if magic != HEADER_MAGIC:
        raise ValueError(f"Invalid file header magic: expected {HEADER_MAGIC}, got {magic}")
    pos += 16

    height, pos = bits_to_int(bits, pos, 16)
    width, pos = bits_to_int(bits, pos, 16)
    threshold, pos = bits_to_int(bits, pos, 8)
    tile_size, pos = bits_to_int(bits, pos, 16)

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
