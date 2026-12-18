# Lossy Image Compression Project — Problem 2 (Quadtree Compression)

Repository structure for the Data Compression course project (**Problem 2: Quadtree Compression**, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`).

## Project Structure

```text
.
├── Data_Compression_Project (3).pdf   # Official project specification
├── README.md                          # Project overview, roles, and conventions
├── .gitignore
├── data/
│   ├── raw/                           # Original personal photos (4+ categories, >= 20 total)
│   │   ├── category_1_outdoor/
│   │   ├── category_2_indoor/
│   │   ├── category_3_text_documents/
│   │   └── category_4_low_light/
│   ├── processed/                     # Grayscale (8-bit) images, longest side <= 512 px
│   │   ├── category_1_outdoor/
│   │   ├── category_2_indoor/
│   │   ├── category_3_text_documents/
│   │   └── category_4_low_light/
│   └── dataset_notes.md               # Category documentation & image inventory
├── src/                               # Modular implementation per member
│   ├── __init__.py
│   ├── member1_baseline.py            # Dataset prep + uniform quantizer baseline (k = 1..7)
│   ├── member2_bitstream.py           # write_bits, read_bits, bit packing & binary header
│   ├── member3_encoder.py             # pad_image, encode_block, quadtree splitting (TL, TR, BL, BR)
│   ├── member4_decoder.py             # decode_block, tile reconstruction & unpadding
│   ├── member5_integration.py         # encode_image, decode_image, settings evaluation & worst file
│   └── member6_visualization.py       # RD curves, quadtree outlines, split/leaf bit analysis
├── tests/                             # Unit tests, edge cases & standalone decode verification
├── outputs/
│   ├── compressed/                    # Real binary compressed files (.bin / custom ext)
│   ├── reconstructed/                 # Decoded grayscale images
│   ├── figures/                       # RD curves, 3 outline visualizations, bit-share plots
│   └── results/                       # CR & RMSE tables and evaluation logs
├── docs/
│   ├── member_notes/                  # Each member's explanation & test results
│   └── report/                        # Final report PDF (max 6 pages)
└── submission/
    └── team_number.py                 # Rename to team_<number>.py (final integrated file)
```

## Team Responsibilities

| Member | Focus | Target Files |
| :--- | :--- | :--- |
| **Member 1** | Dataset preparation (20+ photos, 4 categories, 8-bit grayscale, max side 512) & uniform quantizer baseline (`k = 1..7`, CR & RMSE) | `data/`, `src/member1_baseline.py` |
| **Member 2** | Bitstream & file handling (`write_bits`, `read_bits`, packing/padding, binary header) | `src/member2_bitstream.py` |
| **Member 3** | Quadtree encoder (`pad_image`, `encode_block`, recursive split/leaf, TL-TR-BL-BR order) | `src/member3_encoder.py` |
| **Member 4** | Quadtree decoder (`decode_block`, tile reconstruction, padding removal, standalone decode) | `src/member4_decoder.py` |
| **Member 5** | Integration & evaluation (`encode_image`, `decode_image`, test `[0, 8, 16, 32, 64]`, CR/RMSE, worst file) | `src/member5_integration.py`, `outputs/` |
| **Member 6** | Visualization & analysis (RD curves vs baseline, category curves, 3 block-outline images, split/leaf share, blockiness/RMSE analysis) | `src/member6_visualization.py`, `outputs/figures/` |
| **Member 7** | Testing, final integration (`team_<number>.py`), standalone & CR verification, final report (<= 6 pages) | `tests/`, `docs/report/`, `submission/` |

## Required Top-Level Definitions in Final Submission (`team_<number>.py`)

- **Constants**: `TEAM`, `PROBLEM = 2`, `DATA = "photos"`, `SETTINGS = [0, 8, 16, 32, 64]`
- **Functions**:
  - `write_bits(bits, path)`
  - `read_bits(path)`
  - `pad_image(img, tile)`
  - `encode_block(block, threshold)`
  - `decode_block(bits, pos, size)`
  - `encode_image(img, path, setting)`
  - `decode_image(path)`
