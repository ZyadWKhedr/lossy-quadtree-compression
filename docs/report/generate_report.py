"""Generate Team 33 dataset thumbnail sheet and final <=6-page PDF report.

Re-run from the repository root with:

    uv run --offline --with numpy --with pillow --with matplotlib python3 docs/report/generate_report.py
"""

from __future__ import annotations

import csv
import html
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# =============================================================================
# TEAM METADATA & DATASET LINK
# =============================================================================

DATASET_DRIVE_LINK = "https://drive.google.com/drive/folders/1yslk6w9pmselT4VDU0-lHo5RxgmGq5VY?usp=sharing"

TEAM_MEMBERS = [
    ("Member 1", "Mahmoud Abdelrahman Mahmoud - 23011142", "Dataset prep (20 photos, 4 categories, 8-bit grayscale, <=512 px) & uniform quantizer baseline (k=1..7)", "data/, src/preprocessing.py, src/member1_baseline.py, tests/test_member1_baseline.py"),
    ("Member 2", "Mohamed Yasser Abdelhaliem - 23011504", "Bitstream packing/padding (write_bits, read_bits) & 72-bit self-contained 'QT' binary header", "src/member2_bitstream.py, tests/test_member2_bitstream.py"),
    ("Member 3", "Marwan Ahmed Mohamed - 23011145", "Quadtree encoder (pad_image, encode_block, half-up avg, TL->TR->BL->BR recursion)", "src/member3_encoder.py, tests/test_member3_encoder.py"),
    ("Member 4", "Steven Danial Labib - 23011281", "Quadtree decoder (decode_block, tile rebuild, unpadding, standalone decode_image)", "src/member4_decoder.py, tests/test_member4_decoder.py"),
    ("Member 5", "Zyad Wael Mohamed - 23011276", "Compression integration (encode_image/decode_image), T=[0,8,16,32,64] eval & worst-file check", "src/member5_integration.py, tests/test_member5_integration.py, outputs/compressed/"),
    ("Member 6", "Mohamed Ahmed Anter - 23011457", "RD curves (overall & category), 3 block-outline figures, bit-share & blockiness/RMSE analysis", "src/member6_visualization.py, tests/test_member6_visualization.py, outputs/figures/"),
    ("Member 7", "Mohamed Tarek Khalifa - 23011135", "Final team_33.py integration, signature/rounding/edge-case/standalone audit, <=6p report & prep", "submission/team_33.py, tests/test_member7_final_integration.py, docs/report/"),
]

# Runtime summary recorded from live execution of submission/team_33.py.
LIVE_BENCHMARK_SUMMARY = (
    "44/44 unit & audit tests passed | Live submission/team_33.py runtime: "
    "46.23s total (baseline 0.26s + quadtree encode/decode/audit 45.98s on 100 real .qtc files)"
)

# =============================================================================
# Paths & Helpers
# =============================================================================

REPORT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORT_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
HTML_PATH = REPORT_DIR / "team_33_report.html"
PDF_PATH = REPORT_DIR / "team_33_report.pdf"

CATEGORY_ORDER = [
    ("category_1_outdoor", "Outdoor"),
    ("category_2_indoor", "Indoor"),
    ("category_3_text_documents", "Text / Documents"),
    ("category_4_low_light", "Low Light"),
]


def _read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def generate_dataset_thumbnails(output_path: Path) -> Path:
    """Create a crisp 4x5 grayscale thumbnail grid of all 20 preprocessed photos."""
    fig, axes = plt.subplots(4, 5, figsize=(10.5, 7.2), dpi=240)
    fig.patch.set_facecolor("white")

    for row_idx, (cat_dir, cat_label) in enumerate(CATEGORY_ORDER):
        image_paths = sorted((PROCESSED_DIR / cat_dir).glob("*.png"))
        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(0.8)

            if col_idx < len(image_paths):
                img_path = image_paths[col_idx]
                with Image.open(img_path) as im:
                    arr = np.asarray(im.convert("L"), dtype=np.uint8)
                h, w = arr.shape
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255, aspect="equal")
                ax.set_title(f"{img_path.name} ({w}×{h})", fontsize=7.5, pad=3, color="#1e293b")
            else:
                ax.axis("off")

        axes[row_idx, 0].set_ylabel(cat_label, fontsize=9, fontweight="bold", color="#0f172a", labelpad=6)

    fig.suptitle(
        "Team 33 Dataset — 20 Preprocessed 8-bit Grayscale Photos (longest side ≤ 512 px)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    fig.tight_layout(rect=[0.01, 0.0, 1.0, 0.96], h_pad=0.9, w_pad=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    return output_path


def _short_name(rel_path: str) -> str:
    return rel_path.split("/")[-1]


def build_html(benchmark_text: str) -> str:
    qt_overall = _read_csv("quadtree_overall.csv")
    qt_by_cat = _read_csv("quadtree_by_category.csv")
    qt_per_img = _read_csv("quadtree_per_image.csv")
    base_overall = _read_csv("baseline_overall.csv")
    bit_overall = _read_csv("bit_breakdown_overall.csv")
    blk_overall = _read_csv("blockiness_overall.csv")

    # Compute worst-RMSE and worst-CR file per setting from per-image CSV.
    worst_cr_by_setting: dict[int, tuple[str, float]] = {}
    worst_rmse_by_setting: dict[int, tuple[str, float]] = {}
    for s_row in qt_overall:
        t = int(s_row["setting"])
        subset = [r for r in qt_per_img if int(r["setting"]) == t]
        w_cr = min(subset, key=lambda r: float(r["cr"]))
        w_rmse = max(subset, key=lambda r: float(r["rmse"]))
        worst_cr_by_setting[t] = (f"{w_cr['filename']}", float(w_cr["cr"]))
        worst_rmse_by_setting[t] = (f"{w_rmse['filename']}", float(w_rmse["rmse"]))

    # Quadtree overall table rows
    qt_rows_html = []
    for r in qt_overall:
        t = int(r["setting"])
        size_kb = int(r["file_bytes"]) / 1024.0
        w_rmse_name, w_rmse_val = worst_rmse_by_setting[t]
        w_cr_name, w_cr_val = worst_cr_by_setting[t]
        w_rmse_cell = "Lossless (0.00)" if t == 0 else f"<code>{w_rmse_name}</code> ({w_rmse_val:.2f})"
        qt_rows_html.append(
            f"<tr>"
            f"<td class='c'><b>{t}</b></td>"
            f"<td class='r'>{size_kb:,.1f}</td>"
            f"<td class='r'>{float(r['cr']):.4f}</td>"
            f"<td class='r'>{float(r['rmse']):.4f}</td>"
            f"<td class='c'>{r['max_abs_error']}</td>"
            f"<td>{w_rmse_cell}</td>"
            f"<td><code>{w_cr_name}</code> ({w_cr_val:.3f})</td>"
            f"</tr>"
        )

    # Baseline overall table rows
    base_rows_html = []
    for r in base_overall:
        base_rows_html.append(
            f"<tr>"
            f"<td class='c'><b>{r['k']}</b></td>"
            f"<td class='c'>{r['step']}</td>"
            f"<td class='r'>{float(r['cr']):.4f}</td>"
            f"<td class='r'>{float(r['rmse']):.4f}</td>"
            f"<td><code>{_short_name(r['worst_file'])}</code> ({float(r['worst_rmse']):.2f})</td>"
            f"</tr>"
        )

    # Category CR / RMSE table rows
    cat_lookup = {(int(r["setting"]), r["category"]): r for r in qt_by_cat}
    cat_rows_html = []
    for s_row in qt_overall:
        t = int(s_row["setting"])
        cells = [f"<td class='c'><b>T={t}</b></td>"]
        for cat_key, _ in CATEGORY_ORDER:
            item = cat_lookup[(t, cat_key)]
            cells.append(f"<td class='c'>{float(item['cr']):.2f} / {float(item['rmse']):.2f}</td>")
        cat_rows_html.append("<tr>" + "".join(cells) + "</tr>")

    # Bit breakdown table rows
    bit_rows_html = []
    for r in bit_overall:
        hdr_pad_pct = float(r["header_pct"]) + float(r["padding_pct"])
        bit_rows_html.append(
            f"<tr>"
            f"<td class='c'><b>{r['setting']}</b></td>"
            f"<td class='r'>{int(r['split_bits']):,} ({float(r['split_bit_pct']):.2f}%)</td>"
            f"<td class='r'>{int(r['leaf_flag_bits']):,} ({float(r['leaf_flag_pct']):.2f}%)</td>"
            f"<td class='r'>{int(r['leaf_value_bits']):,} ({float(r['leaf_value_pct']):.2f}%)</td>"
            f"<td class='r'>{int(r['header_bits']) + int(r['padding_bits']):,} ({hdr_pad_pct:.3f}%)</td>"
            f"<td class='c'><b>{float(r['tree_bit_pct']):.2f}%</b></td>"
            f"<td class='c'>{float(r['split_share_of_tree_pct']):.1f} : {float(r['leaf_flag_share_of_tree_pct']):.1f}</td>"
            f"</tr>"
        )

    # Blockiness table rows
    blk_rows_html = []
    for r in blk_overall:
        blk_rows_html.append(
            f"<tr>"
            f"<td class='c'><b>{r['setting']}</b></td>"
            f"<td class='r'>{float(r['rmse']):.3f}</td>"
            f"<td class='r'>{float(r['seam_error_jump']):.3f}</td>"
            f"<td class='r'>{float(r['boundary_edge_fraction']):.3f}</td>"
            f"<td class='r'>{float(r['pixel_weighted_leaf_size']):.2f} px</td>"
            f"<td class='r'>{100.0 * float(r['large16_pixel_fraction']):.1f}%</td>"
            f"<td class='r'>{100.0 * float(r['large32_pixel_fraction']):.1f}%</td>"
            f"<td class='c'>{r['max_abs_error']}</td>"
            f"</tr>"
        )

    # Team contributions rows
    member_rows_html = []
    for role, name_id, duties, files in TEAM_MEMBERS:
        member_rows_html.append(
            f"<tr>"
            f"<td class='c' style='white-space:nowrap;'><b>{html.escape(role)}</b></td>"
            f"<td style='white-space:normal;'>{html.escape(name_id)}</td>"
            f"<td>{html.escape(duties)}</td>"
            f"<td><code>{html.escape(files)}</code></td>"
            f"</tr>"
        )

    # Representative example comparison at T=64 (lowlight_05 vs text_02)
    ex_64 = {r["filename"]: r for r in qt_per_img if int(r["setting"]) == 64}
    ll64 = ex_64["lowlight_05.png"]
    tx64 = ex_64["text_02.png"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Team 33 — Lossy Quadtree Image Compression Report</title>
<style>
  @page {{
    size: A4;
    margin: 7.5mm 10.5mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, Helvetica, sans-serif;
    font-size: 8.45pt;
    line-height: 1.29;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    height: 280mm;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}
  .banner {{
    background: linear-gradient(135deg, #0f294a 0%, #1d4ed8 100%);
    color: #ffffff;
    padding: 10px 14px;
    border-radius: 7px;
    margin-bottom: 8px;
  }}
  .banner h1 {{
    font-size: 15.5pt;
    margin: 0 0 2px 0;
    letter-spacing: -0.2px;
  }}
  .banner .subtitle {{
    font-size: 9.0pt;
    opacity: 0.93;
    margin: 0;
  }}
  .meta-strip {{
    display: flex;
    justify-content: space-between;
    gap: 6px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 4.5px 9px;
    margin-bottom: 7px;
    font-size: 8.1pt;
  }}
  h2 {{
    font-size: 10.8pt;
    color: #0f294a;
    border-bottom: 2px solid #1d4ed8;
    padding-bottom: 2px;
    margin: 6px 0 4.5px 0;
  }}
  h3 {{
    font-size: 9.0pt;
    color: #1e3a8a;
    margin: 5px 0 2.5px 0;
  }}
  p {{
    margin: 0 0 4px 0;
  }}
  ul, ol {{
    margin: 1.5px 0 4.5px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 2px;
  }}
  .callout {{
    background: #eff6ff;
    border-left: 3.5px solid #1d4ed8;
    padding: 5px 8.5px;
    border-radius: 0 4px 4px 0;
    margin: 5px 0 5px 0;
    font-size: 7.9pt;
    line-height: 1.28;
  }}
  .callout.warn {{
    background: #fefce8;
    border-left-color: #ca8a04;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 3.5px 0 5px 0;
    font-size: 7.6pt;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 2.6px 4.5px;
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    background: #0f294a;
    color: #ffffff;
    font-weight: 600;
    text-align: center;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  td.c {{ text-align: center; }}
  td.r {{ text-align: right; }}
  code {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 7.5pt;
    background: #f1f5f9;
    padding: 0.5px 2.5px;
    border-radius: 2px;
    color: #0f172a;
  }}
  .code-block {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 7.3pt;
    line-height: 1.32;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 5px 8px;
    white-space: pre-wrap;
    margin: 3px 0 5px 0;
  }}
  .fig-box {{
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 3.5px;
    background: #ffffff;
    text-align: center;
    margin: 3px 0 4px 0;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 7.45pt;
    color: #475569;
    margin-top: 2px;
    text-align: center;
  }}
  .two-col {{
    display: flex;
    gap: 9px;
    align-items: stretch;
  }}
  .two-col > div {{
    flex: 1;
  }}
  .kpi-row {{
    display: flex;
    gap: 7px;
    margin: 4px 0 6px 0;
  }}
  .kpi {{
    flex: 1;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1d4ed8;
    border-radius: 4px;
    padding: 5px 6px;
    text-align: center;
    background: #f8fafc;
  }}
  .kpi .val {{
    font-size: 12pt;
    font-weight: 700;
    color: #0f294a;
  }}
  .kpi .lbl {{
    font-size: 7.2pt;
    color: #475569;
    margin-top: 1px;
  }}
  .p6-tight table {{
    font-size: 7.15pt;
    margin: 2.5px 0 4px 0;
  }}
  .p6-tight th, .p6-tight td {{
    padding: 2px 4px;
    line-height: 1.24;
  }}
  .p6-tight h2 {{
    margin: 4.5px 0 3px 0;
  }}
  .p6-tight h3 {{
    margin: 3.5px 0 2px 0;
  }}
  .p6-tight .callout {{
    padding: 4px 7.5px;
    margin: 3.5px 0;
    font-size: 7.6pt;
    line-height: 1.25;
  }}
  .p6-tight ul {{
    margin: 1.5px 0 3px 0;
  }}
  .p6-tight li {{
    margin-bottom: 1.5px;
  }}
  .page-footer {{
    margin-top: auto;
    padding-top: 4px;
    border-top: 1px solid #cbd5e1;
    display: flex;
    justify-content: space-between;
    font-size: 7.2pt;
    color: #64748b;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<section class="page">
  <div class="banner">
    <h1>Data Compression Project: Lossy Quadtree Image Compression</h1>
    <p class="subtitle">Team 33 &nbsp;·&nbsp; Problem 2: Adaptive Quadtree Coding &nbsp;·&nbsp; Data: Personal Photos (Grayscale, 8-bit)</p>
  </div>

  <div class="meta-strip">
    <span><b>TEAM</b> = <code>33</code></span>
    <span><b>PROBLEM</b> = <code>2</code></span>
    <span><b>DATA</b> = <code>"photos"</code></span>
    <span><b>SETTINGS</b> = <code>[0, 8, 16, 32, 64]</code></span>
    <span><b>Submission File:</b> <code>submission/team_33.py</code></span>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="val">20 Photos</div><div class="lbl">4 categories × 5 images (3,742,720 px)</div></div>
    <div class="kpi"><div class="val">8.19× CR</div><div class="lbl">Whole dataset at T=64 (RMSE 9.77)</div></div>
    <div class="kpi"><div class="val">3.0–3.7×</div><div class="lbl">Lower RMSE than baseline at matched CR</div></div>
    <div class="kpi"><div class="val">44 / 44</div><div class="lbl">Unit &amp; audit tests passing (offline)</div></div>
  </div>

  <h2>1. Method Overview &amp; Algorithm Specification</h2>
  <p>
    Natural images contain large nearly flat regions (sky, walls, dark backgrounds, blank paper) alongside localized
    high-detail regions (edges, foliage, handwriting, city lights). Rather than allocating the same number of bits to
    every pixel like a uniform scalar quantizer, <b>quadtree compression</b> adapts block size to local image contrast:
    smooth regions collapse into a single 8-bit average while detailed regions recursively subdivide into smaller quadrants.
  </p>

  <h3>Exact Problem 2 Encoding Conventions</h3>
  <ol>
    <li><b>Edge-replicated padding (<code>pad_image(img, 64)</code>):</b> Images of arbitrary height <i>H</i> and width <i>W</i> are padded on the bottom and right by repeating the last row and column (<code>mode="edge"</code>) so both sides become multiples of 64. Already-aligned images receive zero padding.</li>
    <li><b>Tile grid (reading order):</b> The padded image is partitioned into non-overlapping 64×64 tiles processed left-to-right, top-to-bottom.</li>
    <li><b>Leaf criterion &amp; recursive splitting (<code>encode_block(block, threshold)</code>):</b>
      <ul>
        <li>If a block is <b>1×1</b>, emit its raw 8-bit pixel value directly (<b>no flag bit</b>).</li>
        <li>If a block is larger than 1×1 and <code>max(block) − min(block) &le; threshold</code>, emit flag <code>0</code> followed by its <b>half-up rounded average</b> <code>floor(mean(block) + 0.5)</code> stored as an unsigned 8-bit integer (not Python's banker's <code>round()</code>).</li>
        <li>Otherwise, emit flag <code>1</code> (split) and recurse in exact order: <b>Top-Left (TL), Top-Right (TR), Bottom-Left (BL), Bottom-Right (BR)</b>.</li>
      </ul>
    </li>
    <li><b>Standalone decoding (<code>decode_block(bits, pos, size)</code>, <code>decode_image(path)</code>):</b> Reads only the compressed binary <code>.qtc</code> file, unpacks the self-contained header, reconstructs every 64×64 tile depth-first in reading order, and crops back to <code>[:height, :width]</code>.</li>
  </ol>

  <h3>Walkthrough of the Official Specification Example (4×4 block, threshold T = 5)</h3>
  <div class="code-block">Input 4×4 block:  [[50, 50, 52, 51], [50, 51, 200, 10], [90, 90, 92, 91], [91, 90, 90, 92]]
Root (range 190 &gt; 5) → split (1):
  TL [[50,50],[50,51]] (range 1 &le; 5) → leaf (0) avg 50 (00110010)
  TR [[52,51],[200,10]] (range 190 &gt; 5) → split (1) → 1×1 pixels: 52, 51, 200, 10 (no flag bits)
  BL [[90,90],[91,90]] (range 1 &le; 5) → leaf (0) avg 90 (01011010)
  BR [[92,91],[90,92]] (range 2 &le; 5) → leaf (0) avg 91 (01011011)
Result: 61 bits (vs. 128 raw bits) → verified bit-for-bit identical in Member 3, Member 4, Member 6, and team_33.py.</div>

  <h2>2. Real Binary File Format &amp; Self-Contained Header (72 bits = 9 bytes)</h2>
  <p>
    Every compressed <code>.qtc</code> file is packed MSB-first into real bytes on disk via <code>write_bits(bits, path)</code>
    with 0–7 trailing <code>0</code> padding bits on the final byte. All metadata needed for standalone decoding lives inside a
    fixed <b>72-bit header</b> at byte offset 0. Because each tile's quadtree stream is self-delimiting, trailing zero padding bits
    are naturally ignored on decode without needing an extra payload-length field.
  </p>

  <table>
    <thead>
      <tr><th>Header Field</th><th>Size</th><th>Format / Range</th><th>Purpose in Standalone Decoder</th></tr>
    </thead>
    <tbody>
      <tr><td class="c"><code>magic</code></td><td class="c">16 bits</td><td class="c">ASCII <code>'QT'</code> (<code>0101000101010100</code>)</td><td>Identifies valid quadtree file; rejects corrupt inputs</td></tr>
      <tr><td class="c"><code>height</code></td><td class="c">16 bits</td><td class="c">Unsigned int (1..65,535)</td><td>Original image height for padded-grid sizing and final crop</td></tr>
      <tr><td class="c"><code>width</code></td><td class="c">16 bits</td><td class="c">Unsigned int (1..65,535)</td><td>Original image width for padded-grid sizing and final crop</td></tr>
      <tr><td class="c"><code>threshold</code></td><td class="c">8 bits</td><td class="c">Unsigned int (0..255)</td><td>Compression setting <code>T</code> stored with the compressed file</td></tr>
      <tr><td class="c"><code>tile_size</code></td><td class="c">16 bits</td><td class="c">Unsigned int (default <code>64</code>)</td><td>Square tile dimension used by encoder and decoder</td></tr>
    </tbody>
  </table>

  <div class="callout">
    <b>Compliance &amp; Rules Check:</b> Zero ready-made compression libraries are used anywhere in the codec
    (no <code>zlib</code>, <code>pickle</code>, <code>cv2.imencode</code>, <code>np.save</code>, <code>scipy</code>, or <code>sklearn</code>).
    Pillow is used solely to read/save images, NumPy for array math, and Matplotlib (lazily) for figures.
    Compression ratio is strictly computed from real on-disk file sizes: <b>CR = (8 × total pixels) / (8 × file bytes on disk)</b>.
    All 7 required top-level functions and exact parameter signatures live in <code>submission/team_33.py</code>.
  </div>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression</span>
    <span>Page 1 of 6</span>
  </div>
</section>

<!-- ==================== PAGE 2 ==================== -->
<section class="page">
  <h2>3. Personal Photo Dataset &amp; Preprocessing Pipeline</h2>
  <p>
    Our dataset consists of <b>20 personal photographs</b> organized evenly into <b>4 visual categories</b> (5 images per category),
    totaling <b>3,742,720 pixels</b> (<b>29,941,760 raw bits</b> = <b>3,655.0 KB</b> uncompressed at 8 bpp). Preprocessing in
    <code>src/preprocessing.py</code> reads raw phone photos (including <code>.heic</code> via <code>pillow-heif</code>, <code>.jpg</code>,
    and <code>.png</code>), applies EXIF orientation correction (<code>ImageOps.exif_transpose</code>), converts to 8-bit grayscale
    (<code>mode="L"</code>), resizes with Lanczos resampling so the longest side is at most <b>512 px</b> (preserving aspect ratio),
    and saves lossless PNG inputs under <code>data/processed/</code> so no extra JPEG artifacts affect our compressor.
  </p>

  <div class="fig-box" style="margin-top:6px;">
    <img src="../../outputs/figures/dataset_thumbnails.png" style="max-height:132mm;" alt="Dataset thumbnails">
    <div class="fig-cap"><b>Figure 1:</b> All 20 preprocessed 8-bit grayscale images grouped by category with post-resize dimensions (<i>W×H</i>).</div>
  </div>

  <h3>Dataset Category Characteristics &amp; Pixel Counts</h3>
  <table>
    <thead>
      <tr><th>Category</th><th>Images</th><th>Total Pixels</th><th>Raw Size (KB)</th><th>Visual Content &amp; Compression Profile</th></tr>
    </thead>
    <tbody>
      <tr><td><b>Outdoor</b></td><td class="c">5</td><td class="r">983,040</td><td class="r">960.0</td><td>Sunset skyline, highway, dog by sea, night street, rainy palms — mix of sky &amp; fine foliage</td></tr>
      <tr><td><b>Indoor</b></td><td class="c">5</td><td class="r">917,504</td><td class="r">896.0</td><td>Pizza table, seafood spread, pen drawing, cat, warm-lit desk — dense textures &amp; wood grain</td></tr>
      <tr><td><b>Text / Documents</b></td><td class="c">5</td><td class="r">968,704</td><td class="r">946.0</td><td>Lecture whiteboard + 4 handwritten engineering note pages — flat paper with sharp narrow strokes</td></tr>
      <tr><td><b>Low Light</b></td><td class="c">5</td><td class="r">873,472</td><td class="r">853.0</td><td>Cinema screen, night library roof, dim street, night portrait, cityscape — large smooth dark areas</td></tr>
      <tr><td><b>Total Dataset</b></td><td class="c"><b>20</b></td><td class="r"><b>3,742,720</b></td><td class="r"><b>3,655.0</b></td><td>All images verified 2-D <code>uint8</code>, longest side &le; 512 px (range 237×512 to 512×384)</td></tr>
    </tbody>
  </table>

  <h2>4. Uniform Quantizer Baseline (Lecture Reference)</h2>
  <p>
    Per the project specification, our baseline is the uniform scalar quantizer for bit depths <i>k</i> = 1, 2, …, 7 bits/pixel
    with quantization step <code>step = 256 / 2<sup>k</sup></code> (values 128, 64, 32, 16, 8, 4, 2). Each pixel maps to index
    <code>q = floor(p / step)</code> and reconstructs to the bin midpoint <code>q · step + step / 2</code>, bounding per-pixel error
    within <code>step / 2</code>. Because every pixel uses exactly <i>k</i> bits, <b>CR = 8 / <i>k</i></b> uniformly across all images.
  </p>

  <div class="callout">
    <b>Dataset Drive Link (Submission Item 3):</b>
    <a href="{html.escape(DATASET_DRIVE_LINK)}" style="color:#1d4ed8; text-decoration:underline; word-break:break-all;">{html.escape(DATASET_DRIVE_LINK)}</a>
  </div>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression</span>
    <span>Page 2 of 6</span>
  </div>
</section>

<!-- ==================== PAGE 3 ==================== -->
<section class="page">
  <h2>5. Compression Results &amp; Rate–Distortion Evaluation</h2>
  <p>
    All 20 images were compressed into real <code>.qtc</code> binary files for <code>SETTINGS = [0, 8, 16, 32, 64]</code>
    (100 files total) and decoded standalone before computing distortion. Every CR uses actual on-disk file bytes
    (72-bit header + tree flags + 8-bit leaf values + byte padding). Across all lossy operating points, the quadtree method
    <b>decisively outperforms</b> the uniform quantizer baseline — achieving <b>3.0× to 3.7× lower RMSE at matched CR</b>.
  </p>

  <h3>Table 1 — Quadtree Compression (Whole Dataset, 20 Images, 3,742,720 Pixels)</h3>
  <table>
    <thead>
      <tr>
        <th>Setting (<i>T</i>)</th><th>Size (KB)</th><th>Total CR</th><th>Global RMSE</th>
        <th>Max |err|</th><th>Worst-RMSE File</th><th>Worst-CR File</th>
      </tr>
    </thead>
    <tbody>
      {''.join(qt_rows_html)}
    </tbody>
  </table>

  <div class="two-col">
    <div>
      <h3>Table 2 — Uniform Quantizer Baseline (<i>k</i> = 1..7)</h3>
      <table>
        <thead>
          <tr><th><i>k</i></th><th>Step</th><th>CR</th><th>RMSE</th><th>Worst File (RMSE)</th></tr>
        </thead>
        <tbody>
          {''.join(base_rows_html)}
        </tbody>
      </table>
    </div>
    <div>
      <h3>Table 3 — Quadtree CR / RMSE by Category</h3>
      <table>
        <thead>
          <tr><th>Setting</th><th>Outdoor</th><th>Indoor</th><th>Text/Docs</th><th>Low Light</th></tr>
        </thead>
        <tbody>
          {''.join(cat_rows_html)}
        </tbody>
      </table>
    </div>
  </div>

  <div class="fig-box">
    <img src="../../outputs/figures/rd_curve_overall.png" style="max-height:61mm;" alt="Overall RD curve">
    <div class="fig-cap"><b>Figure 2:</b> Whole-dataset rate–distortion curve comparing quadtree (<i>T</i>=0..64) against the uniform quantizer (<i>k</i>=1..7). Lower is better.</div>
  </div>

  <div class="fig-box">
    <img src="../../outputs/figures/rd_curve_by_category.png" style="max-height:66mm;" alt="Category RD curves">
    <div class="fig-cap"><b>Figure 3:</b> Per-category rate–distortion curves (5 images each). Every category stays well below the uniform quantizer baseline.</div>
  </div>

  <p style="font-size:8.1pt; margin-top:2px;">
    <b>Key comparisons:</b> At <i>T</i>=32 (CR <b>4.13</b>, RMSE <b>5.19</b>), quadtree achieves higher compression and <b>3.56× lower RMSE</b>
    than baseline <i>k</i>=2 (CR 4.00, RMSE 18.50). At <i>T</i>=64 (CR <b>8.19</b>, RMSE <b>9.77</b>), it beats baseline <i>k</i>=1
    (CR 8.00, RMSE 34.42) by <b>3.52×</b>. The worst compressed file across all lossy settings is <code>outdoor_03.png</code>
    (high-frequency sea ripples + dog fur), dropping to CR 1.03 at <i>T</i>=8 and 2.65 at <i>T</i>=64 (RMSE 13.20). At <i>T</i>=0,
    quadtree is strictly lossless (RMSE 0.00) but expands data slightly (CR 0.977) due to tree flags on textured areas.
  </p>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression</span>
    <span>Page 3 of 6</span>
  </div>
</section>

<!-- ==================== PAGE 4 ==================== -->
<section class="page">
  <h2>6. Report Question 1 — Share of Split / Leaf Bits vs. Threshold</h2>
  <p>
    <b>Question:</b> <i>What share of your files is split/leaf bits, and how does it change with the threshold?</i>
  </p>
  <p>
    Parsing all 100 on-disk <code>.qtc</code> files partitions 100% of bits into 5 disjoint categories: <b>split flags</b>
    (<code>1</code> per internal node), <b>leaf flags</b> (<code>0</code> per multi-pixel leaf &gt;1×1), <b>leaf values</b>
    (8 bits per terminal leaf, including unflagged 1×1 pixels), the <b>72-bit header</b>, and <b>0–7 byte-padding bits</b>.
  </p>

  <table>
    <thead>
      <tr>
        <th><i>T</i></th><th>Split Flag Bits (%)</th><th>Leaf Flag Bits (%)</th>
        <th>Leaf Value Bits (%)</th><th>Header + Pad (%)</th><th>All Tree Flags</th><th>Split : Leaf (of Tree)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(bit_rows_html)}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="../../outputs/figures/bit_breakdown_overall.png" style="max-height:58mm;" alt="Bit breakdown">
    <div class="fig-cap"><b>Figure 4:</b> (a) 100% stacked composition of on-disk <code>.qtc</code> file bits. (b) Split-flag share stays nearly flat while leaf-flag share climbs 32×.</div>
  </div>

  <ul>
    <li><b>Leaf values dominate every file (90.85%–95.84%):</b> Compression comes primarily from replacing large groups of pixels with a single 8-bit average rather than shrinking the tree metadata.</li>
    <li><b>Split-flag share stays nearly constant (3.99% &rarr; 3.78%):</b> Absolute split nodes drop 8.86× (1,223,168 &rarr; 138,105), closely matching the 8.38× shrinkage in total file size.</li>
    <li><b>Leaf-flag share surges ~32× (0.167% &rarr; 5.331%):</b> As <i>T</i> increases, millions of <i>unflagged</i> 1×1 pixels merge into <i>flagged</i> multi-pixel leaves (51,276 &rarr; 194,935 flagged leaves, +3.8×) inside a smaller file. Consequently, total tree overhead more than doubles from <b>4.16% (<i>T</i>=0) to 9.11% (<i>T</i>=64)</b>, flipping the tree ratio from 96:4 split-dominated to 41:59 leaf-dominated.</li>
    <li><b>Header &amp; padding are negligible:</b> 72 bits/file (1,440 bits total) + &le;64 padding bits = 0.005%–0.041% of disk size.</li>
  </ul>

  <h2>7. Report Question 2 — Quadtree Block Outlines on 3 Representative Images</h2>
  <p>
    Figure 5 visualizes the adaptive leaf partitions at <b><i>T</i> = 32</b> across three distinct image types: mixed outdoor scenery,
    handwritten text notes, and a low-light cityscape.
  </p>

  <div class="fig-box">
    <img src="../../outputs/figures/quadtree_outlines.png" style="max-height:73mm;" alt="Quadtree outlines">
    <div class="fig-cap"><b>Figure 5:</b> Leaf boundaries overlaid on <code>outdoor_05.png</code> (57,057 leaves, CR 3.21, RMSE 5.30), <code>text_02.png</code> (53,649 leaves, CR 3.43, RMSE 4.55), and <code>lowlight_05.png</code> (22,335 visible leaves, CR 5.88, RMSE 4.35) at <i>T</i> = 32.</div>
  </div>

  <p style="font-size:8.4pt;">
    Large 32×32 and 64×64 leaves form naturally over the smooth cloudy sky/road (<code>outdoor_05</code>), blank notebook margins
    (<code>text_02</code>), and dark night sky (<code>lowlight_05</code>). Conversely, palm fronds, fence bars, handwriting strokes,
    and bright city lights recursively split down to 4×4, 2×2, and 1×1 blocks. Although <code>text_02</code> has flat paper
    background, narrow strokes force <b>53,649 leaves</b> — more than double <code>lowlight_05</code>'s <b>22,335 visible leaves</b>.
  </p>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression</span>
    <span>Page 4 of 6</span>
  </div>
</section>

<!-- ==================== PAGE 5 ==================== -->
<section class="page">
  <h2>8. Report Question 3 — When Does It Look Blocky, and Does RMSE Show It?</h2>
  <p>
    <b>Question:</b> <i>When does the image look blocky, and does the RMSE show it?</i>
  </p>
  <p>
    Because every leaf replaces a potentially sloped or textured region with one constant gray value, adjacent leaves exhibit
    artificial steps along their shared border. We quantify visible blocking using the <b>seam error jump</b>
    (mean <code>|(R<sub>a</sub>−R<sub>b</sub>) − (O<sub>a</sub>−O<sub>b</sub>)| = |e<sub>a</sub>−e<sub>b</sub>|</code> across adjacent
    pixels in different leaves), <b>pixel-weighted mean leaf side</b>, and the share of pixels inside large leaves (&ge;16 px and &ge;32 px).
  </p>

  <table>
    <thead>
      <tr>
        <th><i>T</i></th><th>RMSE</th><th>Seam Jump</th><th>Boundary Edge Frac.</th>
        <th>Mean Leaf Side</th><th>Pixels in &ge;16 px</th><th>Pixels in &ge;32 px</th><th>Max |err|</th>
      </tr>
    </thead>
    <tbody>
      {''.join(blk_rows_html)}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="../../outputs/figures/blockiness_examples.png" style="max-height:66mm;" alt="Blockiness examples">
    <div class="fig-cap"><b>Figure 6:</b> Decoded reconstructions and zoomed crops of <code>outdoor_05.png</code> across <i>T</i> = 8, 16, 32, 64 showing progressive onset of rectangular patches.</div>
  </div>

  <div class="fig-box">
    <img src="../../outputs/figures/blockiness_vs_rmse.png" style="max-height:60mm;" alt="Blockiness vs RMSE">
    <div class="fig-cap"><b>Figure 7:</b> Quantitative comparison of RMSE, introduced seam error jump, boundary fraction, and large-leaf pixel share across thresholds and per-image records.</div>
  </div>

  <div class="two-col" style="margin-top:3px;">
    <div class="callout" style="margin:0;">
      <b>When does the image look blocky?</b><br>
      <b>T = 0, 8:</b> Clean; virtually indistinguishable from the original (mean leaf 4.8 px, seam jump 0.63).<br>
      <b>T = 16:</b> <i>Mild blocking starts</i> in smooth sky gradients &amp; dark shadows (16.9% of pixels in &ge;16 px leaves, seam 1.56).<br>
      <b>T = 32:</b> <i>Clearly blocky</i> in sky, signboard, pavement, and low-light areas (29.1% &ge;16 px, seam 3.72).<br>
      <b>T = 64:</b> <i>Strongly blocky</i> (44.4% &ge;16 px, 27.4% &ge;32 px, seam 8.60); low light shows giant squares earliest (64.5% &ge;16 px), while text blurs thin strokes instead.
    </div>
    <div class="callout warn" style="margin:0;">
      <b>Does RMSE show it?</b><br>
      <b>Yes, for overall severity across <i>T</i>:</b> RMSE grows monotonically for all 20 images and tracks seam jump tightly across all 100 runs (Pearson <b>r = 0.976</b>, Spearman <b>&rho; = 0.988</b>).<br>
      <b>No, not as a dedicated blockiness metric:</b> Within a single threshold, correlation drops sharply (<b>r = 0.59–0.81</b>). At <i>T</i>=64, <code>lowlight_05</code> has <b>lower RMSE ({float(ll64['rmse']):.2f})</b> than <code>text_02</code> ({float(tx64['rmse']):.2f}), yet a <b>higher seam jump ({float(ll64['seam_error_jump']):.2f} vs. {float(tx64['seam_error_jump']):.2f})</b> and far larger leaves ({float(ll64['pixel_weighted_leaf_size']):.1f} vs. {float(tx64['pixel_weighted_leaf_size']):.1f} px). Boundary-edge fraction even <i>falls</i> (0.968&rarr;0.214) as seams grow fewer but harsher.
    </div>
  </div>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression</span>
    <span>Page 5 of 6</span>
  </div>
</section>

<!-- ==================== PAGE 6 ==================== -->
<section class="page p6-tight">
  <h2>9. Final Integration, Verification Audit &amp; Live Execution</h2>
  <p>
    Member 7 consolidated the modular codebase (<code>src/member1..6</code>) into a single, self-contained submission script
    <b><code>submission/team_33.py</code></b> with zero imports from <code>src.*</code>, zero disallowed libraries (AST-verified),
    and zero import-time side effects (no I/O, stdout, or Matplotlib GUI backend initialization on import).
  </p>

  <h3>Verification Suite Summary (<code>tests/test_member7_final_integration.py</code> &amp; Members 1–6)</h3>
  <table>
    <thead>
      <tr><th>Verification Check</th><th>What Was Tested</th><th>Result</th></tr>
    </thead>
    <tbody>
      <tr><td><b>Top-level constants &amp; signatures</b></td><td><code>TEAM=33</code>, <code>PROBLEM=2</code>, <code>DATA="photos"</code>, <code>SETTINGS=[0,8,16,32,64]</code>; exact parameter lists for all 7 functions (fixed <code>encode_image(img, path, setting)</code> to strictly 3 args)</td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Banned-library &amp; import hygiene</b></td><td>AST scan rejects <code>zlib</code>, <code>gzip</code>, <code>pickle</code>, <code>scipy</code>, <code>sklearn</code>, <code>cv2</code>, <code>np.save</code>; fresh-subprocess import outputs empty stdout/stderr &amp; does not load <code>matplotlib</code></td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Half-up rounding (.5 cases)</b></td><td><code>2×2</code> blocks with means 0.5, 2.5, 4.5, 254.5 round up to <b>1, 3, 5, 255</b> via <code>floor(mean + 0.5)</code></td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Direct function edge cases</b></td><td><code>write_bits("101", p)</code> &rarr; <code>8</code> bits (<code>0xA0</code>); <code>write_bits("", p)</code> &rarr; <code>0</code> bytes; aligned <code>pad_image</code> adds no padding; 1×1 <code>encode_block</code>/<code>decode_block</code> uses 8 bits with no flag</td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Shape, pattern &amp; threshold extremes</b></td><td>Shapes <code>1×1</code> to <code>511×333</code>; black, white, gray, 0/255 checkerboard, gradient, noise; <i>T</i>=0 exact lossless; <i>T</i>=255 collapses tiles to 9 bits; <code>max|err| &le; T</code></td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Strict standalone decoding</b></td><td>Encoded image copied as raw bytes into an isolated temp directory (original array &amp; path removed); <code>decode_image()</code> rebuilds exact <code>uint8</code> shape &amp; pixels</td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
      <tr><td><b>Full 20-image CR / RMSE audit</b></td><td>100 real <code>.qtc</code> files checked: <code>st_size×8</code> = 72 header + split + leaf flag + leaf value + pad bits; CR and RMSE match CSVs to 6 decimals</td><td class="c" style="color:#15803d;"><b>PASS</b></td></tr>
    </tbody>
  </table>

  <div class="callout">
    <b>Live Benchmark &amp; Test Result:</b> {html.escape(benchmark_text)}<br>
    <b>Reproduce live:</b> <code>python submission/team_33.py</code> &nbsp;|&nbsp;
    <code>python -m unittest discover -s tests -v</code>
  </div>

  <h2>10. Team Contributions (&ldquo;Who Did What&rdquo;)</h2>
  <p style="font-size:8.3pt;">
    Each team member implemented, tested, and documented their assigned component; all members can explain and modify their
    section live during the project discussion.
  </p>
  <table>
    <thead>
      <tr>
        <th style="width:11%;">Role</th>
        <th style="width:24%;">Name / Student ID</th>
        <th style="width:36%;">Responsibilities &amp; Deliverables</th>
        <th style="width:29%;">Primary Files</th>
      </tr>
    </thead>
    <tbody>
      {''.join(member_rows_html)}
    </tbody>
  </table>

  <h2>11. Key Takeaways &amp; Conclusions</h2>
  <ul style="font-size:8.0pt; line-height:1.28;">
    <li><b>Quadtree decisively beats uniform quantization:</b> At <i>T</i> = 8..64, RMSE is <b>3.0×–3.7× lower</b> than the uniform quantizer at the same CR, reaching <b>8.19× overall CR</b> (14.85× on low-light photos) at <i>T</i> = 64 with RMSE 9.77.</li>
    <li><b>Operating-point guidance:</b> Use <b><i>T</i> = 8 or 16</b> for visually clean results without distracting blockiness (CR 1.88–2.60, RMSE 1.31–2.64). <b><i>T</i> = 32–64</b> maximizes compression at the cost of visible square patches in smooth areas.</li>
    <li><b>Tree overhead tradeoff:</b> Split flags stay near ~4% of bits across all settings, while leaf flags grow from 0.17% to 5.33% as unflagged 1×1 pixels merge into flagged blocks; at <i>T</i> = 0 this overhead pushes CR slightly below 1 (0.9772).</li>
    <li><b>Quality assessment:</b> RMSE reliably tracks overall severity across thresholds (<i>r</i> = 0.976 with seam jump), but should be paired with structural metrics (seam jump, leaf size) and visual outlines when comparing blockiness across images at a fixed threshold.</li>
  </ul>

  <div class="page-footer">
    <span>Team 33 — Problem 2: Quadtree Image Compression &nbsp;·&nbsp; Live Discussion Ready</span>
    <span>Page 6 of 6</span>
  </div>
</section>

</body>
</html>
"""


def compile_pdf(html_path: Path, pdf_path: Path) -> None:
    """Compile HTML to A4 PDF via headless Google Chrome."""
    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Chrome PDF export failed (rc={proc.returncode}): {proc.stderr}")


def main() -> None:
    thumb_path = FIGURES_DIR / "dataset_thumbnails.png"
    generate_dataset_thumbnails(thumb_path)
    print(f"Generated thumbnails: {thumb_path}")

    benchmark_file = REPORT_DIR / "live_benchmark.txt"
    benchmark_text = (
        benchmark_file.read_text(encoding="utf-8").strip()
        if benchmark_file.exists()
        else LIVE_BENCHMARK_SUMMARY
    )

    html_content = build_html(benchmark_text)
    HTML_PATH.write_text(html_content, encoding="utf-8")
    print(f"Generated HTML: {HTML_PATH}")

    compile_pdf(HTML_PATH, PDF_PATH)
    print(f"Generated PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
