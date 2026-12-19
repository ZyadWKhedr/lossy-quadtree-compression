from pathlib import Path
import math
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.member2_bitstream import encode_header, read_bits, write_bits
from src.member3_encoder import encode_block
from src.member6_visualization import (
    aggregate_by_category,
    aggregate_overall,
    build_leaf_maps,
    build_outline_segments,
    compute_blockiness_metrics,
    evaluate_quadtree,
    make_bit_breakdown_rows,
    parse_compressed_file,
    parse_quadtree_block,
    run_analysis,
)


OFFICIAL_EXAMPLE_BITS = (
    "1"
    + "0" + "00110010"
    + "1" + "00110100" + "00110011" + "11001000" + "00001010"
    + "0" + "01011010"
    + "0" + "01011011"
)


class TestMember6Visualization(unittest.TestCase):
    def test_parse_official_example_bits(self) -> None:
        self.assertEqual(len(OFFICIAL_EXAMPLE_BITS), 61)
        info, next_pos = parse_quadtree_block(
            OFFICIAL_EXAMPLE_BITS, 0, 4, collect_leaves=True
        )
        self.assertEqual(next_pos, 61)
        self.assertEqual(info.split_bits, 2)
        self.assertEqual(info.leaf_flag_bits, 3)
        self.assertEqual(info.leaf_value_bits, 56)
        self.assertEqual(info.tree_bits, 5)
        self.assertEqual(info.split_nodes, 2)
        self.assertEqual(info.leaf_nodes, 7)
        self.assertEqual(info.single_pixel_leaves, 4)
        self.assertEqual(info.leaf_size_counts, {1: 4, 2: 3})
        self.assertEqual(
            info.leaves,
            [
                (0, 0, 2, 50),
                (0, 2, 1, 52),
                (0, 3, 1, 51),
                (1, 2, 1, 200),
                (1, 3, 1, 10),
                (2, 0, 2, 90),
                (2, 2, 2, 91),
            ],
        )

    def test_parse_block_respects_starting_position(self) -> None:
        suffix = "0" + format(123, "08b")
        bits = "111" + OFFICIAL_EXAMPLE_BITS + suffix
        info, pos = parse_quadtree_block(bits, 3, 4)
        self.assertEqual(pos, 3 + 61)
        self.assertEqual(info.split_bits, 2)
        info2, pos2 = parse_quadtree_block(bits, pos, 2)
        self.assertEqual(pos2, len(bits))
        self.assertEqual(info2.leaf_nodes, 1)
        self.assertEqual(info2.leaf_value_bits, 8)

    def test_parse_block_rejects_malformed_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_quadtree_block("", 0, 2)
        with self.assertRaises(ValueError):
            parse_quadtree_block("0" + "0" * 7, 0, 2)
        with self.assertRaises(ValueError):
            parse_quadtree_block("1" + "0" * 8, 0, 2)
        with self.assertRaises(ValueError):
            parse_quadtree_block("2" + "0" * 8, 0, 2)
        with self.assertRaises(ValueError):
            parse_quadtree_block("0" * 9, 0, 3)
        with self.assertRaises(ValueError):
            parse_quadtree_block("0" * 9, -1, 2)

    def test_parse_compressed_file_roundtrip(self) -> None:
        # Small 70x90 random image exercises padding and multiple tiles.
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, size=(70, 90), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.qtc"
            from src.member5_integration import encode_image

            encode_image(image, path, 16)
            analysis = parse_compressed_file(path, collect_leaves=True)
            self.assertEqual(analysis["total_bits"], path.stat().st_size * 8)
            self.assertEqual(analysis["metadata"]["height"], 70)
            self.assertEqual(analysis["metadata"]["width"], 90)
            self.assertEqual(analysis["metadata"]["threshold"], 16)
            total = (
                analysis["header_bits"]
                + analysis["split_bits"]
                + analysis["leaf_flag_bits"]
                + analysis["leaf_value_bits"]
                + analysis["padding_bits"]
            )
            self.assertEqual(total, analysis["total_bits"])
            self.assertEqual(len(analysis["leaves"]), analysis["leaf_nodes"])
            # The leaf histogram must account for every terminal node.
            self.assertEqual(
                sum(analysis["leaf_size_counts"].values()), analysis["leaf_nodes"]
            )

    def test_build_leaf_maps_and_outline_segments(self) -> None:
        leaves = [
            (0, 0, 2, 50),
            (0, 2, 2, 60),
            (2, 0, 2, 70),
            (2, 2, 2, 80),
        ]
        labels, sizes = build_leaf_maps(leaves, 4, 4)
        self.assertEqual(labels.shape, (4, 4))
        self.assertTrue(np.all(sizes == 2))
        self.assertEqual(len(np.unique(labels)), 4)
        # Duplicate shared edges are merged; padding-only leaves are ignored.
        segments = build_outline_segments(leaves, 4, 4)
        self.assertEqual(len(segments), 12)

        clipped = build_outline_segments(
            [(0, 0, 4, 1), (0, 4, 4, 2)], height=4, width=5
        )
        # The second leaf lies entirely outside the 5-pixel-wide original.
        self.assertTrue(
            all(max(p[0][0], p[1][0]) <= 4.5 for p in clipped)
        )
        self.assertTrue(
            all(max(p[0][1], p[1][1]) <= 3.5 for p in clipped)
        )

    def test_blockiness_metrics_simple(self) -> None:
        original = np.full((4, 4), 100, dtype=np.uint8)
        reconstructed = original.copy()
        reconstructed[0:2, 2:4] = 110  # error +10 only in the top-right leaf
        leaves = [
            (0, 0, 2, 100),
            (0, 2, 2, 110),
            (2, 0, 2, 100),
            (2, 2, 2, 100),
        ]
        metrics = compute_blockiness_metrics(original, reconstructed, leaves)
        self.assertEqual(metrics["boundary_edges"], 8)
        self.assertEqual(metrics["total_adjacent_edges"], 24)
        self.assertAlmostEqual(metrics["boundary_edge_fraction"], 8 / 24)
        # Two horizontal and two vertical seams see an error jump of 10.
        self.assertAlmostEqual(metrics["seam_error_jump"], 40.0 / 8.0)
        self.assertAlmostEqual(metrics["pixel_weighted_leaf_size"], 2.0)
        self.assertEqual(metrics["large16_pixel_fraction"], 0.0)
        self.assertEqual(metrics["max_abs_error"], 10)

        identical = compute_blockiness_metrics(original, original, leaves)
        self.assertEqual(identical["seam_error_jump"], 0.0)
        self.assertEqual(identical["max_abs_error"], 0)

    def test_evaluate_and_aggregate_tiny_dataset(self) -> None:
        rng = np.random.default_rng(3)
        smooth = np.tile(np.arange(32, dtype=np.uint8), (24, 1))
        noisy = rng.integers(0, 256, size=(20, 28), dtype=np.uint8)
        dataset = [
            ("category_1_outdoor", "smooth.png", smooth),
            ("category_2_indoor", "noisy.png", noisy),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            records = evaluate_quadtree(
                dataset,
                settings=[0, 16, 64],
                compressed_dir=tmp_path / "compressed",
                reconstructed_dir=tmp_path / "reconstructed",
            )
            self.assertEqual(len(records), 6)

            for record in records:
                self.assertEqual(
                    record["header_bits"]
                    + record["split_bits"]
                    + record["leaf_flag_bits"]
                    + record["leaf_value_bits"]
                    + record["padding_bits"],
                    record["file_bits"],
                )
                self.assertEqual(record["file_bits"], record["file_bytes"] * 8)
                self.assertEqual(
                    record["file_bits"],
                    int(record["tree_bits"])
                    + record["header_bits"]
                    + record["leaf_value_bits"]
                    + record["padding_bits"],
                )
                self.assertAlmostEqual(
                    record["cr"],
                    round(8.0 * record["pixels"] / record["file_bits"], 6),
                )
                self.assertAlmostEqual(
                    record["rmse"],
                    round(math.sqrt(record["sse"] / record["pixels"]), 6),
                    places=5,
                )
                # The 72-bit header is always present in each real file.
                self.assertEqual(record["header_bits"], 72)
                if record["setting"] == 0:
                    self.assertEqual(record["rmse"], 0.0)
                    self.assertEqual(record["max_abs_error"], 0)

            for setting in (0, 16, 64):
                setting_rows = [r for r in records if r["setting"] == setting]
                decoded = np.asarray(
                    Image.open(
                        tmp_path
                        / "reconstructed"
                        / "category_1_outdoor"
                        / f"smooth_t{setting}.png"
                    )
                )
                self.assertEqual(decoded.shape, smooth.shape)
                self.assertEqual(decoded.dtype, np.uint8)
                qtc = tmp_path / "compressed" / "category_1_outdoor" / f"smooth_t{setting}.qtc"
                self.assertEqual(qtc.stat().st_size * 8, setting_rows[0]["file_bits"])

            overall = aggregate_overall(records)
            by_category = aggregate_by_category(records)
            self.assertEqual(len(overall), 3)
            self.assertEqual(len(by_category), 6)

            for row in overall:
                self.assertEqual(row["images"], 2)
                self.assertEqual(
                    row["file_bits"],
                    sum(
                        r["file_bits"]
                        for r in by_category
                        if r["setting"] == row["setting"]
                    ),
                )
                self.assertAlmostEqual(
                    row["cr"],
                    round(row["original_bits"] / row["file_bits"], 6),
                )
                pct_sum = (
                    row["split_bit_pct"]
                    + row["leaf_flag_pct"]
                    + row["leaf_value_pct"]
                    + row["header_pct"]
                    + row["padding_pct"]
                )
                self.assertAlmostEqual(pct_sum, 100.0, places=4)
                breakdown = make_bit_breakdown_rows([row])[0]
                self.assertAlmostEqual(
                    breakdown["split_share_of_tree_pct"]
                    + breakdown["leaf_flag_share_of_tree_pct"],
                    100.0,
                    places=4,
                )

            rmse_overall = [
                round(r["rmse"], 6)
                for r in overall
            ]
            self.assertEqual(rmse_overall, sorted(rmse_overall))
            self.assertEqual(overall[0]["rmse"], 0.0)

    def test_run_analysis_writes_tables_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            for category, name, shift in (
                ("category_1_outdoor", "a.png", 0),
                ("category_2_indoor", "b.png", 40),
            ):
                (processed / category).mkdir(parents=True)
                rows = np.arange(24, dtype=np.int32)[:, None] * 3
                cols = np.arange(32, dtype=np.int32)[None, :] * 2
                image = ((rows + cols + shift) % 256).astype(np.uint8)
                image[10:18, 12:22] = (
                    (image[10:18, 12:22].astype(np.int32) + 90) % 256
                ).astype(np.uint8)
                Image.fromarray(image).save(processed / category / name)

            results = run_analysis(
                processed_dir=processed,
                compressed_dir=root / "compressed",
                reconstructed_dir=root / "reconstructed",
                figures_dir=root / "figures",
                results_dir=root / "results",
                settings=[0, 16, 64],
                make_figures=True,
            )
            self.assertEqual(len(results["overall"]), 3)
            for name in (
                "quadtree_overall.csv",
                "quadtree_by_category.csv",
                "quadtree_per_image.csv",
                "bit_breakdown_overall.csv",
                "bit_breakdown_by_category.csv",
                "blockiness_overall.csv",
                "blockiness_by_category.csv",
                "baseline_overall.csv",
            ):
                self.assertTrue((root / "results" / name).exists(), name)

            for name in (
                "rd_curve_overall.png",
                "rd_curve_by_category.png",
                "rd_curve_category_1_outdoor.png",
                "rd_curve_category_2_indoor.png",
                "bit_breakdown_overall.png",
                "bit_breakdown_by_category.png",
                "blockiness_vs_rmse.png",
            ):
                figure = root / "figures" / name
                self.assertTrue(figure.exists(), name)
                self.assertGreater(figure.stat().st_size, 1000, name)


if __name__ == "__main__":
    unittest.main()
