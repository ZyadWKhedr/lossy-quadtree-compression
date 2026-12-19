"""Member 7 — Final integration, specification compliance, edge-case & CR audit tests."""

from __future__ import annotations

import ast
import csv
import importlib.util
import inspect
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEAM_FILE = PROJECT_ROOT / "submission" / "team_33.py"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
COMPRESSED_M5_DIR = PROJECT_ROOT / "outputs" / "compressed"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _load_team_module():
    spec = importlib.util.spec_from_file_location("team_33", TEAM_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {TEAM_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["team_33"] = module
    spec.loader.exec_module(module)
    return module


team_33 = _load_team_module()


class TestMember7FinalIntegration(unittest.TestCase):
    def test_clean_import_has_no_side_effects_or_gui_backend(self) -> None:
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('t33', r'{TEAM_FILE}'); "
            "mod = importlib.util.module_from_spec(spec); "
            "sys.modules['t33'] = mod; "
            "spec.loader.exec_module(mod); "
            "assert 'matplotlib' not in sys.modules, 'matplotlib imported at module level'; "
            "assert 'src' not in sys.modules, 'src package imported by standalone file'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertEqual(proc.stdout, "")
        self.assertEqual(proc.stderr, "")

    def test_required_constants_and_exact_signatures(self) -> None:
        self.assertEqual(team_33.TEAM, 33)
        self.assertEqual(team_33.PROBLEM, 2)
        self.assertEqual(team_33.DATA, "photos")
        self.assertEqual(team_33.SETTINGS, [0, 8, 16, 32, 64])

        expected_signatures = {
            "write_bits": ["bits", "path"],
            "read_bits": ["path"],
            "pad_image": ["img", "tile"],
            "encode_block": ["block", "threshold"],
            "decode_block": ["bits", "pos", "size"],
            "encode_image": ["img", "path", "setting"],
            "decode_image": ["path"],
        }
        for func_name, expected_params in expected_signatures.items():
            fn = getattr(team_33, func_name)
            actual_params = list(inspect.signature(fn).parameters.keys())
            self.assertEqual(actual_params, expected_params, f"Signature mismatch for {func_name}")

        # Also verify src.member5_integration.encode_image has exact 3 parameters.
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from src.member5_integration import encode_image as m5_encode_image

        self.assertEqual(
            list(inspect.signature(m5_encode_image).parameters.keys()),
            ["img", "path", "setting"],
        )

    def test_no_disallowed_libraries_or_calls_in_submission(self) -> None:
        source = TEAM_FILE.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(TEAM_FILE))

        banned_modules = {
            "zlib",
            "gzip",
            "bz2",
            "lzma",
            "pickle",
            "scipy",
            "sklearn",
            "cv2",
            "src",
        }
        banned_attrs = {"imencode", "savez", "savez_compressed"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, banned_modules, f"Banned import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, banned_modules, f"Banned import from: {node.module}")
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, banned_attrs, f"Banned call attribute: {node.attr}")
                if isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr == "save":
                    self.fail("Banned call: np.save")

    def test_half_up_rounding_dot_five_convention(self) -> None:
        # Half-up: floor(avg + 0.5). Banker's round() would round 0.5->0, 2.5->2, 4.5->4, 254.5->254.
        cases = [
            (np.array([[0, 1], [0, 1]], dtype=np.uint8), 1),
            (np.array([[2, 3], [2, 3]], dtype=np.uint8), 3),
            (np.array([[4, 5], [4, 5]], dtype=np.uint8), 5),
            (np.array([[254, 255], [254, 255]], dtype=np.uint8), 255),
        ]
        for block, expected_val in cases:
            bits = team_33.encode_block(block, 5)
            self.assertEqual(bits, "0" + f"{expected_val:08b}")
            decoded, next_pos = team_33.decode_block(bits, 0, 2)
            self.assertEqual(next_pos, 9)
            self.assertTrue(np.all(decoded == expected_val))

    def test_direct_function_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # write_bits("101", path) -> returns 8 padded on-disk bits (0b10100000 = 0xA0)
            p_short = tmp_path / "short.bin"
            written = team_33.write_bits("101", p_short)
            self.assertEqual(written, 8)
            self.assertEqual(p_short.stat().st_size, 1)
            self.assertEqual(p_short.read_bytes(), b"\xa0")
            self.assertEqual(team_33.read_bits(p_short), "10100000")

            # write_bits("", path) -> returns 0 bits, 0-byte file
            p_empty = tmp_path / "empty.bin"
            written_empty = team_33.write_bits("", p_empty)
            self.assertEqual(written_empty, 0)
            self.assertEqual(p_empty.stat().st_size, 0)
            self.assertEqual(team_33.read_bits(p_empty), "")

        # pad_image on already-aligned dimensions -> zero extra padding
        aligned_64 = np.arange(64 * 64, dtype=np.int32).reshape(64, 64) % 256
        aligned_64 = aligned_64.astype(np.uint8)
        padded_64 = team_33.pad_image(aligned_64, 64)
        self.assertEqual(padded_64.shape, (64, 64))
        np.testing.assert_array_equal(padded_64, aligned_64)

        aligned_rect = (np.arange(128 * 192, dtype=np.int32).reshape(128, 192) % 256).astype(np.uint8)
        padded_rect = team_33.pad_image(aligned_rect, 64)
        self.assertEqual(padded_rect.shape, (128, 192))
        np.testing.assert_array_equal(padded_rect, aligned_rect)

        # pad_image on 1x1 repeats single pixel to 64x64
        single = np.array([[77]], dtype=np.uint8)
        padded_single = team_33.pad_image(single, 64)
        self.assertEqual(padded_single.shape, (64, 64))
        self.assertTrue(np.all(padded_single == 77))

        # Direct 1x1 encode_block / decode_block: 8 bits, NO flag bit
        for value in (0, 42, 128, 255):
            block = np.array([[value]], dtype=np.uint8)
            bits = team_33.encode_block(block, 0)
            self.assertEqual(len(bits), 8)
            self.assertEqual(bits, f"{value:08b}")
            decoded, next_pos = team_33.decode_block(bits, 0, 1)
            self.assertEqual(next_pos, 8)
            self.assertEqual(decoded.shape, (1, 1))
            self.assertEqual(decoded.dtype, np.uint8)
            self.assertEqual(int(decoded[0, 0]), value)

        # Official PDF 4x4 example at threshold=5
        pdf_block = np.array(
            [
                [50, 50, 52, 51],
                [50, 51, 200, 10],
                [90, 90, 92, 91],
                [91, 90, 90, 92],
            ],
            dtype=np.uint8,
        )
        pdf_bits = team_33.encode_block(pdf_block, 5)
        self.assertEqual(len(pdf_bits), 61)
        self.assertEqual(
            pdf_bits,
            "1000110010100110100001100111100100000001010001011010001011011",
        )
        recon_pdf, pos_pdf = team_33.decode_block(pdf_bits, 0, 4)
        self.assertEqual(pos_pdf, 61)
        expected_pdf = np.array(
            [
                [50, 50, 52, 51],
                [50, 50, 200, 10],
                [90, 90, 91, 91],
                [90, 90, 91, 91],
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(recon_pdf, expected_pdf)

    def test_image_shapes_patterns_and_threshold_extremes(self) -> None:
        rng = np.random.default_rng(2026)
        shapes = [(1, 1), (1, 65), (65, 1), (7, 13), (63, 65), (64, 64), (128, 192), (511, 333)]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Test diverse shapes with lossless (T=0) and max-lossy (T=255)
            for idx, (h, w) in enumerate(shapes):
                img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
                p0 = tmp_path / f"shape_{idx}_t0.qtc"
                written0 = team_33.encode_image(img, p0, 0)
                self.assertEqual(written0, p0.stat().st_size * 8)
                dec0 = team_33.decode_image(p0)
                self.assertEqual(dec0.shape, (h, w))
                self.assertEqual(dec0.dtype, np.uint8)
                np.testing.assert_array_equal(dec0, img)

                p255 = tmp_path / f"shape_{idx}_t255.qtc"
                written255 = team_33.encode_image(img, p255, 255)
                tiles = math.ceil(h / 64) * math.ceil(w / 64)
                expected_bits = math.ceil((72 + tiles * 9) / 8) * 8
                self.assertEqual(written255, expected_bits)
                dec255 = team_33.decode_image(p255)
                self.assertEqual(dec255.shape, (h, w))
                self.assertEqual(dec255.dtype, np.uint8)

            # Test extreme pixel patterns across all required settings
            y, x = np.indices((96, 130))
            patterns = {
                "black": np.zeros((96, 130), dtype=np.uint8),
                "white": np.full((96, 130), 255, dtype=np.uint8),
                "midgray": np.full((96, 130), 128, dtype=np.uint8),
                "checkerboard": (((y + x) % 2) * 255).astype(np.uint8),
                "gradient": ((y * 2 + x) % 256).astype(np.uint8),
                "noise": rng.integers(0, 256, size=(96, 130), dtype=np.uint8),
            }
            for name, img in patterns.items():
                for setting in team_33.SETTINGS:
                    path = tmp_path / f"{name}_t{setting}.qtc"
                    team_33.encode_image(img, path, setting)
                    decoded = team_33.decode_image(path)
                    self.assertEqual(decoded.shape, img.shape)
                    max_err = int(np.max(np.abs(img.astype(np.int32) - decoded.astype(np.int32))))
                    self.assertLessEqual(max_err, setting, f"{name} T={setting} max_err={max_err}")
                    if setting == 0:
                        np.testing.assert_array_equal(decoded, img)

    def test_strict_standalone_decoding_isolated_file(self) -> None:
        rng = np.random.default_rng(99)
        original = rng.integers(0, 256, size=(73, 137), dtype=np.uint8)
        expected_shape = original.shape

        with tempfile.TemporaryDirectory() as encode_dir, tempfile.TemporaryDirectory() as decode_dir:
            src_qtc = Path(encode_dir) / "encoded.qtc"
            team_33.encode_image(original, src_qtc, 0)
            expected_copy = original.copy()

            raw_bytes = src_qtc.read_bytes()
            src_qtc.unlink()
            del original  # Remove original reference before decoding

            isolated_qtc = Path(decode_dir) / "only_this_file.qtc"
            isolated_qtc.write_bytes(raw_bytes)

            # Decode using only the isolated binary file
            decoded = team_33.decode_image(isolated_qtc)
            self.assertEqual(decoded.shape, expected_shape)
            self.assertEqual(decoded.dtype, np.uint8)
            np.testing.assert_array_equal(decoded, expected_copy)

        # Also verify cross-compatibility with Member 5's existing .qtc file
        existing_qtc = COMPRESSED_M5_DIR / "threshold_32" / "category_1_outdoor" / "outdoor_05.qtc"
        if existing_qtc.exists():
            with tempfile.TemporaryDirectory() as iso_dir:
                iso_copy = Path(iso_dir) / "outdoor_05.qtc"
                shutil.copy2(existing_qtc, iso_copy)
                decoded_ext = team_33.decode_image(iso_copy)
                self.assertEqual(decoded_ext.shape, (512, 384))
                self.assertEqual(decoded_ext.dtype, np.uint8)

    def test_full_dataset_cr_rmse_and_bit_accounting_match_csv(self) -> None:
        dataset = team_33.load_processed_dataset(PROCESSED_DIR)
        self.assertGreaterEqual(len(dataset), 20)

        with tempfile.TemporaryDirectory() as tmp:
            qt_rows = team_33.evaluate_quadtree_dataset(dataset, team_33.SETTINGS, Path(tmp))

        with (RESULTS_DIR / "quadtree_overall.csv").open("r", encoding="utf-8") as file:
            expected_by_setting = {int(r["setting"]): r for r in csv.DictReader(file)}

        for row in qt_rows:
            setting = int(row["setting"])
            exp = expected_by_setting[setting]
            self.assertEqual(row["file_bits"], int(exp["file_bits"]), f"file_bits mismatch at T={setting}")
            self.assertAlmostEqual(row["cr"], float(exp["cr"]), places=5, msg=f"CR mismatch at T={setting}")
            self.assertAlmostEqual(row["rmse"], float(exp["rmse"]), places=5, msg=f"RMSE mismatch at T={setting}")
            self.assertEqual(row["header_bits"], 72 * len(dataset))
            self.assertLessEqual(row["padding_bits"], 7 * len(dataset))


if __name__ == "__main__":
    unittest.main()
