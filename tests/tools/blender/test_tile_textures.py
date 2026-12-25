"""Synthetic tests for procedural grayscale stroke tiles (issue #11). Pure python."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/blender"))
import tile_textures as T


class TileTextures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = T.load_recipes(T.DEFAULT_RECIPES)

    def test_all_recipes_pass_tile_checks_and_patterns_covered(self):
        seen_patterns = set()
        for family, recipe in self.data["families"].items():
            seen_patterns.add(recipe["pattern"])
            with self.subTest(family=family):
                levels = T.generate_tile(recipe, size=64)
                rgb = T.levels_to_rgb_bytes(levels)
                self.assertEqual(T.check_tile(rgb, 64, 64), [])
        self.assertEqual(seen_patterns, set(T.PATTERNS))

    def test_deterministic_per_seed(self):
        recipe = T.recipe_for("stone", self.data)
        a = T.generate_tile(recipe, size=32)
        b = T.generate_tile(recipe, size=32)
        other = T.generate_tile(dict(recipe, seed=recipe["seed"] + 1), size=32)
        self.assertEqual(T.write_png_rgb(32, 32, T.levels_to_rgb_bytes(a)),
                         T.write_png_rgb(32, 32, T.levels_to_rgb_bytes(b)))
        self.assertNotEqual(a, other)

    def test_resolve_family_longest_prefix_and_flat_fallback(self):
        self.assertEqual(T.resolve_family("brick_roof", self.data), "roof")
        self.assertEqual(T.resolve_family("oak_dark", self.data), "wood")
        self.assertEqual(T.resolve_family("stone_wall", self.data), "stone")
        self.assertEqual(T.resolve_family("iron_strap", self.data), "metal")
        self.assertEqual(T.resolve_family("canvas_blue", self.data), "cloth")
        self.assertIsNone(T.resolve_family("flame_glow", self.data))

    def test_race_strokes_override(self):
        elf_stone = T.recipe_for("stone", self.data, race="elf")
        undead_stone = T.recipe_for("stone", self.data, race="undead")
        human_stone = T.recipe_for("stone", self.data, race="human")
        self.assertEqual(elf_stone["pattern"], "strands")
        self.assertGreater(undead_stone["jitter"], human_stone["jitter"])

    def test_bake_preserves_oklab_and_flat_unmatched(self):
        mats = {
            "oak_plank": "9A7448",
            "stone_wall": "7C7870",
            "roof_slate": "5E443C",
            "iron_band": "4A5058",
            "cloth_trim": "3C5A82",
            "flame": "FFC658",
        }
        w, h, atlas, manifest = T.bake_atlas(mats, self.data, race="human", size=32)
        self.assertEqual(len(atlas), w * h * 3)
        by_mat = {entry["material"]: entry for entry in manifest}
        self.assertIsNone(by_mat["flame"]["family"])
        self.assertEqual(by_mat["flame"]["delta_e"], 0.0)
        for name, entry in by_mat.items():
            with self.subTest(material=name):
                self.assertLessEqual(entry["delta_e"], T.OKLAB_MAX_DE)

    def test_check_tile_fails_closed(self):
        # Empty buffer
        self.assertTrue(T.check_tile(b"", 16, 16))
        # Non-grayscale pixel
        bad_color = bytearray([128] * (16 * 16 * 3))
        bad_color[0] = 130
        self.assertTrue(T.check_tile(bytes(bad_color), 16, 16))
        # Bad mean
        too_dark = bytes([20] * (16 * 16 * 3))
        self.assertTrue(T.check_tile(too_dark, 16, 16))
        # Broken seam
        bad_seam = bytearray([128] * (16 * 16 * 3))
        bad_seam[0] = bad_seam[1] = bad_seam[2] = 160
        self.assertTrue(T.check_tile(bytes(bad_seam), 16, 16))

    def test_missing_recipes_fails_closed(self):
        missing = ROOT / "tools/blender/does_not_exist_recipes.json"
        with self.assertRaises(FileNotFoundError):
            T.load_recipes(missing)
        self.assertNotEqual(T.main(["--recipes", str(missing), "--check"]), 0)

    def test_png_header(self):
        rgb = T.levels_to_rgb_bytes([128] * (16 * 16))
        png = T.write_png_rgb(16, 16, rgb)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
