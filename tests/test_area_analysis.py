"""Unit tests for lightweight drawn-area pixel counting (zero rasterio/GDAL)."""

import unittest
from pathlib import Path

import numpy as np
from pyproj import Transformer

from area_analysis import analyze_feature, analyze_synthetic_mask, load_grid_and_masks


class TestAreaAnalysis(unittest.TestCase):
    def test_synthetic_10x10_block_equals_1_ha(self):
        """A 10x10 pixel block at 10 m resolution must equal exactly 1.00 ha."""
        crs = "EPSG:32643"
        # 40x40 grid, 10 m pixels, origin at UTM (740000, 3160000)
        transform = [10.0, 0.0, 740000.0, 0.0, -10.0, 3160000.0]
        mask = np.zeros((40, 40), dtype=bool)
        # Put a 10x10 changed block at rows 10..19, cols 10..19
        mask[10:20, 10:20] = True

        # Exact matching polygon in UTM converted back to WGS84 GeoJSON
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        corners_utm = [
            (740000 + 100, 3160000 - 100),
            (740000 + 200, 3160000 - 100),
            (740000 + 200, 3160000 - 200),
            (740000 + 100, 3160000 - 200),
            (740000 + 100, 3160000 - 100),
        ]
        coords = [[list(inv.transform(x, y)) for x, y in corners_utm]]
        feature = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": coords}}

        res = analyze_synthetic_mask(mask, transform, crs, feature)
        self.assertEqual(res["inside_pixels"], 100)
        self.assertAlmostEqual(res["selected_area_ha"], 1.00, places=2)
        self.assertAlmostEqual(res["changed_ha"], 1.00, places=2)
        self.assertAlmostEqual(res["changed_pct"], 100.0, places=1)
        self.assertFalse(res["clipped"])
        self.assertFalse(res["completely_outside"])

    def test_circle_buffering_in_utm(self):
        """Circle feature (Point + radius=100 m) has area ~ pi*100^2 = 3.14 ha."""
        crs = "EPSG:32643"
        transform = [10.0, 0.0, 740000.0, 0.0, -10.0, 3160000.0]
        mask = np.ones((40, 40), dtype=bool)
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = inv.transform(740200.0, 3159800.0)
        feature = {
            "type": "Feature",
            "properties": {"radius": 100.0},
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        }
        res = analyze_synthetic_mask(mask, transform, crs, feature)
        self.assertEqual(res["shape_kind"], "circle")
        self.assertAlmostEqual(res["drawn_area_ha"], 3.14, delta=0.05)
        self.assertAlmostEqual(res["selected_area_ha"], 3.14, delta=0.15)
        self.assertAlmostEqual(res["changed_ha"], res["selected_area_ha"], places=2)

    def test_outside_aoi_and_partial_clip(self):
        """Outside polygon flags completely_outside; partial overlap flags clipped."""
        crs = "EPSG:32643"
        transform = [10.0, 0.0, 740000.0, 0.0, -10.0, 3160000.0]
        mask = np.zeros((20, 20), dtype=bool)
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

        far_utm = [(741000, 3160000), (741200, 3160000), (741200, 3159800), (741000, 3159800), (741000, 3160000)]
        far_feat = {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[list(inv.transform(x, y)) for x, y in far_utm]]},
        }
        res_far = analyze_synthetic_mask(mask, transform, crs, far_feat)
        self.assertTrue(res_far["completely_outside"])
        self.assertEqual(res_far["inside_pixels"], 0)

        part_utm = [(739900, 3160000), (740100, 3160000), (740100, 3159900), (739900, 3159900), (739900, 3160000)]
        part_feat = {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[list(inv.transform(x, y)) for x, y in part_utm]]},
        }
        res_part = analyze_synthetic_mask(mask, transform, crs, part_feat)
        self.assertTrue(res_part["clipped"])
        self.assertGreater(res_part["inside_pixels"], 0)

    def test_real_region_full_extent_matches_exported_masks(self):
        """Full-AOI rectangle over bengaluru_east reproduces exact mask pixel totals."""
        rdir = Path("outputs/bengaluru_east")
        if not (rdir / "grid.json").exists():
            self.skipTest("Precomputed outputs missing")
        grid, masks = load_grid_and_masks(rdir)
        min_x, min_y, max_x, max_y = grid["bounds_utm"]
        inv = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)
        ring = [(min_x, max_y), (max_x, max_y), (max_x, min_y), (min_x, min_y), (min_x, max_y)]
        feat = {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[list(inv.transform(x, y)) for x, y in ring]]},
        }
        res = analyze_feature(feat, grid, masks)
        expected_urban = int(masks["urban expansion"].sum())
        got_urban = int(res["breakdown"].set_index("category").loc["urban expansion", "pixels"])
        self.assertEqual(got_urban, expected_urban)


if __name__ == "__main__":
    unittest.main()
