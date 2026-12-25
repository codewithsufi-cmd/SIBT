"""Export native-grid compressed masks (.npz) and grid metadata (grid.json).

Reuses the exact precomputed per-category mask PNGs and bounds.json so zero
existing pipeline numbers or database values are altered.
"""

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

DEFAULT_OUTPUTS = Path("outputs")
DEFAULT_DB = Path("data/landchange.db")


def slugify(cat: str) -> str:
    return cat.lower().strip().replace(" ", "_")


def export_region_masks_and_grid(region_dir: Path, db_path: Path = DEFAULT_DB) -> dict:
    bounds_path = region_dir / "bounds.json"
    if not bounds_path.exists():
        raise FileNotFoundError(f"Missing {bounds_path}")

    with open(bounds_path, "r", encoding="utf-8") as f:
        b = json.load(f)

    crs = str(b["crs"])
    res = float(b["resolution_m"])
    bbox = b["bbox"]
    width = int(b["width"])
    height = int(b["height"])
    pixel_area_ha = round((res * res) / 10000.0, 6)

    # Reconstruct the exact snapped UTM transform used by pipeline/run_pipeline.py
    min_x, min_y, max_x, max_y = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    min_x = math.floor(min_x / res) * res
    min_y = math.floor(min_y / res) * res
    max_x = math.ceil(max_x / res) * res
    max_y = math.ceil(max_y / res) * res

    calc_w = int(round((max_x - min_x) / res))
    calc_h = int(round((max_y - min_y) / res))
    if calc_w != width or calc_h != height:
        raise ValueError(
            f"Grid mismatch for {b['region']}: calculated {calc_w}x{calc_h} "
            f"vs bounds.json {width}x{height}"
        )

    transform = from_origin(min_x, max_y, res, res)
    # 6-element affine list [a, b, c, d, e, f]
    affine_6 = [
        float(transform.a),
        float(transform.b),
        float(transform.c),
        float(transform.d),
        float(transform.e),
        float(transform.f),
    ]

    # Pack exact boolean masks from per-category PNGs (alpha > 0)
    mask_arrays = {}
    pixel_counts = {}
    for cat in b["categories"]:
        fname = b["category_files"][cat]
        rgba = np.array(Image.open(region_dir / fname).convert("RGBA"))
        mask = rgba[:, :, 3] > 0
        if mask.shape != (height, width):
            raise ValueError(f"Mask {fname} shape {mask.shape} != ({height}, {width})")
        mask_arrays[slugify(cat)] = mask
        pixel_counts[cat] = int(mask.sum())

    # Assert exact agreement with SQLite change_stats (never alter numbers!)
    if db_path.exists():
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                'SELECT "class", hectares FROM change_stats WHERE region = ?', (b["region"],)
            ).fetchall()
        for cat, ha in rows:
            expected_px = int(round(float(ha) / pixel_area_ha))
            if pixel_counts.get(cat) != expected_px:
                raise AssertionError(
                    f"Mismatch for {b['region']} / {cat}: mask={pixel_counts.get(cat)} px vs db={expected_px} px"
                )

    np.savez_compressed(region_dir / "masks.npz", **mask_arrays)

    grid_payload = {
        "region": b["region"],
        "display_name": b["display_name"],
        "before_date": b["before_date"],
        "after_date": b["after_date"],
        "crs": crs,
        "resolution_m": res,
        "pixel_area_ha": pixel_area_ha,
        "width": width,
        "height": height,
        "transform": affine_6,
        "bounds_utm": [float(min_x), float(min_y), float(max_x), float(max_y)],
        "exact_wgs84_bounds": b["exact_wgs84_bounds"],
        "folium_bounds": b["folium_bounds"],
        "categories": b["categories"],
        "category_keys": {cat: slugify(cat) for cat in b["categories"]},
        "category_colors": b["category_colors"],
        "masks_file": "masks.npz",
    }
    with open(region_dir / "grid.json", "w", encoding="utf-8") as f:
        json.dump(grid_payload, f, indent=2)

    return {"region": b["region"], "pixel_counts": pixel_counts, "grid": f"{width}x{height}"}


def main():
    for region_dir in sorted(p for p in DEFAULT_OUTPUTS.iterdir() if p.is_dir()):
        if (region_dir / "bounds.json").exists():
            info = export_region_masks_and_grid(region_dir)
            print(
                f"Exported {info['region']}: masks.npz + grid.json "
                f"({info['grid']}), exact DB match OK: {info['pixel_counts']}"
            )


if __name__ == "__main__":
    main()
