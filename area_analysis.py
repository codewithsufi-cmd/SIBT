"""Lightweight drawn-geometry analysis using pyproj, NumPy, and Pillow only.

Zero rasterio/GDAL/shapely dependencies so Streamlit Cloud stays lean and fast.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import Transformer

FOOTBALL_FIELD_HA = 0.714


def load_grid_and_masks(region_dir: Path) -> Tuple[dict, Dict[str, np.ndarray]]:
    grid = json.loads((region_dir / "grid.json").read_text(encoding="utf-8"))
    npz = np.load(region_dir / grid["masks_file"])
    masks = {
        cat: npz[grid["category_keys"][cat]].astype(bool)
        for cat in grid["categories"]
    }
    return grid, masks


def polygon_area_m2(ring_xy: List[Tuple[float, float]]) -> float:
    """Shoelace formula for planar polygon area in projected CRS (square metres)."""
    if len(ring_xy) < 3:
        return 0.0
    xs = np.array([p[0] for p in ring_xy], dtype=np.float64)
    ys = np.array([p[1] for p in ring_xy], dtype=np.float64)
    return 0.5 * float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def geojson_feature_to_utm_rings(
    feature: dict, target_crs: str, circle_segments: int = 72
) -> Tuple[List[List[Tuple[float, float]]], str]:
    """Convert a Folium Draw GeoJSON feature to projected UTM polygon ring(s).

    Supports Polygon, MultiPolygon, and Leaflet Circle (Point + properties.radius in m).
    Returns (list_of_rings_xy, shape_kind).
    """
    geom = feature.get("geometry", {}) or {}
    props = feature.get("properties", {}) or {}
    gtype = geom.get("type", "")
    coords = geom.get("coordinates")

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)

    if gtype == "Point":
        radius_m = props.get("radius")
        if radius_m is None or float(radius_m) <= 0:
            raise ValueError("Circle drawing is missing a positive radius in metres.")
        lon, lat = float(coords[0]), float(coords[1])
        cx, cy = transformer.transform(lon, lat)
        r = float(radius_m)
        ring = [
            (cx + r * math.cos(2.0 * math.pi * i / circle_segments),
             cy + r * math.sin(2.0 * math.pi * i / circle_segments))
            for i in range(circle_segments)
        ]
        ring.append(ring[0])
        return [ring], "circle"

    if gtype == "Polygon" and coords:
        outer = coords[0]
        ring = [transformer.transform(float(lon), float(lat)) for lon, lat in outer]
        return [ring], "polygon"

    if gtype == "MultiPolygon" and coords:
        rings = []
        for poly in coords:
            if poly and poly[0]:
                rings.append([transformer.transform(float(lon), float(lat)) for lon, lat in poly[0]])
        return rings, "multipolygon"

    raise ValueError(f"Unsupported geometry type: {gtype!r}")


def utm_ring_to_highlight_latlon(
    ring_xy: List[Tuple[float, float]], source_crs: str
) -> List[List[float]]:
    """Convert projected UTM ring back to Leaflet [[lat, lon], ...] coords for highlighting."""
    inv = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    out = []
    for x, y in ring_xy:
        lon, lat = inv.transform(x, y)
        out.append([lat, lon])
    return out


def _points_in_ring(xs: np.ndarray, ys: np.ndarray, ring_xy: List[Tuple[float, float]]) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test in pure NumPy."""
    n = len(ring_xy)
    inside = np.zeros(xs.shape, dtype=bool)
    x0, y0 = ring_xy[-1]
    for i in range(n):
        x1, y1 = ring_xy[i]
        cond = ((y1 > ys) != (y0 > ys)) & (
            xs < (x0 - x1) * (ys - y1) / ((y0 - y1) + 1e-18) + x1
        )
        inside ^= cond
        x0, y0 = x1, y1
    return inside


def rasterize_utm_rings(
    rings_xy: List[List[Tuple[float, float]]],
    grid: dict,
) -> np.ndarray:
    """Rasterize projected polygon ring(s) via exact pixel-center point-in-polygon."""
    a, _b, c, _d, e, f = grid["transform"]
    width = int(grid["width"])
    height = int(grid["height"])

    out = np.zeros((height, width), dtype=bool)
    for ring in rings_xy:
        if len(ring) < 3:
            continue
        rxs = [p[0] for p in ring]
        rys = [p[1] for p in ring]
        # Compute clipped pixel bounding box (col/row ranges)
        col_min = max(0, int(math.floor((min(rxs) - c) / a)))
        col_max = min(width, int(math.ceil((max(rxs) - c) / a)) + 1)
        row_min = max(0, int(math.floor((max(rys) - f) / e)))
        row_max = min(height, int(math.ceil((min(rys) - f) / e)) + 1)
        if col_min >= col_max or row_min >= row_max:
            continue

        # Exact pixel centers in projected CRS
        cols = np.arange(col_min, col_max, dtype=np.float64) + 0.5
        rows = np.arange(row_min, row_max, dtype=np.float64) + 0.5
        gx = c + cols * a
        gy = f + rows * e
        xx, yy = np.meshgrid(gx, gy)

        sub = _points_in_ring(xx, yy, ring)
        out[row_min:row_max, col_min:col_max] |= sub

    return out


def analyze_feature(
    feature: dict,
    grid: dict,
    masks: Dict[str, np.ndarray],
    active_categories: Optional[List[str]] = None,
) -> dict:
    """Count changed pixels per category inside a drawn GeoJSON feature."""
    crs = str(grid["crs"])
    pixel_area_ha = float(grid["pixel_area_ha"])
    categories = list(grid["categories"])
    use_cats = list(active_categories) if active_categories is not None else categories

    rings_xy, shape_kind = geojson_feature_to_utm_rings(feature, crs)
    drawn_area_ha = sum(polygon_area_m2(r) for r in rings_xy) / 10000.0

    # Compute highlight coordinates in WGS84 (handles circles cleanly too!)
    highlight_rings = [utm_ring_to_highlight_latlon(r, crs) for r in rings_xy]

    # Bounding-box clip check against AOI UTM extent
    min_x, min_y, max_x, max_y = grid["bounds_utm"]
    all_x = [p[0] for r in rings_xy for p in r]
    all_y = [p[1] for r in rings_xy for p in r]
    outside_any = (
        min(all_x) < min_x or max(all_x) > max_x or min(all_y) < min_y or max(all_y) > max_y
    )

    # Pixel-level selection mask inside native grid
    sel_mask = rasterize_utm_rings(rings_xy, grid)
    inside_pixels = int(sel_mask.sum())
    selected_ha = round(inside_pixels * pixel_area_ha, 2)

    completely_outside = inside_pixels == 0
    clipped = (not completely_outside) and (
        outside_any or (drawn_area_ha > 0 and selected_ha < drawn_area_ha * 0.96)
    )
    too_small = (not completely_outside) and (drawn_area_ha < pixel_area_ha or inside_pixels <= 2)

    # Per-category counts inside selection
    rows = []
    changed_union = np.zeros_like(sel_mask, dtype=bool)
    for cat in use_cats:
        if cat not in masks:
            continue
        hit_mask = sel_mask & masks[cat]
        px = int(hit_mask.sum())
        ha = round(px * pixel_area_ha, 2)
        pct_sel = round((ha / selected_ha) * 100.0, 2) if selected_ha > 0 else 0.0
        rows.append(
            {
                "category": cat,
                "pixels": px,
                "hectares": ha,
                "percent_of_selection": pct_sel,
                "football_fields": round(ha / FOOTBALL_FIELD_HA, 2),
            }
        )
        changed_union |= hit_mask

    changed_px = int(changed_union.sum())
    changed_ha = round(changed_px * pixel_area_ha, 2)
    changed_pct = round((changed_ha / selected_ha) * 100.0, 2) if selected_ha > 0 else 0.0

    # Plain-English summary sentence from exact numbers
    if completely_outside:
        summary_text = (
            "Your selected shape lies outside the available satellite data area. "
            "Try drawing inside the dark outline box."
        )
    elif changed_ha == 0:
        summary_text = (
            f"No change detected inside your {selected_ha:,.2f} ha "
            f"(≈ {selected_ha / FOOTBALL_FIELD_HA:.1f} football fields) selection."
        )
    else:
        top = max(rows, key=lambda r: r["hectares"]) if rows else None
        top_phrase = f", mostly {top['category']}" if top and top["hectares"] > 0 else ""
        summary_text = (
            f"Inside your selected area ({selected_ha:,.1f} ha ≈ "
            f"{int(round(selected_ha / FOOTBALL_FIELD_HA)):,} football fields), "
            f"{changed_ha:,.2f} ha ({changed_pct:.1f}%) changed{top_phrase}."
        )

    df = pd.DataFrame(rows)
    return {
        "shape_kind": shape_kind,
        "drawn_area_ha": round(drawn_area_ha, 2),
        "selected_area_ha": selected_ha,
        "selected_football_fields": round(selected_ha / FOOTBALL_FIELD_HA, 1),
        "changed_ha": changed_ha,
        "changed_pct": changed_pct,
        "inside_pixels": inside_pixels,
        "clipped": clipped,
        "completely_outside": completely_outside,
        "too_small": too_small,
        "highlight_rings": highlight_rings,
        "summary_text": summary_text,
        "breakdown": df,
    }


def make_selection_csv(result: dict, region: str, before_date: str, after_date: str) -> bytes:
    """Build downloadable CSV bytes for the drawn-area results."""
    df = result["breakdown"].copy()
    if df.empty:
        df = pd.DataFrame(
            columns=["category", "pixels", "hectares", "percent_of_selection", "football_fields"]
        )
    df.insert(0, "region", region)
    df.insert(1, "before_date", before_date)
    df.insert(2, "after_date", after_date)
    df.insert(3, "shape_type", result["shape_kind"])
    df.insert(4, "selected_area_ha", result["selected_area_ha"])
    return df.to_csv(index=False).encode("utf-8")


def analyze_synthetic_mask(
    mask: np.ndarray, transform: List[float], crs: str, feature: dict
) -> dict:
    """Convenience helper for unit testing against a known synthetic mask."""
    h, w = mask.shape
    a, _b, c, _d, e, f = transform
    grid = {
        "crs": crs,
        "transform": transform,
        "width": w,
        "height": h,
        "pixel_area_ha": round(abs(a * e) / 10000.0, 6),
        "bounds_utm": [c, f + e * h, c + a * w, f],
        "categories": ["urban expansion"],
    }
    return analyze_feature(feature, grid, {"urban expansion": mask.astype(bool)})
