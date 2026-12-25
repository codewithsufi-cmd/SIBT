"""Offline Sentinel-2 L2A land transformation detection pipeline.

Fetches least-cloudy Sentinel-2 L2A scenes from Microsoft Planetary Computer,
applies SCL cloud masking, aligns both dates to a common 10 m UTM grid,
checks/corrects sub-pixel registration with OpenCV phase correlation,
computes NDVI/MNDWI/NDBI rule-based classes, detects filtered land changes,
exports PNG overlays + bounds.json, saves stats to SQLite, and generates
60 stratified random validation points (with empty true_label for manual QA).
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
import rioxarray  # noqa: F401
import yaml
from PIL import Image
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy import ndimage
from shapely.geometry import box, shape

from pipeline.db import ChangeStat, Region, Scene, ValidationSample, get_session

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"

# Class integer codes
CLASS_NODATA = -1
CLASS_WATER = 0
CLASS_BUILT_UP = 1
CLASS_VEGETATION = 2
CLASS_CROPLAND = 3
CLASS_BARE = 4

CLASS_NAMES = {
    CLASS_NODATA: "nodata",
    CLASS_WATER: "water",
    CLASS_BUILT_UP: "built-up",
    CLASS_VEGETATION: "vegetation",
    CLASS_CROPLAND: "cropland/sparse veg",
    CLASS_BARE: "bare",
}

CHANGE_CATEGORIES = [
    "vegetation loss",
    "vegetation gain",
    "urban expansion",
    "agricultural change",
    "water gain",
    "water loss",
]

ANALYSIS_BANDS = ["B03", "B04", "B08", "B11"]
RGB_BLUE_BAND = "B02"


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def slugify_category(cat: str) -> str:
    return cat.lower().strip().replace(" ", "_")


def make_reference_grid(
    bbox_wgs84: List[float], target_crs: str, resolution_m: float
) -> Tuple[Affine, int, int, List[float]]:
    """Create a snapped metric grid in target_crs and return exact WGS84 bounds."""
    min_x, min_y, max_x, max_y = transform_bounds(
        "EPSG:4326", target_crs, *bbox_wgs84, densify_pts=21
    )
    min_x = math.floor(min_x / resolution_m) * resolution_m
    min_y = math.floor(min_y / resolution_m) * resolution_m
    max_x = math.ceil(max_x / resolution_m) * resolution_m
    max_y = math.ceil(max_y / resolution_m) * resolution_m

    width = int(round((max_x - min_x) / resolution_m))
    height = int(round((max_y - min_y) / resolution_m))
    transform = from_origin(min_x, max_y, resolution_m, resolution_m)

    west, south, east, north = transform_bounds(
        target_crs, "EPSG:4326", min_x, min_y, max_x, max_y, densify_pts=21
    )
    return transform, width, height, [west, south, east, north]


def search_candidate_scenes(
    catalog: pystac_client.Client,
    bbox: List[float],
    date_range: List[str],
    max_cloud: float,
) -> list:
    """Return Sentinel-2 L2A candidate items covering >=95% of bbox, sorted by cloud cover."""
    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{date_range[0]}/{date_range[1]}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    if not items:
        return []

    aoi_geom = box(*bbox)
    covering = []
    for item in items:
        try:
            geom = shape(item.geometry)
            cov = geom.intersection(aoi_geom).area / aoi_geom.area
        except Exception:
            cov = 0.0
        if cov >= 0.95:
            covering.append(item)

    if not covering:
        covering = items

    covering.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    return covering


def read_band_to_grid(
    href: str,
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
    resampling: Resampling,
    dtype=np.float32,
    nodata_val=np.nan,
) -> np.ndarray:
    """Stream-read a COG band window and reproject directly onto the reference grid."""
    with rasterio.open(href) as src:
        dst = np.full((dst_height, dst_width), nodata_val, dtype=dtype)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=nodata_val,
            resampling=resampling,
        )
    return dst


def scale_reflectance(arr: np.ndarray, item) -> np.ndarray:
    """Convert Sentinel-2 L2A DN to surface reflectance [0, 1], handling PB 04.00+ offset."""
    baseline_str = str(item.properties.get("s2:processing_baseline", "00.00"))
    try:
        baseline = float(baseline_str)
    except ValueError:
        baseline = 0.0

    # Baseline 04.00+ adds +1000 DN offset to surface reflectance bands.
    offset = -1000.0 if baseline >= 4.0 else 0.0
    out = arr.astype(np.float32, copy=True)
    nodata_mask = ~np.isfinite(out) | (out <= 0)
    out = (out + offset) / 10000.0
    out = np.clip(out, 0.0, 1.0)
    out[nodata_mask] = np.nan
    return out


def pick_best_scene(
    catalog: pystac_client.Client,
    bbox: List[float],
    date_range: List[str],
    max_cloud: float,
    scl_masked: List[int],
    resolution_m: float,
    fixed_crs: Optional[str] = None,
    fixed_grid: Optional[Tuple[Affine, int, int, List[float]]] = None,
    max_candidates: int = 5,
):
    """Inspect top least-cloudy candidates and pick the highest valid-AOI-fraction scene."""
    candidates = search_candidate_scenes(catalog, bbox, date_range, max_cloud)
    if not candidates:
        raise RuntimeError(
            f"No Sentinel-2 L2A scenes found for bbox={bbox} in {date_range} "
            f"with cloud_cover < {max_cloud}%. Fallback: widen date range or use "
            "AWS Earth Search STAC (https://earth-search.aws.element84.com/v1)."
        )

    best_item = None
    best_valid_pct = -1.0
    best_crs = fixed_crs
    best_grid = fixed_grid
    best_scl = None

    for item in candidates[:max_candidates]:
        signed = planetary_computer.sign(item)
        item_crs = fixed_crs or signed.properties.get("proj:code")
        if not item_crs:
            epsg = signed.properties.get("proj:epsg")
            item_crs = f"EPSG:{epsg}" if epsg else None
        if not item_crs:
            with rasterio.open(signed.assets["SCL"].href) as src:
                item_crs = src.crs.to_string()

        grid = fixed_grid or make_reference_grid(bbox, item_crs, resolution_m)
        dst_transform, dst_width, dst_height, _ = grid

        scl = read_band_to_grid(
            signed.assets["SCL"].href,
            item_crs,
            dst_transform,
            dst_width,
            dst_height,
            resampling=Resampling.nearest,
            dtype=np.int16,
            nodata_val=0,
        )
        valid_mask = ~np.isin(scl, scl_masked)
        valid_pct = float(valid_mask.mean() * 100.0)
        cc = item.properties.get("eo:cloud_cover")
        cc_str = f"{cc:.2f}%" if isinstance(cc, (int, float)) else "n/a"
        print(
            f"    Candidate {item.id} ({item.datetime.date()}) "
            f"tile_cloud={cc_str} "
            f"aoi_valid={valid_pct:.2f}%"
        )

        if valid_pct > best_valid_pct:
            best_valid_pct = valid_pct
            best_item = signed
            best_crs = item_crs
            best_grid = grid
            best_scl = scl

        if valid_pct >= 98.0:
            break

    return best_item, best_crs, best_grid, best_scl, best_valid_pct


def load_scene_bands(
    item,
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
) -> Dict[str, np.ndarray]:
    """Load analysis bands (B03, B04, B08, B11) + B02 (for true-color RGB preview)."""
    bands = {}
    for band in ANALYSIS_BANDS + [RGB_BLUE_BAND]:
        raw = read_band_to_grid(
            item.assets[band].href,
            dst_crs,
            dst_transform,
            dst_width,
            dst_height,
            resampling=Resampling.bilinear,
            dtype=np.float32,
            nodata_val=np.nan,
        )
        bands[band] = scale_reflectance(raw, item)
    return bands


def estimate_and_correct_shift(
    before_bands: Dict[str, np.ndarray],
    after_bands: Dict[str, np.ndarray],
    after_scl: np.ndarray,
    valid_mask: np.ndarray,
    threshold_px: float,
    max_valid_shift_px: float,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    """Estimate translational shift with OpenCV phase correlation and correct if > threshold."""
    ref = before_bands["B08"].astype(np.float32, copy=True)
    mov = after_bands["B08"].astype(np.float32, copy=True)

    ref_mean = float(np.nanmean(ref[valid_mask])) if np.any(valid_mask) else 0.0
    mov_mean = float(np.nanmean(mov[valid_mask])) if np.any(valid_mask) else 0.0
    ref[~valid_mask] = ref_mean
    mov[~valid_mask] = mov_mean

    ref = np.nan_to_num(ref, nan=ref_mean)
    mov = np.nan_to_num(mov, nan=mov_mean)

    # Zero-mean + Hanning window reduces edge artifacts during FFT phase correlation.
    h, w = ref.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ref - ref_mean, mov - mov_mean, hann)
    shift_px = float(math.hypot(dx, dy))
    corrected = False
    post_shift_px = shift_px

    if shift_px > threshold_px and shift_px <= max_valid_shift_px:
        # cv2.phaseCorrelate(src1, src2) returns shift of src2 relative to src1.
        warp_mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        shifted_bands = {}
        for k, arr in after_bands.items():
            nan_mask = ~np.isfinite(arr)
            fill = float(np.nanmean(arr)) if np.any(~nan_mask) else 0.0
            tmp = np.where(nan_mask, fill, arr).astype(np.float32)
            warped = cv2.warpAffine(
                tmp, warp_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_nan = (
                cv2.warpAffine(
                    nan_mask.astype(np.uint8),
                    warp_mat,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=1,
                )
                > 0
            )
            warped[warped_nan] = np.nan
            shifted_bands[k] = warped

        after_scl_shifted = cv2.warpAffine(
            after_scl.astype(np.int16),
            warp_mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Verify residual shift after correction
        mov_check = np.nan_to_num(shifted_bands["B08"], nan=mov_mean)
        mov_check[~valid_mask] = mov_mean
        (dx2, dy2), _ = cv2.phaseCorrelate(ref - ref_mean, mov_check - mov_mean, hann)
        post_shift_px = float(math.hypot(dx2, dy2))

        after_bands = shifted_bands
        after_scl = after_scl_shifted
        corrected = True
    elif shift_px > max_valid_shift_px:
        print(
            f"    WARNING: Estimated shift {shift_px:.2f} px exceeds sanity limit "
            f"({max_valid_shift_px:.1f} px); skipping warp and logging raw value."
        )

    info = {
        "dx_px": round(float(dx), 4),
        "dy_px": round(float(dy), 4),
        "shift_px": round(shift_px, 4),
        "post_correction_shift_px": round(post_shift_px, 4),
        "response": round(float(response), 4),
        "corrected": corrected,
    }
    return after_bands, after_scl, info


def compute_indices(bands: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NDVI, MNDWI, and NDBI from surface reflectance bands."""
    eps = 1e-6
    b03 = bands["B03"]
    b04 = bands["B04"]
    b08 = bands["B08"]
    b11 = bands["B11"]

    ndvi = (b08 - b04) / (b08 + b04 + eps)
    mndwi = (b03 - b11) / (b03 + b11 + eps)
    ndbi = (b11 - b08) / (b11 + b08 + eps)
    return ndvi, mndwi, ndbi


def classify_scene(
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    ndbi: np.ndarray,
    valid_mask: np.ndarray,
    th: dict,
) -> np.ndarray:
    """Rule-based land cover classification per date."""
    cls = np.full(ndvi.shape, CLASS_BARE, dtype=np.int8)

    # Apply lower-priority classes first, then higher-priority overrides
    cropland_mask = (ndvi >= th["cropland_ndvi_min"]) & (ndvi <= th["cropland_ndvi_max"])
    cls[cropland_mask] = CLASS_CROPLAND

    veg_mask = ndvi > th["vegetation_ndvi_gt"]
    cls[veg_mask] = CLASS_VEGETATION

    built_mask = (ndbi > th["built_up_ndbi_gt"]) & (ndvi < th["built_up_ndvi_lt"])
    cls[built_mask] = CLASS_BUILT_UP

    water_mask = mndwi > th["water_mndwi_gt"]
    cls[water_mask] = CLASS_WATER

    cls[~valid_mask] = CLASS_NODATA
    return cls


def detect_changes(
    before_cls: np.ndarray,
    after_cls: np.ndarray,
    valid_mask: np.ndarray,
    min_pixels: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Map changed pixel pairs to the 6 categories and filter patches < min_pixels."""
    diff = valid_mask & (before_cls != after_cls)

    raw_masks = {
        "water gain": diff & (after_cls == CLASS_WATER),
        "water loss": diff & (before_cls == CLASS_WATER) & (after_cls != CLASS_WATER),
        "urban expansion": diff
        & (after_cls == CLASS_BUILT_UP)
        & (before_cls != CLASS_WATER),
        "vegetation loss": diff
        & (before_cls == CLASS_VEGETATION)
        & (after_cls != CLASS_WATER)
        & (after_cls != CLASS_BUILT_UP),
        "vegetation gain": diff
        & (after_cls == CLASS_VEGETATION)
        & (before_cls != CLASS_WATER)
        & (before_cls != CLASS_VEGETATION),
    }

    assigned = np.zeros_like(diff, dtype=bool)
    for m in raw_masks.values():
        assigned |= m
    raw_masks["agricultural change"] = diff & (~assigned)

    # Filter out small patches (< 0.5 ha = 50 px) per category using 8-connectivity
    struct = np.ones((3, 3), dtype=np.int8)
    filtered_masks: Dict[str, np.ndarray] = {}
    change_label = np.full(before_cls.shape, "", dtype=object)

    for cat in CHANGE_CATEGORIES:
        m = raw_masks[cat]
        labeled, num = ndimage.label(m, structure=struct)
        if num > 0:
            sizes = np.bincount(labeled.ravel())
            keep = sizes >= min_pixels
            keep[0] = False
            m_clean = keep[labeled]
        else:
            m_clean = m
        filtered_masks[cat] = m_clean
        change_label[m_clean] = cat

    return change_label, filtered_masks


def render_rgb_png(bands: Dict[str, np.ndarray], out_path: Path, p_low=2.0, p_high=98.0):
    """Render natural true-color RGB preview from B04, B03, B02."""
    rgb = np.stack([bands["B04"], bands["B03"], bands[RGB_BLUE_BAND]], axis=-1)
    finite = np.isfinite(rgb).all(axis=-1)
    if np.any(finite):
        vals = rgb[finite]
        lo = float(np.percentile(vals, p_low))
        hi = float(np.percentile(vals, p_high))
        if hi <= lo + 1e-4:
            lo, hi = 0.02, 0.30
    else:
        lo, hi = 0.02, 0.30

    scaled = np.clip((np.nan_to_num(rgb, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    # Mild gamma lift for dark urban/vegetation detail
    scaled = np.power(scaled, 1.0 / 1.15)
    img = (scaled * 255).astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(out_path, optimize=True)


def render_change_pngs(
    filtered_masks: Dict[str, np.ndarray],
    category_colors: Dict[str, str],
    out_dir: Path,
) -> Dict[str, str]:
    """Save composite change.png and one RGBA transparent mask PNG per category."""
    first = next(iter(filtered_masks.values()))
    h, w = first.shape
    composite = np.zeros((h, w, 4), dtype=np.uint8)
    category_files = {}

    for cat in CHANGE_CATEGORIES:
        mask = filtered_masks[cat]
        r, g, b = hex_to_rgb(category_colors[cat])

        layer = np.zeros((h, w, 4), dtype=np.uint8)
        layer[mask] = (r, g, b, 210)
        fname = f"mask_{slugify_category(cat)}.png"
        Image.fromarray(layer, mode="RGBA").save(out_dir / fname, optimize=True)
        category_files[cat] = fname

        composite[mask] = (r, g, b, 215)

    Image.fromarray(composite, mode="RGBA").save(out_dir / "change.png", optimize=True)
    return category_files


def sample_validation_points(
    region_data: dict,
    n_points: int,
    rng: np.random.Generator,
) -> List[dict]:
    """Generate stratified random validation points across change categories and no_change."""
    change_label = region_data["change_label"]
    before_cls = region_data["before_cls"]
    after_cls = region_data["after_cls"]
    valid_mask = region_data["valid_mask"]
    transform = region_data["transform"]
    dst_crs = region_data["crs"]
    region_name = region_data["region"]

    transformer = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)

    # Strata: present change categories + "no change"
    strata = {}
    for cat in CHANGE_CATEGORIES:
        idx = np.argwhere(valid_mask & (change_label == cat))
        if len(idx) > 0:
            strata[cat] = idx

    no_change_idx = np.argwhere(valid_mask & (change_label == ""))
    if len(no_change_idx) > 0:
        strata["no change"] = no_change_idx

    if not strata:
        return []

    # Allocate ~10 points to "no change" and distribute remaining across present change categories
    counts = {k: 0 for k in strata}
    remaining = n_points
    if "no change" in strata and len(strata) > 1:
        nc_alloc = min(len(strata["no change"]), max(6, n_points // 4))
        counts["no change"] = nc_alloc
        remaining -= nc_alloc

    change_keys = [k for k in strata if k != "no change"]
    if change_keys and remaining > 0:
        base = remaining // len(change_keys)
        extra = remaining % len(change_keys)
        for i, k in enumerate(change_keys):
            want = base + (1 if i < extra else 0)
            counts[k] = min(len(strata[k]), max(1, want))

    # Top up from largest available stratum if rounding/small strata left deficit
    deficit = n_points - sum(counts.values())
    if deficit > 0:
        for k in sorted(strata.keys(), key=lambda key: len(strata[key]) - counts[key], reverse=True):
            avail = len(strata[k]) - counts[k]
            if avail <= 0:
                continue
            add = min(avail, deficit)
            counts[k] += add
            deficit -= add
            if deficit == 0:
                break

    points = []
    for label, idxs in strata.items():
        k = counts[label]
        if k <= 0:
            continue
        chosen = idxs[rng.choice(len(idxs), size=k, replace=False)]
        for row, col in chosen:
            x, y = transform * (col + 0.5, row + 0.5)
            lon, lat = transformer.transform(x, y)
            points.append(
                {
                    "region": region_name,
                    "lat": round(float(lat), 6),
                    "lon": round(float(lon), 6),
                    "maps_url": f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}&t=k&z=18",
                    "before_class": CLASS_NAMES[int(before_cls[row, col])],
                    "after_class": CLASS_NAMES[int(after_cls[row, col])],
                    "predicted_label": label,
                    "true_label": "",
                    "notes": "",
                }
            )
    return points


def process_region(
    region_name: str,
    region_cfg: dict,
    settings: dict,
    thresholds: dict,
    category_colors: dict,
    catalog: pystac_client.Client,
    outputs_root: Path,
) -> dict:
    print(f"\n=== Processing region: {region_name} ({region_cfg['display_name']}) ===")
    bbox = region_cfg["bbox"]
    res = float(settings["grid_resolution_m"])
    max_cloud = float(settings["max_cloud_cover_search"])
    scl_masked = settings["scl_masked_classes"]
    min_pixels = int(round(settings["min_change_area_ha"] / settings["pixel_area_ha"]))
    pixel_area_ha = float(settings["pixel_area_ha"])

    print(f"  Searching BEFORE scenes: {region_cfg['before_date_range']}")
    before_item, dst_crs, grid, before_scl, before_valid_pct = pick_best_scene(
        catalog, bbox, region_cfg["before_date_range"], max_cloud, scl_masked, res
    )
    dst_transform, dst_width, dst_height, exact_wgs84 = grid
    print(
        f"  Selected BEFORE: {before_item.id} ({before_item.datetime.date()}), "
        f"grid={dst_width}x{dst_height} @ {res}m in {dst_crs}"
    )

    print(f"  Searching AFTER scenes: {region_cfg['after_date_range']}")
    after_item, _, _, after_scl, after_valid_pct = pick_best_scene(
        catalog,
        bbox,
        region_cfg["after_date_range"],
        max_cloud,
        scl_masked,
        res,
        fixed_crs=dst_crs,
        fixed_grid=grid,
    )
    print(f"  Selected AFTER: {after_item.id} ({after_item.datetime.date()})")

    print("  Loading bands (B02, B03, B04, B08, B11)...")
    before_bands = load_scene_bands(before_item, dst_crs, dst_transform, dst_width, dst_height)
    after_bands = load_scene_bands(after_item, dst_crs, dst_transform, dst_width, dst_height)

    # Initial joint valid mask for registration correlation
    before_ok = ~np.isin(before_scl, scl_masked)
    after_ok = ~np.isin(after_scl, scl_masked)
    for b in ANALYSIS_BANDS:
        before_ok &= np.isfinite(before_bands[b])
        after_ok &= np.isfinite(after_bands[b])
    joint_valid_init = before_ok & after_ok

    print("  Checking sub-pixel registration (OpenCV phase correlation)...")
    after_bands, after_scl, reg_info = estimate_and_correct_shift(
        before_bands,
        after_bands,
        after_scl,
        joint_valid_init,
        float(settings["registration_shift_threshold_px"]),
        float(settings["registration_max_valid_shift_px"]),
    )
    print(
        f"  Registration shift: dx={reg_info['dx_px']:.3f} px, dy={reg_info['dy_px']:.3f} px, "
        f"mag={reg_info['shift_px']:.3f} px, response={reg_info['response']:.3f}, "
        f"corrected={reg_info['corrected']} (post={reg_info['post_correction_shift_px']:.3f} px)"
    )

    # Final valid mask after potential affine shift
    before_ok = ~np.isin(before_scl, scl_masked)
    after_ok = ~np.isin(after_scl, scl_masked)
    for b in ANALYSIS_BANDS:
        before_ok &= np.isfinite(before_bands[b])
        after_ok &= np.isfinite(after_bands[b])
    valid_mask = before_ok & after_ok

    valid_pixels = int(valid_mask.sum())
    total_pixels = int(valid_mask.size)
    valid_ha = round(valid_pixels * pixel_area_ha, 2)
    valid_pct = round((valid_pixels / total_pixels) * 100.0, 2) if total_pixels else 0.0
    print(f"  Valid unmasked area: {valid_ha:.2f} ha ({valid_pct:.2f}% of {total_pixels} px)")

    # Indices & rule-based classification
    b_ndvi, b_mndwi, b_ndbi = compute_indices(before_bands)
    a_ndvi, a_mndwi, a_ndbi = compute_indices(after_bands)
    before_cls = classify_scene(b_ndvi, b_mndwi, b_ndbi, valid_mask, thresholds)
    after_cls = classify_scene(a_ndvi, a_mndwi, a_ndbi, valid_mask, thresholds)

    before_class_ha = {
        CLASS_NAMES[c]: round(int((before_cls == c).sum()) * pixel_area_ha, 2)
        for c in [CLASS_WATER, CLASS_BUILT_UP, CLASS_VEGETATION, CLASS_CROPLAND, CLASS_BARE]
    }
    after_class_ha = {
        CLASS_NAMES[c]: round(int((after_cls == c).sum()) * pixel_area_ha, 2)
        for c in [CLASS_WATER, CLASS_BUILT_UP, CLASS_VEGETATION, CLASS_CROPLAND, CLASS_BARE]
    }

    change_label, filtered_masks = detect_changes(before_cls, after_cls, valid_mask, min_pixels)

    stats = []
    print("  Change stats (filtered >= 0.5 ha):")
    for cat in CHANGE_CATEGORIES:
        px = int(filtered_masks[cat].sum())
        ha = round(px * pixel_area_ha, 2)
        pct = round((ha / valid_ha) * 100.0, 2) if valid_ha > 0 else 0.0
        stats.append({"class": cat, "hectares": ha, "percent": pct, "pixels": px})
        print(f"    {cat:22s}: {ha:8.2f} ha ({pct:5.2f}%)")

    # Export PNGs & bounds.json
    out_dir = outputs_root / region_name
    out_dir.mkdir(parents=True, exist_ok=True)
    render_rgb_png(before_bands, out_dir / "before_rgb.png")
    render_rgb_png(after_bands, out_dir / "after_rgb.png")
    category_files = render_change_pngs(filtered_masks, category_colors, out_dir)

    west, south, east, north = exact_wgs84
    before_date = str(before_item.datetime.date())
    after_date = str(after_item.datetime.date())
    bounds_payload = {
        "region": region_name,
        "display_name": region_cfg["display_name"],
        "description": region_cfg.get("description", ""),
        "bbox": bbox,
        "exact_wgs84_bounds": [round(v, 6) for v in exact_wgs84],
        "folium_bounds": [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]],
        "crs": dst_crs,
        "resolution_m": res,
        "width": dst_width,
        "height": dst_height,
        "before_date": before_date,
        "after_date": after_date,
        "before_scene_id": before_item.id,
        "after_scene_id": after_item.id,
        "before_cloud_cover_pct": round(float(before_item.properties.get("eo:cloud_cover", 0.0)), 2),
        "after_cloud_cover_pct": round(float(after_item.properties.get("eo:cloud_cover", 0.0)), 2),
        "before_aoi_valid_pct": round(before_valid_pct, 2),
        "after_aoi_valid_pct": round(after_valid_pct, 2),
        "before_processing_baseline": str(before_item.properties.get("s2:processing_baseline", "")),
        "after_processing_baseline": str(after_item.properties.get("s2:processing_baseline", "")),
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "valid_hectares": valid_ha,
        "valid_percent": valid_pct,
        "min_change_area_ha": float(settings["min_change_area_ha"]),
        "registration": reg_info,
        "categories": CHANGE_CATEGORIES,
        "category_colors": category_colors,
        "category_files": category_files,
        "thresholds": thresholds,
        "before_class_ha": before_class_ha,
        "after_class_ha": after_class_ha,
        "change_stats": stats,
    }
    with open(out_dir / "bounds.json", "w", encoding="utf-8") as f:
        json.dump(bounds_payload, f, indent=2)

    # Also export compressed native-grid masks (.npz) and affine grid.json for Draw-and-Analyse
    mask_arrays = {slugify_category(cat): filtered_masks[cat].astype(bool) for cat in CHANGE_CATEGORIES}
    np.savez_compressed(out_dir / "masks.npz", **mask_arrays)
    grid_payload = {
        "region": region_name,
        "display_name": region_cfg["display_name"],
        "before_date": before_date,
        "after_date": after_date,
        "crs": dst_crs,
        "resolution_m": res,
        "pixel_area_ha": round(pixel_area_ha, 6),
        "width": dst_width,
        "height": dst_height,
        "transform": [
            float(dst_transform.a),
            float(dst_transform.b),
            float(dst_transform.c),
            float(dst_transform.d),
            float(dst_transform.e),
            float(dst_transform.f),
        ],
        "bounds_utm": [
            float(dst_transform.c),
            float(dst_transform.f + dst_transform.e * dst_height),
            float(dst_transform.c + dst_transform.a * dst_width),
            float(dst_transform.f),
        ],
        "exact_wgs84_bounds": bounds_payload["exact_wgs84_bounds"],
        "folium_bounds": bounds_payload["folium_bounds"],
        "categories": CHANGE_CATEGORIES,
        "category_keys": {cat: slugify_category(cat) for cat in CHANGE_CATEGORIES},
        "category_colors": category_colors,
        "masks_file": "masks.npz",
    }
    with open(out_dir / "grid.json", "w", encoding="utf-8") as f:
        json.dump(grid_payload, f, indent=2)

    return {
        "region": region_name,
        "cfg": region_cfg,
        "bounds": bounds_payload,
        "stats": stats,
        "before_item": before_item,
        "after_item": after_item,
        "before_cls": before_cls,
        "after_cls": after_cls,
        "change_label": change_label,
        "valid_mask": valid_mask,
        "transform": dst_transform,
        "crs": dst_crs,
    }


def save_region_to_db(result: dict, db_path: Path):
    session, _ = get_session(db_path)
    try:
        b = result["bounds"]
        rname = result["region"]
        bbox = b["bbox"]
        reg = session.get(Region, rname) or Region(region=rname)
        reg.display_name = b["display_name"]
        reg.description = b["description"]
        reg.min_lon, reg.min_lat, reg.max_lon, reg.max_lat = bbox
        reg.before_date = b["before_date"]
        reg.after_date = b["after_date"]
        reg.valid_hectares = b["valid_hectares"]
        reg.valid_percent = b["valid_percent"]
        reg.registration_dx_px = b["registration"]["dx_px"]
        reg.registration_dy_px = b["registration"]["dy_px"]
        reg.registration_shift_px = b["registration"]["shift_px"]
        reg.registration_corrected = b["registration"]["corrected"]
        session.merge(reg)

        # Replace scenes for region
        session.query(Scene).filter(Scene.region == rname).delete()
        session.add(
            Scene(
                region=rname,
                period="before",
                scene_id=b["before_scene_id"],
                acquisition_date=b["before_date"],
                cloud_cover_pct=b["before_cloud_cover_pct"],
                aoi_valid_pct=b["before_aoi_valid_pct"],
                processing_baseline=b["before_processing_baseline"],
                crs=b["crs"],
            )
        )
        session.add(
            Scene(
                region=rname,
                period="after",
                scene_id=b["after_scene_id"],
                acquisition_date=b["after_date"],
                cloud_cover_pct=b["after_cloud_cover_pct"],
                aoi_valid_pct=b["after_aoi_valid_pct"],
                processing_baseline=b["after_processing_baseline"],
                crs=b["crs"],
            )
        )

        # Replace change_stats for region
        session.query(ChangeStat).filter(ChangeStat.region == rname).delete()
        for row in result["stats"]:
            session.add(
                ChangeStat(
                    region=rname,
                    change_class=row["class"],
                    hectares=row["hectares"],
                    percent=row["percent"],
                )
            )
        session.commit()
    finally:
        session.close()


def save_validation_points(
    all_points: List[dict], csv_path: Path, db_path: Path, overwrite_csv: bool = True
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    for i, pt in enumerate(all_points, start=1):
        pt["point_id"] = i
    cols = [
        "point_id",
        "region",
        "lat",
        "lon",
        "maps_url",
        "before_class",
        "after_class",
        "predicted_label",
        "true_label",
        "notes",
    ]
    df = pd.DataFrame(all_points)[cols]

    # Do not wipe an existing manually labelled CSV unless requested.
    write_csv = overwrite_csv or not csv_path.exists()
    if csv_path.exists() and not overwrite_csv:
        existing = pd.read_csv(csv_path)
        has_labels = existing["true_label"].fillna("").astype(str).str.strip().ne("").any()
        write_csv = not has_labels
    if write_csv:
        df.to_csv(csv_path, index=False)
        print(f"\nSaved {len(df)} unlabelled stratified validation points to {csv_path}")

    session, _ = get_session(db_path)
    try:
        regions_seen = sorted(df["region"].unique().tolist())
        existing_labelled = (
            session.query(ValidationSample)
            .filter(ValidationSample.true_label.isnot(None), ValidationSample.true_label != "")
            .count()
        )
        if existing_labelled == 0:
            session.query(ValidationSample).filter(
                ValidationSample.region.in_(regions_seen)
            ).delete(synchronize_session=False)
            for row in df.to_dict(orient="records"):
                session.add(
                    ValidationSample(
                        region=row["region"],
                        lat=row["lat"],
                        lon=row["lon"],
                        true_label=None,
                        predicted_label=row["predicted_label"],
                    )
                )
            session.commit()
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description="Run offline Sentinel-2 land change pipeline.")
    parser.add_argument("--config", type=Path, default=Path("config/regions.yaml"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--db", type=Path, default=Path("data/landchange.db"))
    parser.add_argument("--validation-csv", type=Path, default=Path("data/validation_points.csv"))
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="Optional single region key to run (default: all regions in config).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    settings = cfg["settings"]
    thresholds = cfg["thresholds"]
    category_colors = cfg["category_colors"]
    regions = cfg["regions"]

    if args.region:
        if args.region not in regions:
            raise ValueError(f"Unknown region '{args.region}'. Available: {list(regions.keys())}")
        target_regions = {args.region: regions[args.region]}
    else:
        target_regions = regions

    print(f"Connecting to STAC API: {STAC_URL}")
    catalog = pystac_client.Client.open(STAC_URL)

    rng = np.random.default_rng(int(settings["random_seed"]))
    total_pts = int(settings["validation_total_points"])
    per_region_pts = max(10, total_pts // len(target_regions))
    remainder = total_pts - per_region_pts * len(target_regions)

    all_points = []
    for idx, (rname, rcfg) in enumerate(target_regions.items()):
        result = process_region(
            rname, rcfg, settings, thresholds, category_colors, catalog, args.outputs
        )
        save_region_to_db(result, args.db)

        n_pts = per_region_pts + (1 if idx < remainder else 0)
        pts = sample_validation_points(result, n_pts, rng)
        all_points.extend(pts)
        print(f"  Generated {len(pts)} validation points for {rname}")

    # Only regenerate master 60-pt CSV when running all regions (or if CSV doesn't exist yet)
    if args.region is None or not args.validation_csv.exists():
        save_validation_points(all_points, args.validation_csv, args.db, overwrite_csv=True)
    else:
        print(
            f"\nSingle-region run complete ({args.region}). "
            f"Run without --region to regenerate combined 60-point {args.validation_csv}."
        )

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()
