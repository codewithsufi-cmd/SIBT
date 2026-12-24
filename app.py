"""Streamlit dashboard for Satellite Image-Based Land Transformation Detection.

Reads ONLY precomputed files under outputs/ and data/landchange.db.
Never downloads satellite imagery or runs heavy geospatial processing.
"""

import base64
import io
import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

import folium
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium
from streamlit_image_comparison import image_comparison

ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "landchange.db"
OUTPUTS_DIR = ROOT / "outputs"
VALIDATION_CSV = ROOT / "data" / "validation_points.csv"

st.set_page_config(
    page_title="SIBT — Land Transformation Monitor",
    page_icon="🛰️",
    layout="wide",
)


def query_db(sql: str, params: Tuple = ()) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn, params=params)


@st.cache_data
def load_regions() -> pd.DataFrame:
    return query_db("SELECT * FROM regions ORDER BY region")


@st.cache_data
def load_bounds(region: str) -> dict:
    path = OUTPUTS_DIR / region / "bounds.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_scenes(region: str) -> pd.DataFrame:
    return query_db(
        "SELECT period, acquisition_date, scene_id, cloud_cover_pct, aoi_valid_pct, "
        "processing_baseline, crs FROM scenes WHERE region = ? ORDER BY period DESC",
        (region,),
    )


@st.cache_data
def load_change_stats(region: str) -> pd.DataFrame:
    return query_db(
        'SELECT "class" AS category, hectares, percent FROM change_stats WHERE region = ?',
        (region,),
    )


@st.cache_data
def load_validation_metrics() -> pd.DataFrame:
    return query_db("SELECT region, metric, value FROM validation ORDER BY region, metric")


@st.cache_data
def load_validation_samples(region: str = None) -> pd.DataFrame:
    if region:
        return query_db(
            "SELECT region, lat, lon, predicted_label, true_label "
            "FROM validation_samples WHERE region = ?",
            (region,),
        )
    return query_db("SELECT region, lat, lon, predicted_label, true_label FROM validation_samples")


def pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_filtered_overlay(
    region: str, bounds: dict, selected_categories: List[str]
) -> Tuple[Image.Image, bool]:
    """Composite selected category mask PNGs into one transparent RGBA overlay."""
    h = int(bounds["height"])
    w = int(bounds["width"])
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    any_pixels = False

    category_files = bounds.get("category_files", {})
    for cat in selected_categories:
        fname = category_files.get(cat)
        if not fname:
            continue
        mask_path = OUTPUTS_DIR / region / fname
        if not mask_path.exists():
            continue
        arr = np.array(Image.open(mask_path).convert("RGBA"))
        alpha = arr[:, :, 3] > 0
        if np.any(alpha):
            canvas[alpha] = arr[alpha]
            any_pixels = True

    return Image.fromarray(canvas, mode="RGBA"), any_pixels


def build_indicative_summary(
    stats_df: pd.DataFrame, valid_ha: float, display_name: str, before_date: str, after_date: str
) -> List[str]:
    """Generate short indicative environmental impact bullets from real DB numbers."""
    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    veg_loss = lookup.get("vegetation loss", 0.0)
    veg_gain = lookup.get("vegetation gain", 0.0)
    net_veg = veg_gain - veg_loss
    urban = lookup.get("urban expansion", 0.0)
    agri = lookup.get("agricultural change", 0.0)
    water_gain = lookup.get("water gain", 0.0)
    water_loss = lookup.get("water loss", 0.0)
    net_water = water_gain - water_loss

    bullets = [
        f"**Impervious surface pressure ({display_name}, {before_date} → {after_date}):** "
        f"`{urban:.1f} ha` (`{(urban / valid_ha * 100) if valid_ha else 0:.2f}%` of valid AOI) "
        "shifted into the rule-based built-up class, indicating potential higher stormwater runoff "
        "and localized urban heat-island intensity.",
        f"**Vegetation balance:** `{veg_loss:.1f} ha` vegetation loss vs `{veg_gain:.1f} ha` gain "
        f"(net `{net_veg:+.1f} ha`). Net loss may reduce canopy shading, soil retention, and local "
        "carbon/habitat value; verify whether changes are permanent clearing or seasonal phenology.",
        f"**Surface water balance:** `{water_gain:.1f} ha` gain vs `{water_loss:.1f} ha` loss "
        f"(net `{net_water:+.1f} ha`). Short-term shifts can reflect rainfall, reservoir operation, "
        "or aquatic weed growth rather than structural wetland loss/creation.",
        f"**Agricultural / sparse-cover dynamics:** `{agri:.1f} ha` transitioned among cropland/sparse "
        "vegetation, bare soil, and other non-built/non-water classes, often tied to harvest cycles "
        "or fallow land.",
    ]
    return bullets


def render_legend_html(categories: List[str], colors: Dict[str, str]) -> str:
    items = []
    for cat in categories:
        c = colors.get(cat, "#777777")
        items.append(
            f'<span style="display:inline-flex;align-items:center;margin-right:14px;font-size:13px;">'
            f'<span style="width:12px;height:12px;background:{c};display:inline-block;'
            f'margin-right:6px;border-radius:2px;border:1px solid #333;"></span>{cat.title()}</span>'
        )
    return '<div style="margin:6px 0 12px 0;line-height:1.9;">' + "".join(items) + "</div>"


def main():
    st.title("🛰️ Satellite Land Transformation & Environmental Impact Monitor")
    st.caption(
        "Sentinel-2 L2A (10 m) change detection • Precomputed offline pipeline • "
        "Indicative environmental screening"
    )

    regions_df = load_regions()
    if regions_df.empty:
        st.error(
            "No precomputed data found in `data/landchange.db`. "
            "Run `python -m pipeline.run_pipeline` offline first."
        )
        return

    # --- Sidebar controls ---
    st.sidebar.header("Controls")
    region_options = {
        row["region"]: f"{row['display_name']} ({row['region']})"
        for _, row in regions_df.iterrows()
    }
    selected_region = st.sidebar.selectbox(
        "Region",
        options=list(region_options.keys()),
        format_func=lambda k: region_options[k],
    )

    bounds = load_bounds(selected_region)
    if not bounds:
        st.error(f"Missing `outputs/{selected_region}/bounds.json`.")
        return

    before_date = bounds["before_date"]
    after_date = bounds["after_date"]
    st.sidebar.selectbox("Before Date (precomputed)", options=[before_date], index=0)
    st.sidebar.selectbox("After Date (precomputed)", options=[after_date], index=0)

    all_categories = bounds.get("categories", [])
    category_colors = bounds.get("category_colors", {})
    selected_categories = st.sidebar.multiselect(
        "Change Categories",
        options=all_categories,
        default=all_categories,
    )

    reg_info = bounds.get("registration", {})
    st.sidebar.markdown("---")
    st.sidebar.subheader("Scene & Grid Info")
    st.sidebar.markdown(
        f"- **CRS / Grid:** `{bounds['crs']}` @ `{bounds['resolution_m']} m` "
        f"({bounds['width']}×{bounds['height']} px)\n"
        f"- **Valid AOI:** `{bounds['valid_hectares']:.1f} ha` (`{bounds['valid_percent']:.1f}%`)\n"
        f"- **Min patch filter:** `{bounds['min_change_area_ha']} ha`\n"
        f"- **Reg. shift:** `{reg_info.get('shift_px', 0):.3f} px` "
        f"(corrected: `{reg_info.get('corrected', False)}`)"
    )

    stats_df = load_change_stats(selected_region)
    filtered_stats = stats_df[stats_df["category"].isin(selected_categories)].copy()
    valid_ha = float(bounds.get("valid_hectares", 0.0))

    # --- Main tabs ---
    tab_main, tab_val, tab_method = st.tabs(
        ["Change Analysis", "Validation & QA", "Methodology & Limits"]
    )

    with tab_main:
        st.subheader(bounds["display_name"])
        st.write(bounds.get("description", ""))

        total_change_ha = float(filtered_stats["hectares"].sum()) if not filtered_stats.empty else 0.0
        total_change_pct = (total_change_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Before → After", f"{before_date} → {after_date}")
        c2.metric("Valid Unmasked Area", f"{valid_ha:,.1f} ha", f"{bounds['valid_percent']:.1f}% of AOI")
        c3.metric(
            "Selected Change Area",
            f"{total_change_ha:,.1f} ha",
            f"{total_change_pct:.2f}% of valid AOI",
        )
        c4.metric(
            "Registration Shift",
            f"{reg_info.get('shift_px', 0.0):.3f} px",
            "Corrected" if reg_info.get("corrected") else "Within 0.5 px",
        )

        # --- Before/After Swipe Slider ---
        st.markdown("### Before / After Comparison Slider")
        before_path = OUTPUTS_DIR / selected_region / "before_rgb.png"
        after_path = OUTPUTS_DIR / selected_region / "after_rgb.png"
        if before_path.exists() and after_path.exists():
            before_img = Image.open(before_path).convert("RGB")
            after_img = Image.open(after_path).convert("RGB")
            image_comparison(
                img1=before_img,
                img2=after_img,
                label1=f"Before ({before_date})",
                label2=f"After ({after_date})",
                width=900,
                starting_position=50,
                show_labels=True,
                make_responsive=True,
                in_memory=True,
            )
            st.caption(
                "Natural-color Sentinel-2 RGB previews (B04/B03/B02, 2–98% stretch). "
                "Drag the divider to compare land cover change."
            )
        else:
            st.warning("RGB preview images not found.")

        # --- Folium Change Overlay Map ---
        st.markdown("### Spatial Change Map")
        if selected_categories:
            st.markdown(
                render_legend_html(selected_categories, category_colors),
                unsafe_allow_html=True,
            )
        else:
            st.info("Select at least one change category in the sidebar to display overlays.")

        f_bounds = bounds["folium_bounds"]  # [[south, west], [north, east]]
        center_lat = (f_bounds[0][0] + f_bounds[1][0]) / 2.0
        center_lon = (f_bounds[0][1] + f_bounds[1][1]) / 2.0

        m = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri World Imagery",
            overlay=False,
            control=True,
        ).add_to(m)

        if selected_categories:
            overlay_img, has_px = build_filtered_overlay(selected_region, bounds, selected_categories)
            if has_px:
                folium.raster_layers.ImageOverlay(
                    image=pil_to_data_uri(overlay_img),
                    bounds=f_bounds,
                    opacity=0.82,
                    name="Detected Land Change",
                    interactive=False,
                    zindex=2,
                ).add_to(m)

        folium.Rectangle(
            bounds=f_bounds,
            color="#111111",
            weight=1.5,
            fill=False,
            tooltip=f"{bounds['display_name']} AOI",
        ).add_to(m)
        folium.LayerControl().add_to(m)
        m.fit_bounds(f_bounds)
        st_folium(m, width=None, height=480, returned_objects=[])

        # --- Stats Table + Bar Chart ---
        st.markdown("### Change Area Statistics (SQLite)")
        if filtered_stats.empty:
            st.info("No categories selected or no stats available.")
        else:
            display_df = filtered_stats.copy()
            display_df["category"] = display_df["category"].str.title()
            display_df = display_df.rename(
                columns={"category": "Category", "hectares": "Hectares (ha)", "percent": "Percent (%)"}
            )
            col_tbl, col_chart = st.columns([1, 1.4])
            with col_tbl:
                st.dataframe(display_df, use_container_width=True, hide_index=True)
            with col_chart:
                chart_df = filtered_stats.set_index("category")[["hectares", "percent"]]
                metric_pick = st.radio(
                    "Chart metric", ["hectares", "percent"], horizontal=True, key="chart_metric"
                )
                st.bar_chart(chart_df[[metric_pick]], height=280)

        # Before vs After class totals
        with st.expander("Before vs After Land Cover Totals (hectares)"):
            b_cls = bounds.get("before_class_ha", {})
            a_cls = bounds.get("after_class_ha", {})
            lc_rows = []
            for k in sorted(set(b_cls.keys()) | set(a_cls.keys())):
                bh = b_cls.get(k, 0.0)
                ah = a_cls.get(k, 0.0)
                lc_rows.append(
                    {
                        "Class": k.title(),
                        f"Before ({before_date}) ha": round(bh, 2),
                        f"After ({after_date}) ha": round(ah, 2),
                        "Delta (ha)": round(ah - bh, 2),
                    }
                )
            st.dataframe(pd.DataFrame(lc_rows), use_container_width=True, hide_index=True)

        # --- Indicative Environmental Impact Summary ---
        st.markdown("### Environmental Impact Summary *(Indicative)*")
        st.warning(
            "**Indicative screening only:** The points below summarize spectral rule-based "
            "pixel changes at 10 m resolution. They are NOT field-verified ecological, "
            "hydrological, or regulatory environmental impact assessments."
        )
        for bullet in build_indicative_summary(
            stats_df, valid_ha, bounds["display_name"], before_date, after_date
        ):
            st.markdown(f"- {bullet}")

    with tab_val:
        st.subheader("Validation Metrics & Sample QA")
        val_df = load_validation_metrics()
        samples_all = load_validation_samples()
        samples_reg = load_validation_samples(selected_region)

        n_total = len(samples_all)
        n_labelled = (
            int(samples_all["true_label"].fillna("").astype(str).str.strip().ne("").sum())
            if not samples_all.empty
            else 0
        )

        st.progress(n_labelled / n_total if n_total else 0.0)
        st.write(f"**Manual labelling status:** `{n_labelled} / {n_total}` stratified random points labelled.")

        if val_df.empty:
            st.info(
                "**Validation metrics are pending manual labelling.** No metrics are fabricated.\n\n"
                "To compute accuracy metrics:\n"
                "1. Open `data/validation_points.csv`.\n"
                "2. Visually inspect each `(lat, lon)` coordinate on high-resolution imagery "
                "and fill the `true_label` column.\n"
                "3. Run `python -m pipeline.validate` to compute confusion matrix, overall accuracy, "
                "precision, recall, F1, and Cohen's kappa and store them in `data/landchange.db`."
            )
        else:
            st.markdown("#### Overall Metrics")
            overall = val_df[val_df["region"] == "overall"].set_index("metric")["value"]
            if not overall.empty:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Overall Accuracy", f"{overall.get('overall_accuracy', 0):.3f}")
                m2.metric("Macro Precision", f"{overall.get('precision_macro', 0):.3f}")
                m3.metric("Macro Recall", f"{overall.get('recall_macro', 0):.3f}")
                m4.metric("Macro F1", f"{overall.get('f1_macro', 0):.3f}")
                m5.metric("Cohen's Kappa", f"{overall.get('cohen_kappa', 0):.3f}")

            cm_path = OUTPUTS_DIR / "confusion_matrix_overall.csv"
            if cm_path.exists():
                st.markdown("#### Confusion Matrix (rows = true label, cols = predicted label)")
                st.dataframe(pd.read_csv(cm_path, index_col=0), use_container_width=True)

            st.markdown("#### All Stored Validation Rows (`validation` table)")
            st.dataframe(val_df, use_container_width=True, hide_index=True)

        st.markdown(f"#### Stratified Validation Points — {bounds['display_name']}")
        if not samples_reg.empty:
            vmap = folium.Map(
                location=[
                    float(samples_reg["lat"].mean()),
                    float(samples_reg["lon"].mean()),
                ],
                zoom_start=13,
                tiles="OpenStreetMap",
            )
            for _, r in samples_reg.iterrows():
                color = category_colors.get(r["predicted_label"], "#555555")
                tl = r["true_label"] if pd.notna(r["true_label"]) and str(r["true_label"]).strip() else "(unlabelled)"
                folium.CircleMarker(
                    location=[r["lat"], r["lon"]],
                    radius=5,
                    color="#111111",
                    weight=1,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.9,
                    tooltip=f"pred: {r['predicted_label']} | true: {tl}",
                ).add_to(vmap)
            vmap.fit_bounds(bounds["folium_bounds"])
            st_folium(vmap, width=None, height=340, returned_objects=[], key="val_map")
            st.dataframe(samples_reg, use_container_width=True, hide_index=True)

        st.markdown("#### Scene Provenance & Registration Log")
        scenes_df = load_scenes(selected_region)
        if not scenes_df.empty:
            st.dataframe(scenes_df, use_container_width=True, hide_index=True)

    with tab_method:
        st.subheader("Pipeline Methodology")
        st.markdown(
            """
- **Imagery:** Sentinel-2 L2A surface reflectance from Microsoft Planetary Computer STAC API.
- **Bands:** `B03`, `B04`, `B08`, `B11` for spectral indices; `SCL` for cloud/shadow masking; `B02` fetched strictly for true-color RGB preview.
- **Reflectance Offset:** Handles Sentinel-2 processing baseline `>= 04.00` (`+1000` DN offset) when scaling to `[0, 1]`.
- **Registration:** OpenCV phase correlation (`cv2.phaseCorrelate`) on NIR (`B08`) with Hanning window; shifts `> 0.5 px` are corrected with affine warp.
- **Indices:**
  - `NDVI = (B08 - B04) / (B08 + B04)`
  - `MNDWI = (B03 - B11) / (B03 + B11)`
  - `NDBI = (B11 - B08) / (B11 + B08)`
- **Rule-based classification (per date, priority order):**
  1. `water`: `MNDWI > 0.1`
  2. `built-up`: `NDBI > 0.0` and `NDVI < 0.2`
  3. `vegetation`: `NDVI > 0.5`
  4. `cropland/sparse veg`: `0.2 <= NDVI <= 0.5`
  5. `bare`: remaining valid pixels
- **Change filter:** 8-connected components smaller than `0.5 ha` (`50` pixels at 10 m) are removed per category.
- **Area calculation:** `pixel_count × 0.01 ha`.
            """
        )
        limits_path = ROOT / "DATASET_LIMITATIONS.md"
        if limits_path.exists():
            with open(limits_path, "r", encoding="utf-8") as f:
                st.markdown(f.read())


if __name__ == "__main__":
    main()
