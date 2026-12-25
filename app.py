"""Streamlit dashboard for Satellite Image-Based Land Transformation Detection.

Reads ONLY precomputed files under outputs/ and data/landchange.db.
Never downloads satellite imagery or runs heavy geospatial processing.
"""

import base64
import html
import io
import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

import altair as alt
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
STYLES_PATH = ROOT / "styles.css"

st.set_page_config(page_title="Land Change Explorer", page_icon="🛰️",
                   layout="wide", initial_sidebar_state="expanded")


def inject_styles():
    """Load and inject styles.css once per run."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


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


# --- Pure UI formatting helpers (no data changes) ---


def hex_to_tint(hex_color: str, alpha: float = 0.14) -> str:
    """Create a light translucent tint matching a category hex color."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return "rgba(62, 142, 126, 0.12)"
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def inline_md_to_html(text: str) -> str:
    """Safely convert **bold** and `code` markdown snippets into HTML."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+)`", r'<code class="eo-mono">\1</code>', escaped)
    return escaped


def format_countup_number(value: float, decimals: int = 2) -> str:
    """Render integer part with pure-CSS count-up and exact decimal suffix."""
    formatted = f"{value:.{decimals}f}"
    if "." in formatted:
        int_s, dec_s = formatted.split(".", 1)
        dec_html = f"<span>.{dec_s}</span>"
    else:
        int_s, dec_html = formatted, ""
    int_val = max(0, int(int_s)) if int_s.isdigit() else 0
    return (
        f'<span class="eo-count-int" style="--eo-target:{int_val};">'
        f'<span class="eo-count-fallback">{html.escape(int_s)}</span>'
        f"</span>{dec_html}"
    )


def render_section_header(title: str, subtitle: str = ""):
    sub_html = f'<p class="eo-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="eo-section-head">'
        f'<h3 class="eo-section-title">{html.escape(title)}</h3>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="eo-hero">
          <div class="eo-hero-eyebrow">Earth Observation Research Dashboard</div>
          <h1 class="eo-hero-title">Satellite Land Transformation &amp; Environmental Impact Monitor</h1>
          <p class="eo-hero-subtitle">
            Tracking multi-year land-cover transitions across ~5×5 km corridors using cloud-masked
            Sentinel-2 surface reflectance and transparent spectral thresholds.
          </p>
          <div class="eo-pill-row">
            <span class="eo-badge"><span class="eo-badge-dot"></span>Sentinel-2</span>
            <span class="eo-badge"><span class="eo-badge-dot sky"></span>10 m resolution</span>
            <span class="eo-badge"><span class="eo-badge-dot sand"></span>Change Detection</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_region_strip(bounds: dict, before_date: str, after_date: str):
    st.markdown(
        f'<div class="eo-region-strip">'
        f'<div>'
        f'<div class="eo-region-name">{html.escape(bounds["display_name"])}</div>'
        f'<div class="eo-region-desc">{html.escape(bounds.get("description", ""))}</div>'
        f'</div>'
        f'<div class="eo-region-date-chip">{html.escape(before_date)} → {html.escape(after_date)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_overview_kpis(
    before_date: str,
    after_date: str,
    valid_ha: float,
    valid_pct: float,
    total_change_ha: float,
    total_change_pct: float,
    reg_info: dict,
):
    shift_px = float(reg_info.get("shift_px", 0.0))
    corrected = bool(reg_info.get("corrected", False))
    shift_note = "Corrected" if corrected else "Within 0.5 px"
    shift_accent = "#E9B872" if corrected else "#3E8E7E"
    shift_chip_bg = "rgba(233, 184, 114, 0.22)" if corrected else "rgba(62, 142, 126, 0.14)"

    st.markdown(
        f"""
        <div class="eo-kpi-grid">
          <div class="eo-metric-card" style="--card-accent:#3E8E7E;--chip-bg:rgba(62,142,126,0.12);">
            <div class="eo-metric-top">
              <span class="eo-metric-label">Observation Span</span>
              <span class="eo-pct-chip">L2A</span>
            </div>
            <div class="eo-metric-value" style="font-size:1.12rem;line-height:1.45;">
              {html.escape(before_date)} → {html.escape(after_date)}
            </div>
            <div class="eo-metric-foot">Same-season dry-weather pair</div>
          </div>
          <div class="eo-metric-card" style="--card-accent:#8EC5E6;--chip-bg:rgba(142,197,230,0.22);">
            <div class="eo-metric-top">
              <span class="eo-metric-label">Valid Unmasked Area</span>
              <span class="eo-pct-chip">{valid_pct:.1f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup_number(valid_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">Cloud &amp; shadow masked via SCL</div>
          </div>
          <div class="eo-metric-card" style="--card-accent:#2F7366;--chip-bg:rgba(47,115,102,0.12);">
            <div class="eo-metric-top">
              <span class="eo-metric-label">Selected Change</span>
              <span class="eo-pct-chip">{total_change_pct:.2f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup_number(total_change_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">Filtered patches ≥ 0.5 ha</div>
          </div>
          <div class="eo-metric-card" style="--card-accent:{shift_accent};--chip-bg:{shift_chip_bg};">
            <div class="eo-metric-top">
              <span class="eo-metric-label">Registration Shift</span>
              <span class="eo-pct-chip">{html.escape(shift_note)}</span>
            </div>
            <div class="eo-metric-value">
              {shift_px:.3f}<span class="eo-metric-unit">px</span>
            </div>
            <div class="eo-metric-foot">OpenCV phase correlation (B08)</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_category_cards(filtered_stats: pd.DataFrame, colors: Dict[str, str]):
    """Render one custom HTML metric card per selected change category."""
    if filtered_stats.empty:
        return
    cards = []
    for _, row in filtered_stats.iterrows():
        cat = str(row["category"])
        ha = float(row["hectares"])
        pct = float(row["percent"])
        accent = colors.get(cat, "#3E8E7E")
        chip_bg = hex_to_tint(accent, 0.14)
        cards.append(
            f'<div class="eo-metric-card" style="--card-accent:{accent};--chip-bg:{chip_bg};">'
            f'<div class="eo-metric-top">'
            f'<span class="eo-metric-label">{html.escape(cat)}</span>'
            f'<span class="eo-pct-chip">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="eo-metric-value">'
            f'{format_countup_number(ha, 2)}<span class="eo-metric-unit">ha</span>'
            f'</div>'
            f'<div class="eo-metric-foot">Share of valid unmasked AOI</div>'
            f'</div>'
        )
    st.markdown('<div class="eo-cat-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_legend_html(categories: List[str], colors: Dict[str, str]) -> str:
    items = []
    for cat in categories:
        c = colors.get(cat, "#777777")
        items.append(
            f'<span class="eo-legend-chip">'
            f'<span class="eo-legend-swatch" style="background:{c};"></span>'
            f'{html.escape(cat.title())}'
            f'</span>'
        )
    return '<div class="eo-legend">' + "".join(items) + "</div>"


def build_themed_bar_chart(
    filtered_stats: pd.DataFrame, metric_pick: str, colors: Dict[str, str]
) -> alt.Chart:
    """Styled Altair bar chart matching exact pipeline colors and light theme."""
    plot_df = filtered_stats.copy()
    plot_df["label"] = plot_df["category"].str.title()
    domain = plot_df["label"].tolist()
    range_colors = [colors.get(cat, "#3E8E7E") for cat in plot_df["category"].tolist()]
    y_title = "Area (hectares)" if metric_pick == "hectares" else "Share of valid AOI (%)"

    chart = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=36)
        .encode(
            x=alt.X(
                "label:N",
                sort=None,
                title=None,
                axis=alt.Axis(
                    labelAngle=-18,
                    labelFont="JetBrains Mono, monospace",
                    labelFontSize=11,
                    labelColor="#566576",
                    tickColor="rgba(31,42,55,0.12)",
                    domainColor="rgba(31,42,55,0.14)",
                ),
            ),
            y=alt.Y(
                f"{metric_pick}:Q",
                title=y_title,
                axis=alt.Axis(
                    titleFont="Inter, sans-serif",
                    titleFontSize=11,
                    titleColor="#566576",
                    labelFont="JetBrains Mono, monospace",
                    labelFontSize=11,
                    labelColor="#566576",
                    gridColor="rgba(31,42,55,0.08)",
                    domain=False,
                    tickSize=0,
                ),
            ),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=domain, range=range_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Category"),
                alt.Tooltip("hectares:Q", title="Hectares (ha)", format=".2f"),
                alt.Tooltip("percent:Q", title="Percent (%)", format=".2f"),
            ],
        )
        .properties(height=300, background="transparent")
        .configure_view(strokeOpacity=0)
    )
    return chart


def render_validation_tiles(overall: pd.Series):
    items = [
        ("Accuracy", float(overall.get("overall_accuracy", 0)), "#3E8E7E", "Overall share correct"),
        ("Precision", float(overall.get("precision_macro", 0)), "#2F7366", "Macro positive fidelity"),
        ("Recall", float(overall.get("recall_macro", 0)), "#4793B8", "Macro detection rate"),
        ("F1 Score", float(overall.get("f1_macro", 0)), "#8EC5E6", "Precision–recall balance"),
        ("Kappa", float(overall.get("cohen_kappa", 0)), "#E9B872", "Agreement above chance"),
    ]
    tiles = []
    for label, val, accent, foot in items:
        tiles.append(
            f'<div class="eo-metric-card" style="--card-accent:{accent};--chip-bg:{hex_to_tint(accent, 0.14)};">'
            f'<div class="eo-metric-top">'
            f'<span class="eo-metric-label">{html.escape(label)}</span>'
            f'<span class="eo-pct-chip">{val * 100:.1f}%</span>'
            f'</div>'
            f'<div class="eo-metric-value">{val:.3f}</div>'
            f'<div class="eo-metric-foot">{html.escape(foot)}</div>'
            f'</div>'
        )
    st.markdown('<div class="eo-val-grid">' + "".join(tiles) + "</div>", unsafe_allow_html=True)


def render_footer():
    st.markdown(
        """
        <div class="eo-footer">
          <div>
            <span class="eo-footer-brand">SIBT</span> · Satellite Image-Based Land Transformation Detection
          </div>
          <div class="eo-footer-mono">
            Data source: Sentinel-2 L2A via Microsoft Planetary Computer · Precomputed offline
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    inject_styles()
    render_hero()

    regions_df = load_regions()
    if regions_df.empty:
        st.error(
            "No precomputed data found in `data/landchange.db`. "
            "Run `python -m pipeline.run_pipeline` offline first."
        )
        render_footer()
        return

    # --- Sidebar controls ---
    st.sidebar.markdown(
        """
        <div class="eo-sidebar-brand">
          <span class="eo-sidebar-dot"></span>
          <div>
            <div class="eo-sidebar-title">SIBT Monitor</div>
            <div class="eo-sidebar-sub">Earth Observation Lab</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="eo-sidebar-heading">Area &amp; Dates</div>', unsafe_allow_html=True)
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
        render_footer()
        return

    before_date = bounds["before_date"]
    after_date = bounds["after_date"]
    st.sidebar.selectbox("Before Date (precomputed)", options=[before_date], index=0)
    st.sidebar.selectbox("After Date (precomputed)", options=[after_date], index=0)

    all_categories = bounds.get("categories", [])
    category_colors = bounds.get("category_colors", {})
    st.sidebar.markdown('<div class="eo-sidebar-heading">Layers</div>', unsafe_allow_html=True)
    selected_categories = st.sidebar.multiselect(
        "Change Categories",
        options=all_categories,
        default=all_categories,
    )

    reg_info = bounds.get("registration", {})
    st.sidebar.markdown('<div class="eo-sidebar-heading">Scene &amp; Grid Info</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        f"""
        <div class="eo-scene-card">
          <div class="eo-scene-row">
            <span class="eo-scene-key">CRS</span>
            <span class="eo-scene-val">{html.escape(str(bounds['crs']))}</span>
          </div>
          <div class="eo-scene-row">
            <span class="eo-scene-key">Grid</span>
            <span class="eo-scene-val">{bounds['width']}×{bounds['height']} @ {bounds['resolution_m']} m</span>
          </div>
          <div class="eo-scene-row">
            <span class="eo-scene-key">Valid AOI</span>
            <span class="eo-scene-val">{bounds['valid_hectares']:.1f} ha ({bounds['valid_percent']:.1f}%)</span>
          </div>
          <div class="eo-scene-row">
            <span class="eo-scene-key">Min Patch</span>
            <span class="eo-scene-val">{bounds['min_change_area_ha']} ha</span>
          </div>
          <div class="eo-scene-row">
            <span class="eo-scene-key">Reg. Shift</span>
            <span class="eo-scene-val">{reg_info.get('shift_px', 0):.3f} px</span>
          </div>
          <div class="eo-scene-row">
            <span class="eo-scene-key">Corrected</span>
            <span class="eo-scene-val">{'Yes' if reg_info.get('corrected', False) else 'No'}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats_df = load_change_stats(selected_region)
    filtered_stats = stats_df[stats_df["category"].isin(selected_categories)].copy()
    valid_ha = float(bounds.get("valid_hectares", 0.0))
    total_change_ha = float(filtered_stats["hectares"].sum()) if not filtered_stats.empty else 0.0
    total_change_pct = (total_change_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0

    # --- Region banner + KPI strip (shared context above tabs) ---
    render_region_strip(bounds, before_date, after_date)
    render_overview_kpis(
        before_date,
        after_date,
        valid_ha,
        float(bounds["valid_percent"]),
        total_change_ha,
        total_change_pct,
        reg_info,
    )

    # --- Rounded Pill Tabs ---
    tab_compare, tab_map, tab_stats, tab_val, tab_about = st.tabs(
        ["Compare", "Change Map", "Statistics", "Validation", "About"]
    )

    # ================= TAB 1: COMPARE =================
    with tab_compare:
        render_section_header(
            "Before / After Imagery",
            "Drag the divider across true-color Sentinel-2 previews to inspect visual change.",
        )
        with st.container(border=True, key="card_slider"):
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
                    width=920,
                    starting_position=50,
                    show_labels=True,
                    make_responsive=True,
                    in_memory=True,
                )
                st.caption(
                    f"Source: Sentinel-2 L2A via Microsoft Planetary Computer • "
                    f"Dates: {before_date} vs {after_date} • Natural-color RGB (B04/B03/B02, 2–98% stretch)."
                )
            else:
                st.warning("RGB preview images not found.")

        st.markdown(
            '<div class="eo-callout sage">'
            "<strong>Quick tip:</strong> Switch to <strong>Change Map</strong> to overlay filtered "
            "change masks on OpenStreetMap or Esri satellite tiles, and open <strong>Statistics</strong> "
            "for hectares, percentages, and the indicative environmental impact summary."
            "</div>",
            unsafe_allow_html=True,
        )

    # ================= TAB 2: CHANGE MAP =================
    with tab_map:
        render_section_header(
            "Spatial Change Overlay",
            "Interactive map aligned to the 10 m UTM grid; filter categories from the sidebar.",
        )
        with st.container(border=True, key="card_map"):
            if selected_categories:
                st.markdown(
                    render_legend_html(selected_categories, category_colors),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="eo-callout sky">Select at least one change category in the sidebar '
                    "to display overlay masks on the map.</div>",
                    unsafe_allow_html=True,
                )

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
                overlay_img, has_px = build_filtered_overlay(
                    selected_region, bounds, selected_categories
                )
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
                color="#1F2A37",
                weight=1.5,
                fill=False,
                tooltip=f"{bounds['display_name']} AOI",
            ).add_to(m)
            folium.LayerControl().add_to(m)
            m.fit_bounds(f_bounds)
            st_folium(m, width=None, height=500, returned_objects=[])

            st.caption(
                f"Source: Sentinel-2 L2A ({before_date} → {after_date}) • "
                f"Grid: {bounds['crs']} @ {bounds['resolution_m']} m • "
                "Toggle base layers via the control in the top-right corner."
            )

        if selected_categories:
            render_section_header("Selected Category Breakdown")
            render_category_cards(filtered_stats, category_colors)

    # ================= TAB 3: STATISTICS =================
    with tab_stats:
        render_section_header(
            "Change Area Statistics",
            "Precomputed pixel counts (10 m × 10 m = 0.01 ha) stored in SQLite.",
        )

        if filtered_stats.empty:
            st.markdown(
                '<div class="eo-callout sky">No categories selected or no statistics available.</div>',
                unsafe_allow_html=True,
            )
        else:
            render_category_cards(filtered_stats, category_colors)

            col_tbl, col_chart = st.columns([1, 1.35], gap="medium")
            with col_tbl:
                with st.container(border=True, key="card_stats_table"):
                    st.markdown("**Summary Table**")
                    display_df = filtered_stats.copy()
                    display_df["category"] = display_df["category"].str.title()
                    display_df = display_df.rename(
                        columns={
                            "category": "Category",
                            "hectares": "Hectares (ha)",
                            "percent": "Percent (%)",
                        }
                    )
                    st.dataframe(display_df, width="stretch", hide_index=True)
                    st.caption("Minimum-area filter: connected patches smaller than 0.5 ha removed.")

            with col_chart:
                with st.container(border=True, key="card_stats_chart"):
                    metric_pick = st.radio(
                        "Chart metric",
                        ["hectares", "percent"],
                        horizontal=True,
                        key="chart_metric",
                    )
                    chart = build_themed_bar_chart(filtered_stats, metric_pick, category_colors)
                    st.altair_chart(chart, width="stretch")
                    st.caption("Bar colours match the map overlay and legend chips exactly.")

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
            st.dataframe(pd.DataFrame(lc_rows), width="stretch", hide_index=True)

        # Indicative Environmental Impact Summary
        render_section_header(
            "Environmental Impact Summary (Indicative)",
            "Heuristic screening notes derived directly from the detected transition areas.",
        )
        with st.container(border=True, key="card_impact"):
            st.markdown(
                '<div class="eo-callout sand">'
                "<strong>Indicative screening only:</strong> The points below summarize spectral "
                "rule-based pixel changes at 10 m resolution. They are <strong>not</strong> "
                "field-verified ecological, hydrological, or regulatory environmental impact assessments."
                "</div>",
                unsafe_allow_html=True,
            )
            bullets = build_indicative_summary(
                stats_df, valid_ha, bounds["display_name"], before_date, after_date
            )
            items_html = "".join(
                f'<li class="eo-impact-item">{inline_md_to_html(b)}</li>' for b in bullets
            )
            st.markdown(f'<ul class="eo-impact-list">{items_html}</ul>', unsafe_allow_html=True)

    # ================= TAB 4: VALIDATION =================
    with tab_val:
        render_section_header(
            "Validation & Quality Assurance",
            "Stratified random accuracy assessment and satellite scene provenance.",
        )

        val_df = load_validation_metrics()
        samples_all = load_validation_samples()
        samples_reg = load_validation_samples(selected_region)

        n_total = len(samples_all)
        n_labelled = (
            int(samples_all["true_label"].fillna("").astype(str).str.strip().ne("").sum())
            if not samples_all.empty
            else 0
        )

        with st.container(border=True, key="card_val_status"):
            st.markdown(
                f"**Manual labelling progress:** `{n_labelled} / {n_total}` stratified random points labelled"
            )
            st.progress(n_labelled / n_total if n_total else 0.0)

            if val_df.empty:
                st.markdown(
                    '<div class="eo-callout sage">'
                    "<strong>Validation metrics are pending manual labelling.</strong> No metrics are fabricated.<br><br>"
                    "1. Open <code class='eo-mono'>data/validation_points.csv</code> (includes Google Maps satellite links).<br>"
                    "2. Visually inspect each point and fill the <code class='eo-mono'>true_label</code> column.<br>"
                    "3. Run <code class='eo-mono'>python -m pipeline.validate</code> to compute accuracy, "
                    "precision, recall, F1, Cohen's kappa, and the confusion matrix."
                    "</div>",
                    unsafe_allow_html=True,
                )

        if not val_df.empty:
            overall = val_df[val_df["region"] == "overall"].set_index("metric")["value"]
            if not overall.empty:
                render_section_header("Overall Accuracy Metrics")
                render_validation_tiles(overall)

            cm_path = OUTPUTS_DIR / "confusion_matrix_overall.csv"
            if cm_path.exists():
                with st.container(border=True, key="card_cm"):
                    st.markdown("**Confusion Matrix (rows = true label, columns = predicted label)**")
                    st.dataframe(pd.read_csv(cm_path, index_col=0), width="stretch")
                    st.markdown(
                        '<div class="eo-callout sky">'
                        "<strong>How to read this matrix:</strong> Diagonal cells show points where "
                        "the pipeline's predicted class matches the manual reference label. Off-diagonal "
                        "cells highlight confusion between similar classes (for example, bare soil vs. "
                        "built-up land or cropland vs. vegetation)."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            with st.expander("All Stored Validation Rows (`validation` table)"):
                st.dataframe(val_df, width="stretch", hide_index=True)

        render_section_header(
            f"Stratified Sample Points — {bounds['display_name']}",
            "Circle colours match each point's predicted change category.",
        )
        if not samples_reg.empty:
            with st.container(border=True, key="card_val_map"):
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
                    tl = (
                        r["true_label"]
                        if pd.notna(r["true_label"]) and str(r["true_label"]).strip()
                        else "(unlabelled)"
                    )
                    folium.CircleMarker(
                        location=[r["lat"], r["lon"]],
                        radius=5.5,
                        color="#1F2A37",
                        weight=1,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.92,
                        tooltip=f"pred: {r['predicted_label']} | true: {tl}",
                    ).add_to(vmap)
                vmap.fit_bounds(bounds["folium_bounds"])
                st_folium(vmap, width=None, height=360, returned_objects=[], key="val_map")
                st.caption("Points are generated reproducibly with seed 42 from valid AOI pixels.")

            with st.expander("View Sample Points Table"):
                st.dataframe(samples_reg, width="stretch", hide_index=True)

        render_section_header("Scene Provenance & Registration Log")
        scenes_df = load_scenes(selected_region)
        if not scenes_df.empty:
            with st.container(border=True, key="card_scenes"):
                st.dataframe(scenes_df, width="stretch", hide_index=True)

    # ================= TAB 5: ABOUT =================
    with tab_about:
        render_section_header(
            "Pipeline Methodology",
            "How offline Sentinel-2 scenes are turned into change maps and area statistics.",
        )
        with st.container(border=True, key="card_method"):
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
            render_section_header("Dataset & Method Limitations")
            with st.container(border=True, key="card_limits"):
                st.markdown(limits_path.read_text(encoding="utf-8"))

    render_footer()


if __name__ == "__main__":
    main()
