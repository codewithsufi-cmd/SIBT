"""Streamlit dashboard for Satellite Image-Based Land Transformation Detection.

Reads ONLY precomputed files under outputs/ and data/landchange.db.
Never downloads satellite imagery or runs heavy geospatial/GDAL processing.
"""

import base64
import html
import io
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import sqlalchemy
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import altair as alt
import folium
from folium.plugins import Draw
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium
from streamlit_image_comparison import image_comparison

from area_analysis import (
    FOOTBALL_FIELD_HA,
    analyze_feature,
    load_grid_and_masks,
    make_selection_csv,
)
from icons import hex_to_rgba, icon_badge, icon_svg

ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "landchange.db"
OUTPUTS_DIR = ROOT / "outputs"
STYLES_PATH = ROOT / "styles.css"

CATEGORY_META = {
    "vegetation loss": {
        "definition": "Trees or dense greenery that disappeared or dried out.",
        "from_to": "Dense vegetation → Bare or sparse cover",
        "impact": "less shade, weaker soil retention, and potential habitat loss",
    },
    "vegetation gain": {
        "definition": "Bare or sparse ground that became greener, denser vegetation.",
        "from_to": "Bare or sparse cover → Dense vegetation",
        "impact": "more green cover, cooling shade, and improved surface absorption",
    },
    "urban expansion": {
        "definition": "Land that became buildings, concrete, roofs, or paved roads.",
        "from_to": "Other land → Built-up (buildings / roads)",
        "impact": "more stormwater runoff and warmer local temperatures",
    },
    "agricultural change": {
        "definition": "Farmland, fallow soil, or sparse cover shifting between dates.",
        "from_to": "Farmland / sparse cover ↔ Bare soil",
        "impact": "seasonal harvest, tilling, or fallow-land transitions",
    },
    "water gain": {
        "definition": "Ground that became open surface water (ponds, flooded beds, lakes).",
        "from_to": "Dry land → Open surface water",
        "impact": "expanded standing water from rainfall, flooding, or restoration",
    },
    "water loss": {
        "definition": "Open water that shrank, dried up, or turned into vegetated/dry land.",
        "from_to": "Open surface water → Dry or vegetated land",
        "impact": "lower visible water storage or lake encroachment / drying",
    },
}

GLOSSARY_TERMS = [
    ("NDVI", "A satellite greenness score (-1 to +1) that separates lush plants from bare soil and buildings."),
    ("Hectare", "An area unit of 10,000 m² — roughly 1.4 standard football fields (1 field ≈ 0.714 ha)."),
    ("Accuracy", "The share of manually checked spots where our map's label matched the true ground label."),
    ("Precision", "When our map flags a change, how often that spot really changed on the ground."),
    ("Recall", "Out of all spots that truly changed on the ground, how many our map successfully caught."),
    ("Kappa", "A score measuring how much better our map agrees with reality than random guessing (0 = chance, 1 = perfect)."),
]

st.set_page_config(
    page_title="SIBT — Land Transformation Monitor",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles():
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# --- Cached data loaders ---


@st.cache_resource
def get_sql_engine() -> Engine:
    """Return a SQLAlchemy engine using st.secrets or environment variable, falling back to SQLite."""
    db_url = None
    try:
        if "DATABASE_URL" in st.secrets:
            db_url = st.secrets["DATABASE_URL"]
    except Exception:
        pass

    if not db_url:
        db_url = os.environ.get("DATABASE_URL")

    if db_url:
        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            # Test connection
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return engine
        except Exception:
            pass

    # Fallback to local SQLite
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


def query_db(sql: str, params: Tuple = ()) -> pd.DataFrame:
    engine = get_sql_engine()
    # Convert sqlite parameter placeholders (?) to SQLAlchemy style if using postgres (%s or :)
    # Actually, pandas read_sql handles basic sqlite parameters well, but for Postgres we should use text()
    # Let's inspect the engine dialect
    is_sqlite = engine.dialect.name == "sqlite"

    try:
        with engine.connect() as conn:
            if is_sqlite:
                return pd.read_sql_query(sql, conn, params=params)
            else:
                # For PostgreSQL, replace ? with %s if any parameters exist
                if params:
                    # Replace ? with %s or positional parameters
                    # A robust way with SQLAlchemy text():
                    # If params is a tuple, convert ? to :p0, :p1, etc.
                    sql_converted = sql
                    param_dict = {}
                    for i, val in enumerate(params):
                        placeholder = f":p{i}"
                        sql_converted = sql_converted.replace("?", placeholder, 1)
                        param_dict[f"p{i}"] = val
                    return pd.read_sql_query(text(sql_converted), conn, params=param_dict)
                else:
                    return pd.read_sql_query(text(sql), conn)
    except Exception as exc:
        # If Postgres fails, fallback to SQLite if not already on SQLite
        if not is_sqlite and DB_PATH.exists():
            with sqlite3.connect(DB_PATH) as fallback_conn:
                return pd.read_sql_query(sql, fallback_conn, params=params)
        return pd.DataFrame()


@st.cache_data(ttl=600)
def load_regions() -> pd.DataFrame:
    return query_db("SELECT * FROM regions ORDER BY region")


@st.cache_data
def load_bounds(region: str) -> dict:
    path = OUTPUTS_DIR / region / "bounds.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_region_masks_cached(region: str) -> Tuple[dict, Dict[str, np.ndarray]]:
    return load_grid_and_masks(OUTPUTS_DIR / region)


@st.cache_data
def load_image_data_uri(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    raw = p.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


@st.cache_data(ttl=600)
def load_scenes(region: str) -> pd.DataFrame:
    return query_db(
        "SELECT period, acquisition_date, scene_id, cloud_cover_pct, aoi_valid_pct, "
        "processing_baseline, crs FROM scenes WHERE region = ? ORDER BY period DESC",
        (region,),
    )


@st.cache_data(ttl=600)
def load_change_stats(region: str) -> pd.DataFrame:
    return query_db(
        'SELECT "class" AS category, hectares, percent FROM change_stats WHERE region = ?',
        (region,),
    )


@st.cache_data(ttl=600)
def load_validation_metrics() -> pd.DataFrame:
    return query_db("SELECT region, metric, value FROM validation ORDER BY region, metric")


@st.cache_data(ttl=600)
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
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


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


# --- Formatting helpers ---


def ha_to_fields(ha: float) -> int:
    return int(round(ha / FOOTBALL_FIELD_HA)) if ha > 0 else 0


def format_countup(value: float, decimals: int = 1) -> str:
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


def friendly_short_date(date_str: str) -> str:
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").strftime("%b %Y")
    except Exception:
        return date_str


def day_of_year_gap(before_date: str, after_date: str) -> int:
    try:
        d1 = datetime.strptime(before_date, "%Y-%m-%d").timetuple().tm_yday
        d2 = datetime.strptime(after_date, "%Y-%m-%d").timetuple().tm_yday
        diff = abs(d2 - d1)
        return min(diff, 366 - diff)
    except Exception:
        return 0


def render_section_header(title: str, subtitle: str = "", icon_name: str = "", tooltip: str = ""):
    badge = (
        icon_badge(icon_name, color="#3E8E7E", size=17, tooltip=tooltip, box_size=30)
        if icon_name
        else ""
    )
    sub_html = f'<p class="eo-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="eo-section-head eo-reveal">'
        f'<h3 class="eo-section-title">{badge}{html.escape(title)}</h3>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_hero_banner():
    st.markdown(
        """
        <div class="eo-hero">
          <div class="eo-hero-blob b1"></div>
          <div class="eo-hero-blob b2"></div>
          <div class="eo-hero-blob b3"></div>
          <svg class="eo-orbit-svg" viewBox="0 0 320 180" fill="none" aria-hidden="true">
            <ellipse class="eo-orbit-path" cx="170" cy="95" rx="135" ry="52"
                     stroke="#3E8E7E" stroke-width="1.4" transform="rotate(-14 170 95)"/>
            <ellipse class="eo-orbit-path" cx="170" cy="95" rx="95" ry="34"
                     stroke="#8EC5E6" stroke-width="1.2" transform="rotate(10 170 95)"/>
            <circle cx="290" cy="64" r="5" fill="#3E8E7E"/>
            <circle cx="290" cy="64" r="10" fill="#3E8E7E" fill-opacity="0.18"/>
          </svg>
          <div class="eo-hero-inner">
            <div class="eo-hero-eyebrow">
              <span class="eo-pulse-pin"></span>
              Earth Observation · Open Satellite Data
            </div>
            <h1 class="eo-hero-title">Satellite Land Transformation Monitor</h1>
            <p class="eo-hero-subtitle">
              See how land changed between two dates, in hectares, on a map.
            </p>
            <div class="eo-tagline-rotator" aria-label="Capabilities">
              <span>Track urban growth →</span>
              <span>Measure vegetation loss →</span>
              <span>Monitor water bodies →</span>
            </div>
            <div class="eo-pill-row">
              <span class="eo-badge"><span class="eo-badge-dot"></span>Sentinel-2</span>
              <span class="eo-badge"><span class="eo-badge-dot sky"></span>10 m resolution</span>
              <span class="eo-badge"><span class="eo-badge-dot sand"></span>Free open data</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_headline_cards(stats_df: pd.DataFrame, valid_ha: float, colors: Dict[str, str]):
    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    pct_lookup = dict(zip(stats_df["category"], stats_df["percent"]))

    total_ha = float(stats_df["hectares"].sum()) if not stats_df.empty else 0.0
    total_pct = (total_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0

    if not stats_df.empty and total_ha > 0:
        top_row = stats_df.sort_values("hectares", ascending=False).iloc[0]
        top_cat = str(top_row["category"])
        top_ha = float(top_row["hectares"])
        top_pct = float(top_row["percent"])
    else:
        top_cat, top_ha, top_pct = "No change detected", 0.0, 0.0

    top_color = colors.get(top_cat, "#3E8E7E")
    veg_loss_ha = float(lookup.get("vegetation loss", 0.0))
    veg_loss_pct = float(pct_lookup.get("vegetation loss", 0.0))
    veg_loss_color = colors.get("vegetation loss", "#d95f02")
    urban_ha = float(lookup.get("urban expansion", 0.0))
    urban_pct = float(pct_lookup.get("urban expansion", 0.0))
    urban_color = colors.get("urban expansion", "#e41a1c")

    st.markdown(
        f"""
        <div class="eo-headline-grid">
          <div class="eo-metric-card" style="--card-accent:#3E8E7E;--chip-bg:rgba(62,142,126,0.14);">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge("total_change", "#3E8E7E", 17, "Sum of all filtered land-cover transitions ≥ 0.5 ha.", 34)}
                <span class="eo-metric-label">Total area changed</span>
              </div>
              <span class="eo-pct-chip">{total_pct:.1f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(total_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {ha_to_fields(total_ha):,} football fields</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{top_color};--chip-bg:{hex_to_rgba(top_color, 0.14)};">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge(top_cat, top_color, 17, CATEGORY_META.get(top_cat, {}).get("definition", "Largest detected change category."), 34)}
                <span class="eo-metric-label">Biggest change</span>
              </div>
              <span class="eo-pct-chip">{top_pct:.1f}%</span>
            </div>
            <div class="eo-metric-value text-val">{html.escape(top_cat.title())}</div>
            <div class="eo-metric-foot">{top_ha:,.1f} ha · ≈ {ha_to_fields(top_ha):,} fields</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{veg_loss_color};--chip-bg:{hex_to_rgba(veg_loss_color, 0.14)};">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge("vegetation loss", veg_loss_color, 17, CATEGORY_META["vegetation loss"]["definition"], 34)}
                <span class="eo-metric-label">Vegetation lost</span>
              </div>
              <span class="eo-pct-chip">{veg_loss_pct:.2f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(veg_loss_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {ha_to_fields(veg_loss_ha):,} football fields cleared / dried</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{urban_color};--chip-bg:{hex_to_rgba(urban_color, 0.14)};">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge("urban expansion", urban_color, 17, CATEGORY_META["urban expansion"]["definition"], 34)}
                <span class="eo-metric-label">Urban expansion</span>
              </div>
              <span class="eo-pct-chip">{urban_pct:.2f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(urban_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {ha_to_fields(urban_ha):,} football fields newly built-up</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_key_findings(
    stats_df: pd.DataFrame, valid_ha: float, display_name: str, before_date: str, after_date: str
):
    if stats_df.empty:
        return
    total_ha = float(stats_df["hectares"].sum())
    total_pct = (total_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0
    top_row = stats_df.sort_values("hectares", ascending=False).iloc[0]
    top_cat = str(top_row["category"])
    top_ha = float(top_row["hectares"])
    top_share = (top_ha / total_ha * 100.0) if total_ha > 0 else 0.0
    top_desc = CATEGORY_META.get(top_cat, {}).get("from_to", top_cat)

    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    urban_ha = float(lookup.get("urban expansion", 0.0))
    veg_loss_ha = float(lookup.get("vegetation loss", 0.0))
    veg_gain_ha = float(lookup.get("vegetation gain", 0.0))
    water_loss_ha = float(lookup.get("water loss", 0.0))
    water_gain_ha = float(lookup.get("water gain", 0.0))

    p1 = (
        f"About <strong>{total_ha:,.1f} hectares</strong> (roughly <strong>{ha_to_fields(total_ha):,} football fields</strong>, "
        f"or <strong>{total_pct:.1f}%</strong> of the cloud-free study area) changed in "
        f"<strong>{html.escape(display_name)}</strong> between <strong>{friendly_short_date(before_date)}</strong> and "
        f"<strong>{friendly_short_date(after_date)}</strong>."
    )
    p2 = (
        f"The largest shift was <strong>{html.escape(top_cat)}</strong> "
        f"(<strong>{top_ha:,.1f} ha</strong>, {top_share:.0f}% of detected change): "
        f"{html.escape(top_desc.lower())}."
    )

    detail_parts = []
    if urban_ha > 0:
        detail_parts.append(
            f"<strong>{urban_ha:,.1f} ha</strong> (≈ {ha_to_fields(urban_ha):,} fields) became newly built-up"
        )
    if veg_loss_ha > 0 or veg_gain_ha > 0:
        detail_parts.append(
            f"vegetation shifted <strong>{veg_gain_ha - veg_loss_ha:+.1f} ha net</strong> "
            f"({veg_loss_ha:,.1f} ha lost vs {veg_gain_ha:,.1f} ha gained)"
        )
    if water_loss_ha > 0 or water_gain_ha > 0:
        detail_parts.append(
            f"visible water shifted <strong>{water_gain_ha - water_loss_ha:+.1f} ha net</strong> "
            f"({water_loss_ha:,.1f} ha lost vs {water_gain_ha:,.1f} ha gained)"
        )
    p3 = ("Meanwhile, " + "; ".join(detail_parts) + ".") if detail_parts else ""

    gap_days = day_of_year_gap(before_date, after_date)
    season_note = ""
    if gap_days >= 14:
        season_note = (
            f'<p style="font-size:0.84rem;color:var(--muted);margin-top:0.45rem;">'
            f"<em>Heads-up:</em> these two images were captured <strong>{gap_days} calendar days apart</strong> "
            f"({before_date} vs {after_date}), so dry-season greenness can amplify farmland or sparse-cover shifts."
            f"</p>"
        )

    st.markdown(
        f'<div class="eo-findings">'
        f'<div class="eo-findings-title">'
        f'{icon_badge("info", "#3E8E7E", 16, "Generated dynamically from SQLite change_stats.", 28)}'
        f"Key findings in plain English</div>"
        f"<p>{p1}</p>"
        f"<p>{p2}</p>"
        f"{f'<p>{p3}</p>' if p3 else ''}"
        f"{season_note}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_legend_cards(
    selected_categories: List[str], stats_df: pd.DataFrame, colors: Dict[str, str]
):
    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    cards = []
    for cat in selected_categories:
        meta = CATEGORY_META.get(cat, {"definition": "Detected land-cover change."})
        color = colors.get(cat, "#3E8E7E")
        ha = float(lookup.get(cat, 0.0))
        cards.append(
            f'<div class="eo-legend-card" style="--card-accent:{color};">'
            f'{icon_badge(cat, color, 17, meta["definition"], 34)}'
            f'<div style="flex:1;min-width:0;">'
            f'<div class="eo-legend-name">'
            f'<span>{html.escape(cat.title())}</span>'
            f'<span class="eo-mono" style="font-size:0.75rem;color:var(--muted);">{ha:,.1f} ha</span>'
            f"</div>"
            f'<div class="eo-legend-def">{html.escape(meta["definition"])}</div>'
            f"</div>"
            f"</div>"
        )
    st.markdown('<div class="eo-legend-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_glossary():
    items = "".join(
        f'<div class="eo-glossary-item">'
        f'<div class="eo-glossary-term">i · {html.escape(term)}</div>'
        f'<div class="eo-glossary-def">{html.escape(defn)}</div>'
        f"</div>"
        for term, defn in GLOSSARY_TERMS
    )
    st.markdown(f'<div class="eo-glossary-grid">{items}</div>', unsafe_allow_html=True)


def build_donut_chart(filtered_stats: pd.DataFrame, colors: Dict[str, str]) -> alt.Chart:
    plot_df = filtered_stats[filtered_stats["hectares"] > 0].copy()
    plot_df["label"] = plot_df["category"].str.title()
    total = float(plot_df["hectares"].sum())
    plot_df["share_pct"] = (plot_df["hectares"] / total * 100.0) if total > 0 else 0.0
    domain = plot_df["label"].tolist()
    range_colors = [colors.get(cat, "#3E8E7E") for cat in plot_df["category"].tolist()]

    arc = (
        alt.Chart(plot_df)
        .mark_arc(innerRadius=64, outerRadius=106, stroke="#FFFFFF", strokeWidth=2.5)
        .encode(
            theta=alt.Theta("hectares:Q", stack=True),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=domain, range=range_colors),
                legend=alt.Legend(
                    title=None,
                    orient="bottom",
                    columns=2,
                    labelFont="Inter, sans-serif",
                    labelFontSize=11,
                    labelColor="#1F2A37",
                    symbolSize=90,
                ),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Category"),
                alt.Tooltip("hectares:Q", title="Hectares (ha)", format=".2f"),
                alt.Tooltip("share_pct:Q", title="Share of change (%)", format=".1f"),
            ],
        )
    )
    center = (
        alt.Chart(pd.DataFrame({"text": [f"{total:,.1f} ha" if total < 100 else f"{total:,.0f} ha"]}))
        .mark_text(font="JetBrains Mono, monospace", fontSize=16, fontWeight="bold", color="#1F2A37", dy=-6)
        .encode(text="text:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame({"sub": ["changed total"]}))
        .mark_text(font="Inter, sans-serif", fontSize=11, color="#536273", dy=14)
        .encode(text="sub:N")
    )
    return (arc + center + center_sub).properties(height=310, background="transparent").configure_view(strokeOpacity=0)


def build_horizontal_bar_chart(filtered_stats: pd.DataFrame, colors: Dict[str, str], pct_col: str = "percent") -> alt.Chart:
    plot_df = filtered_stats.sort_values("hectares", ascending=False).copy()
    plot_df["label"] = plot_df["category"].str.title()
    plot_df["ha_text"] = plot_df["hectares"].map(lambda v: f"{v:,.2f} ha" if v < 10 else f"{v:,.1f} ha")
    order = plot_df["label"].tolist()
    range_colors = [colors.get(cat, "#3E8E7E") for cat in plot_df["category"].tolist()]

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopRight=7, cornerRadiusBottomRight=7, height=24)
        .encode(
            y=alt.Y(
                "label:N",
                sort=order,
                title=None,
                axis=alt.Axis(
                    labelFont="Inter, sans-serif",
                    labelFontSize=12,
                    labelColor="#1F2A37",
                    tickSize=0,
                    domain=False,
                    labelPadding=8,
                ),
            ),
            x=alt.X(
                "hectares:Q",
                title="Hectares (ha)",
                axis=alt.Axis(
                    titleFont="Inter, sans-serif",
                    titleFontSize=11,
                    titleColor="#536273",
                    labelFont="JetBrains Mono, monospace",
                    labelFontSize=11,
                    labelColor="#536273",
                    gridColor="rgba(31,42,55,0.08)",
                    domain=False,
                    tickSize=0,
                ),
            ),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=order, range=range_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Category"),
                alt.Tooltip("hectares:Q", title="Hectares (ha)", format=".2f"),
                alt.Tooltip(f"{pct_col}:Q", title="Percent (%)", format=".2f"),
            ],
        )
    )
    labels = (
        alt.Chart(plot_df)
        .mark_text(align="left", dx=6, font="JetBrains Mono, monospace", fontSize=11, fontWeight="bold", color="#1F2A37")
        .encode(y=alt.Y("label:N", sort=order), x=alt.X("hectares:Q"), text="ha_text:N")
    )
    max_ha = float(plot_df["hectares"].max()) if not plot_df.empty else 1.0
    x_pad = max(1.0, max_ha * 1.28)
    return (
        (bars + labels)
        .encode(x=alt.X("hectares:Q", scale=alt.Scale(domain=[0, x_pad]), title="Hectares (ha)"))
        .properties(height=max(230, 42 * len(plot_df)), background="transparent")
        .configure_view(strokeOpacity=0)
    )


def render_flow_table(filtered_stats: pd.DataFrame, colors: Dict[str, str]):
    rows_html = []
    for _, r in filtered_stats.sort_values("hectares", ascending=False).iterrows():
        cat = str(r["category"])
        ha = float(r["hectares"])
        pct = float(r["percent"])
        meta = CATEGORY_META.get(cat, {"from_to": cat.title(), "impact": ""})
        accent = colors.get(cat, "#3E8E7E")
        rows_html.append(
            f'<tr style="--row-accent:{accent};">'
            f'<td><div style="display:flex;align-items:center;gap:0.6rem;">'
            f'{icon_badge(cat, accent, 16, meta.get("definition", ""), 30)}'
            f'<div><strong>{html.escape(meta["from_to"])}</strong>'
            f'<div style="font-size:0.78rem;color:var(--muted);margin-top:2px;">'
            f'{html.escape(cat.title())} — {html.escape(meta["impact"])}</div></div></div></td>'
            f'<td class="num">{ha:,.1f} ha</td>'
            f'<td class="num">≈ {ha_to_fields(ha):,} fields</td>'
            f'<td class="num">{pct:.2f}%</td>'
            f"</tr>"
        )
    st.markdown(
        '<table class="eo-flow-table">'
        "<thead><tr><th>Transition (From → To)</th><th class='num'>Area</th>"
        "<th class='num'>Football fields</th><th class='num'>% of AOI</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>",
        unsafe_allow_html=True,
    )


def render_draw_results_panel(
    res: dict,
    selected_region: str,
    before_date: str,
    after_date: str,
    category_colors: Dict[str, str],
):
    """Animated results card for a user-drawn polygon/rectangle/circle."""
    if res["clipped"]:
        st.warning(
            f"Part of your shape extended outside the satellite data extent. "
            f"Clipped to the **{res['selected_area_ha']:,.2f} ha** inside the AOI "
            f"(out of {res['drawn_area_ha']:,.2f} ha drawn)."
        )
    if res["completely_outside"]:
        st.markdown(
            f'<div class="eo-callout sand"><strong>Shape is outside the study area.</strong> '
            f"{html.escape(res['summary_text'])}</div>",
            unsafe_allow_html=True,
        )
        return
    if res["too_small"]:
        st.info(
            "Your drawn shape is very small (< 0.02 ha / ~2 satellite pixels at 10 m). "
            "Draw a slightly larger area for more meaningful stats."
        )

    bd = res["breakdown"]
    nonzero = bd[bd["hectares"] > 0] if not bd.empty else bd
    top_cat = (
        str(nonzero.sort_values("hectares", ascending=False).iloc[0]["category"])
        if not nonzero.empty
        else "No change"
    )
    top_color = category_colors.get(top_cat, "#3E8E7E")

    st.markdown(
        f"""
        <div class="eo-results-grid">
          <div class="eo-metric-card" style="--card-accent:#3E8E7E;--chip-bg:rgba(62,142,126,0.14);">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge("area", "#3E8E7E", 17, "Area inside your drawn shape that overlaps the satellite grid.", 34)}
                <span class="eo-metric-label">Selected area</span>
              </div>
              <span class="eo-pct-chip">{html.escape(res['shape_kind'].title())}</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(res['selected_area_ha'], 2)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {res['selected_football_fields']:,.1f} football fields ({res['inside_pixels']:,} pixels)</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{top_color};--chip-bg:{hex_to_rgba(top_color, 0.14)};">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge("total_change", top_color, 17, "Total changed area inside the selected shape.", 34)}
                <span class="eo-metric-label">Changed area</span>
              </div>
              <span class="eo-pct-chip">{res['changed_pct']:.1f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(res['changed_ha'], 2)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {res['changed_ha'] / FOOTBALL_FIELD_HA:,.1f} football fields changed</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{top_color};--chip-bg:{hex_to_rgba(top_color, 0.14)};">
            <div class="eo-metric-top">
              <div class="eo-metric-head-left">
                {icon_badge(top_cat if top_cat in CATEGORY_META else "info", top_color, 17, "Dominant transition inside your drawn area.", 34)}
                <span class="eo-metric-label">Top category</span>
              </div>
            </div>
            <div class="eo-metric-value text-val">{html.escape(top_cat.title())}</div>
            <div class="eo-metric-foot">{html.escape(res['shape_kind'].title())} clipped in UTM coordinates</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="eo-findings" style="margin-top:0.25rem;">'
        f'<div class="eo-findings-title">{icon_badge("info", "#3E8E7E", 16, "Computed directly from saved masks.npz pixels.", 28)}Selection summary</div>'
        f"<p>{html.escape(res['summary_text'])}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if res["changed_ha"] == 0 or nonzero.empty:
        st.markdown(
            '<div class="eo-callout sage"><strong>No change detected in this area.</strong> '
            "Try drawing over an expanding neighbourhood, construction corridor, or lake edge — "
            "or check that the matching categories are toggled on in the sidebar.</div>",
            unsafe_allow_html=True,
        )
    else:
        c_d, c_b = st.columns([1, 1.25], gap="medium")
        with c_d:
            with st.container(border=True, key="card_draw_donut"):
                st.markdown("**Change share inside selection**")
                st.altair_chart(build_donut_chart(nonzero, category_colors), width="stretch")
        with c_b:
            with st.container(border=True, key="card_draw_hbar"):
                st.markdown("**Hectares per category**")
                st.altair_chart(
                    build_horizontal_bar_chart(bd, category_colors, pct_col="percent_of_selection"),
                    width="stretch",
                )

        # Icon chip breakdown row
        chips = []
        for _, row in bd.sort_values("hectares", ascending=False).iterrows():
            cat = str(row["category"])
            ha = float(row["hectares"])
            pct = float(row["percent_of_selection"])
            color = category_colors.get(cat, "#3E8E7E")
            chips.append(
                f'<div class="eo-legend-card" style="--card-accent:{color};">'
                f'{icon_badge(cat, color, 16, CATEGORY_META.get(cat, {}).get("definition", ""), 32)}'
                f'<div style="flex:1;min-width:0;">'
                f'<div class="eo-legend-name"><span>{html.escape(cat.title())}</span>'
                f'<span class="eo-mono" style="font-size:0.75rem;color:var(--muted);">{ha:,.2f} ha</span></div>'
                f'<div class="eo-legend-def">{pct:.2f}% of your selection · ≈ {row["football_fields"]:.1f} fields</div>'
                f"</div></div>"
            )
        st.markdown('<div class="eo-legend-grid">' + "".join(chips) + "</div>", unsafe_allow_html=True)

    csv_bytes = make_selection_csv(res, selected_region, before_date, after_date)
    st.download_button(
        label="Download selection results (CSV) →",
        data=csv_bytes,
        file_name=f"{selected_region}_selection_{before_date}_to_{after_date}.csv",
        mime="text/csv",
    )


def render_validation_gauge_and_tiles(overall: pd.Series, cm_path: Path):
    acc = float(overall.get("overall_accuracy", 0.0))
    acc_pct = acc * 100.0
    n_samples = int(round(float(overall.get("n_samples", 0.0))))
    if cm_path.exists():
        cm_df = pd.read_csv(cm_path, index_col=0)
        matched = int(np.trace(cm_df.values))
        total_cm = int(cm_df.values.sum())
    else:
        total_cm = n_samples
        matched = int(round(acc * total_cm))

    st.markdown(
        f"""
        <div class="eo-gauge-wrap">
          <div class="eo-gauge" style="--eo-gauge-target:{acc_pct:.1f};">
            <div class="eo-gauge-inner">
              <div class="eo-gauge-num">{acc_pct:.1f}%</div>
              <div class="eo-gauge-sub">Accuracy</div>
            </div>
          </div>
          <div class="eo-gauge-copy">
            <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.25rem;">
              {icon_badge("validation", "#3E8E7E", 18, "Share of manually checked pixels matching the map.", 32)}
              <h4 style="margin:0;">{matched} of {total_cm} checked spots matched our map</h4>
            </div>
            <p>
              We checked <strong>{total_cm} random satellite pixels</strong> by hand against
              high-resolution reference imagery. Exact matches equal <strong>{acc_pct:.1f}%</strong> —
              honest transparency showing both reliable classes and where dry soil or seasonal crops
              confuse simple spectral thresholds.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tiles = [
        ("Precision", float(overall.get("precision_macro", 0.0)), "#2D6F63", "When our map flags a change, how often that spot truly changed."),
        ("Recall", float(overall.get("recall_macro", 0.0)), "#2F7199", "Of all real changes checked on the ground, how many our map caught."),
        ("F1 Score", float(overall.get("f1_macro", 0.0)), "#8EC5E6", "Balanced average combining precision and recall into one score."),
        ("Kappa", float(overall.get("cohen_kappa", 0.0)), "#E9B872", "Agreement above random guessing (0 = chance, 1 = perfect match)."),
    ]
    tiles_html = []
    for label, val, accent, desc in tiles:
        tiles_html.append(
            f'<div class="eo-metric-card" style="--card-accent:{accent};--chip-bg:{hex_to_rgba(accent, 0.14)};">'
            f'<div class="eo-metric-top">'
            f'<div class="eo-metric-head-left">'
            f'{icon_badge("validation", accent, 15, desc, 28)}'
            f'<span class="eo-metric-label">{html.escape(label)}</span>'
            f"</div>"
            f'<span class="eo-pct-chip">{val * 100:.1f}%</span>'
            f"</div>"
            f'<div class="eo-metric-value">{val:.3f}</div>'
            f'<div class="eo-metric-foot">{html.escape(desc)}</div>'
            f"</div>"
        )
    st.markdown('<div class="eo-val-tiles">' + "".join(tiles_html) + "</div>", unsafe_allow_html=True)


def render_footer():
    st.markdown(
        """
        <div class="eo-footer">
          <div><span class="eo-footer-brand">SIBT</span> · Satellite Image-Based Land Transformation Detection</div>
          <div class="eo-footer-mono">Data source: Sentinel-2 L2A via Microsoft Planetary Computer · Free &amp; open data</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    inject_styles()

    regions_df = load_regions()
    if regions_df.empty:
        render_hero_banner()
        st.error("No precomputed data found in `data/landchange.db`. Run `python -m pipeline.run_pipeline` first.")
        render_footer()
        return

    # ================= SIDEBAR =================
    st.sidebar.markdown(
        f"""
        <div class="eo-sidebar-brand">
          {icon_badge("total_change", "#3E8E7E", 17, "Precomputed Sentinel-2 dashboard", 34)}
          <div>
            <div class="eo-sidebar-title">SIBT Monitor</div>
            <div class="eo-sidebar-sub">Earth Observation Lab</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f'<div class="eo-sidebar-heading">{icon_svg("pin", "#2D6F63", 14)} 1 · Region &amp; Dates</div>',
        unsafe_allow_html=True,
    )
    region_options = {
        row["region"]: f"{row['display_name']} ({row['region']})"
        for _, row in regions_df.iterrows()
    }
    selected_region = st.sidebar.selectbox(
        "Region",
        options=list(region_options.keys()),
        format_func=lambda k: region_options[k],
    )

    # Clear drawn shapes automatically on region switch
    if "draw_reset_counter" not in st.session_state:
        st.session_state["draw_reset_counter"] = 0
    if st.session_state.get("last_draw_region") != selected_region:
        st.session_state["last_draw_region"] = selected_region
        st.session_state["draw_reset_counter"] += 1
        st.session_state["draw_active_features"] = []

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
    st.sidebar.markdown(
        f'<div class="eo-sidebar-heading">{icon_svg("total_change", "#2D6F63", 14)} 2 · Category Toggles</div>',
        unsafe_allow_html=True,
    )
    selected_categories = st.sidebar.multiselect(
        "Show change categories",
        options=all_categories,
        default=all_categories,
        help="Toggle layers on/off across the map, charts, and Analyse an area tool.",
    )

    st.sidebar.markdown(
        f'<div class="eo-sidebar-heading">{icon_svg("info", "#2D6F63", 14)} How to use</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        """
        <div class="eo-sidebar-box">
          <ol>
            <li><strong>Pick a region</strong> above to load its satellite pair.</li>
            <li><strong>Drag the slider</strong> in the hero to compare before &amp; after.</li>
            <li><strong>Open "Analyse an area"</strong> to draw a box, circle, or polygon and measure custom hectares.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reg_info = bounds.get("registration", {})
    st.sidebar.markdown(
        f'<div class="eo-sidebar-heading">{icon_svg("area", "#2D6F63", 14)} Scene &amp; Grid Info</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f"""
        <div class="eo-sidebar-box">
          <div class="eo-scene-row"><span class="eo-scene-key">CRS</span><span class="eo-scene-val">{html.escape(str(bounds['crs']))}</span></div>
          <div class="eo-scene-row"><span class="eo-scene-key">Grid</span><span class="eo-scene-val">{bounds['width']}×{bounds['height']} @ {bounds['resolution_m']} m</span></div>
          <div class="eo-scene-row"><span class="eo-scene-key">Valid AOI</span><span class="eo-scene-val">{bounds['valid_hectares']:.1f} ha ({bounds['valid_percent']:.1f}%)</span></div>
          <div class="eo-scene-row"><span class="eo-scene-key">Reg. Shift</span><span class="eo-scene-val">{reg_info.get('shift_px', 0):.3f} px</span></div>
          <div class="eo-scene-row"><span class="eo-scene-key">Corrected</span><span class="eo-scene-val">{'Yes' if reg_info.get('corrected', False) else 'No'}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats_df = load_change_stats(selected_region)
    filtered_stats = stats_df[stats_df["category"].isin(selected_categories)].copy()
    valid_ha = float(bounds.get("valid_hectares", 0.0))

    # ================= HERO + SWIPE SLIDER + HEADLINE CARDS =================
    render_hero_banner()

    with st.container(border=True, key="hero_slider_card"):
        st.markdown(
            f'<div class="eo-slider-bar">'
            f'<span class="eo-slider-region"><span class="eo-pulse-pin"></span>{html.escape(bounds["display_name"])}</span>'
            f'<span class="eo-slider-hint">↔ Drag the slider</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        before_path = OUTPUTS_DIR / selected_region / "before_rgb.png"
        after_path = OUTPUTS_DIR / selected_region / "after_rgb.png"
        if before_path.exists() and after_path.exists():
            image_comparison(
                img1=Image.open(before_path).convert("RGB"),
                img2=Image.open(after_path).convert("RGB"),
                label1=f"Before ({before_date})",
                label2=f"After ({after_date})",
                width=1020,
                starting_position=50,
                show_labels=True,
                make_responsive=True,
                in_memory=True,
            )
            st.caption(
                f"Real Sentinel-2 L2A imagery · Before ({before_date}) vs After ({after_date}) · "
                "Source: Microsoft Planetary Computer · Natural-color RGB (B04/B03/B02)"
            )
        else:
            st.warning("Preview images not found in outputs/.")

    render_headline_cards(stats_df, valid_ha, category_colors)

    with st.expander("Take the 30-second tour"):
        tc1, tc2, tc3 = st.columns(3)
        tc1.markdown("**1 · Pick a region**\n\nUse the sidebar to switch between Greater Noida West and Varthur–Whitefield, Bengaluru.")
        tc2.markdown("**2 · Drag the slider**\n\nCompare the real before and after satellite photos to spot growth and water change.")
        tc3.markdown("**3 · Analyse an area**\n\nDraw a rectangle, circle, or polygon on the map below to measure exact hectares inside it.")

    render_key_findings(stats_df, valid_ha, bounds["display_name"], before_date, after_date)

    # ================= TABS =================
    tab_draw, tab_map, tab_stats, tab_val, tab_about = st.tabs(
        ["Analyse an area", "Change Map", "Statistics", "Validation", "About & limitations"]
    )

    # --- TAB 1: DRAW-AND-ANALYSE ---
    with tab_draw:
        render_section_header(
            "Analyse your own area",
            "Draw a rectangle, circle, or polygon to count exact 10 m changed pixels inside it.",
            icon_name="draw",
            tooltip="Uses exact UTM coordinate projection (pyproj) and pixel-center point-in-polygon.",
        )

        f_bounds = bounds["folium_bounds"]
        center_lat = (f_bounds[0][0] + f_bounds[1][0]) / 2.0
        center_lon = (f_bounds[0][1] + f_bounds[1][1]) / 2.0

        toolbar_col1, toolbar_col2 = st.columns([3.2, 1])
        with toolbar_col1:
            st.markdown(
                '<div class="eo-draw-hint">'
                '<span class="eo-draw-arrow">←</span>'
                "Use the shape tools on the left of the map to draw an area (rectangle, circle, or polygon)"
                "</div>",
                unsafe_allow_html=True,
            )
        with toolbar_col2:
            if st.button("Reset selection ↺", key="btn_reset_draw"):
                st.session_state["draw_reset_counter"] += 1
                st.session_state["draw_active_features"] = []
                st.rerun()

        with st.container(border=True, key="card_draw_map"):
            dm = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri",
                name="Esri World Imagery",
                overlay=False,
                control=True,
            ).add_to(dm)

            # Toggleable Before RGB, After RGB & Change Overlay layers
            before_uri = load_image_data_uri(str(OUTPUTS_DIR / selected_region / "before_rgb.png"))
            after_uri = load_image_data_uri(str(OUTPUTS_DIR / selected_region / "after_rgb.png"))
            if before_uri:
                folium.raster_layers.ImageOverlay(
                    image=before_uri,
                    bounds=f_bounds,
                    opacity=0.92,
                    name=f"Before RGB ({before_date})",
                    overlay=True,
                    show=False,
                    control=True,
                ).add_to(dm)
            if after_uri:
                folium.raster_layers.ImageOverlay(
                    image=after_uri,
                    bounds=f_bounds,
                    opacity=0.92,
                    name=f"After RGB ({after_date})",
                    overlay=True,
                    show=True,
                    control=True,
                ).add_to(dm)

            if selected_categories:
                overlay_img, has_px = build_filtered_overlay(
                    selected_region, bounds, selected_categories
                )
                if has_px:
                    folium.raster_layers.ImageOverlay(
                        image=pil_to_data_uri(overlay_img),
                        bounds=f_bounds,
                        opacity=0.78,
                        name="Change Overlay",
                        overlay=True,
                        show=True,
                        control=True,
                    ).add_to(dm)

            folium.Rectangle(
                bounds=f_bounds,
                color="#1F2A37",
                weight=1.5,
                dash_array="5 5",
                fill=False,
                tooltip=f"{bounds['display_name']} data extent",
            ).add_to(dm)

            # Highlight previously active shape if present
            active_features = st.session_state.get("draw_active_features", [])
            grid, masks = load_region_masks_cached(selected_region)
            if active_features:
                try:
                    preview_res = analyze_feature(active_features[-1], grid, masks, selected_categories)
                    for ring in preview_res["highlight_rings"]:
                        folium.Polygon(
                            locations=ring,
                            color="#2D6F63",
                            weight=3,
                            fill=True,
                            fill_color="#3E8E7E",
                            fill_opacity=0.14,
                            tooltip="Selected area",
                        ).add_to(dm)
                except Exception:
                    pass

            Draw(
                export=False,
                position="topleft",
                draw_options={
                    "polyline": False,
                    "marker": False,
                    "circlemarker": False,
                    "rectangle": {"shapeOptions": {"color": "#2D6F63", "weight": 2.5, "fillOpacity": 0.14}},
                    "polygon": {"shapeOptions": {"color": "#2D6F63", "weight": 2.5, "fillOpacity": 0.14}},
                    "circle": {"shapeOptions": {"color": "#2D6F63", "weight": 2.5, "fillOpacity": 0.14}},
                },
                edit_options={"edit": True, "remove": True},
            ).add_to(dm)

            folium.LayerControl(collapsed=True).add_to(dm)
            dm.fit_bounds(f_bounds)

            draw_key = f"draw_map_{selected_region}_{st.session_state['draw_reset_counter']}"
            map_out = st_folium(
                dm,
                width=None,
                height=510,
                returned_objects=["last_active_drawing", "all_drawings"],
                key=draw_key,
            )
            st.caption(
                f"Toggle Before RGB ({before_date}), After RGB ({after_date}), and Change Overlay in the top-right layer menu."
            )

        # Read drawings returned by streamlit-folium
        all_drawings = (map_out or {}).get("all_drawings") or []
        last_drawing = (map_out or {}).get("last_active_drawing")
        if all_drawings:
            st.session_state["draw_active_features"] = all_drawings
            candidate_list = all_drawings
        elif last_drawing:
            st.session_state["draw_active_features"] = [last_drawing]
            candidate_list = [last_drawing]
        else:
            candidate_list = st.session_state.get("draw_active_features", [])

        if not candidate_list:
            st.markdown(
                '<div class="eo-callout sage">'
                "<strong>Ready to measure:</strong> Draw a rectangle, circle, or polygon inside the dashed "
                "study box above. Your custom hectare breakdown, charts, and CSV download will appear here instantly."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            chosen_idx = len(candidate_list) - 1
            if len(candidate_list) > 1:
                labels = [
                    f"Shape {i + 1} ({(f.get('geometry', {}).get('type', 'shape')).replace('Point', 'Circle')})"
                    for i, f in enumerate(candidate_list)
                ]
                pick_lbl = st.selectbox(
                    "Multiple shapes drawn — choose one to analyse",
                    options=list(range(len(candidate_list))),
                    index=chosen_idx,
                    format_func=lambda i: labels[i],
                    key="pick_drawn_shape",
                )
                chosen_idx = int(pick_lbl)

            try:
                res = analyze_feature(
                    candidate_list[chosen_idx], grid, masks, active_categories=selected_categories
                )
                render_draw_results_panel(res, selected_region, before_date, after_date, category_colors)
            except Exception as exc:
                st.error(f"Could not analyse the drawn shape: {exc}")

    # --- TAB 2: CHANGE MAP ---
    with tab_map:
        render_section_header(
            "Where did the land change?",
            "Coloured patches show changes of at least 0.5 ha (~70% of a football field).",
            icon_name="total_change",
            tooltip="Every category keeps the exact same colour across map, chips, cards, and charts.",
        )
        with st.container(border=True, key="card_map"):
            if selected_categories:
                render_legend_cards(selected_categories, stats_df, category_colors)
            else:
                st.markdown(
                    '<div class="eo-callout sky"><strong>No layers selected.</strong> '
                    "Pick one or more categories in the sidebar to display them on the map.</div>",
                    unsafe_allow_html=True,
                )

            f_bounds = bounds["folium_bounds"]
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
            st.caption(f"Dates: {before_date} → {after_date} · Source: Sentinel-2 L2A (Microsoft Planetary Computer)")

    # --- TAB 3: STATISTICS ---
    with tab_stats:
        render_section_header(
            "How much changed, and what did it turn into?",
            "Consistent category colours match the map overlay, legend, and charts.",
            icon_name="area",
            tooltip="1 hectare = 10,000 m² ≈ 1.4 standard football fields.",
        )

        if filtered_stats.empty:
            st.markdown(
                '<div class="eo-callout sky"><strong>Nothing selected yet.</strong> '
                "Turn on at least one category in the sidebar to view charts and flows.</div>",
                unsafe_allow_html=True,
            )
        else:
            col_donut, col_bar = st.columns([1, 1.25], gap="medium")
            with col_donut:
                with st.container(border=True, key="card_donut"):
                    st.markdown("**Share of detected change**")
                    if float(filtered_stats["hectares"].sum()) > 0:
                        st.altair_chart(build_donut_chart(filtered_stats, category_colors), width="stretch")
                    else:
                        st.info("Selected categories have 0.0 ha detected in this region.")
                    st.caption("Percentages show each category's share of the selected change total.")

            with col_bar:
                with st.container(border=True, key="card_hbar"):
                    st.markdown("**Hectares per category (sorted largest first)**")
                    st.altair_chart(build_horizontal_bar_chart(filtered_stats, category_colors), width="stretch")
                    st.caption("1 hectare = 10,000 m² ≈ 1.4 standard football fields.")

            render_section_header(
                "From → To transitions in simple words",
                "Each row reflects the exact rule-based land-cover change category.",
                icon_name="total_change",
            )
            with st.container(border=True, key="card_flow"):
                render_flow_table(filtered_stats, category_colors)

        with st.expander("Quick glossary — NDVI, hectare, accuracy, precision, recall, kappa"):
            render_glossary()

        with st.expander("Net before vs after land-cover totals (hectares)"):
            b_cls = bounds.get("before_class_ha", {})
            a_cls = bounds.get("after_class_ha", {})
            lc_rows = [
                {
                    "Land cover class": k.title(),
                    f"Before ({before_date}) ha": round(b_cls.get(k, 0.0), 2),
                    f"After ({after_date}) ha": round(a_cls.get(k, 0.0), 2),
                    "Net change (ha)": round(a_cls.get(k, 0.0) - b_cls.get(k, 0.0), 2),
                }
                for k in sorted(set(b_cls.keys()) | set(a_cls.keys()))
            ]
            st.dataframe(pd.DataFrame(lc_rows), width="stretch", hide_index=True)

        st.markdown(
            '<div class="eo-callout sand">'
            "<strong>Indicative note:</strong> These numbers come from transparent 10 m satellite thresholds. "
            "They are helpful for screening where land is changing fast, but are <strong>not</strong> "
            "field-verified ecological or legal environmental impact assessments."
            "</div>",
            unsafe_allow_html=True,
        )

    # --- TAB 4: VALIDATION ---
    with tab_val:
        render_section_header(
            "How trustworthy is our map?",
            "Honest accuracy check against manually inspected reference points.",
            icon_name="validation",
            tooltip="Computed from manual reference labels in data/validation_points.csv.",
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

        if val_df.empty:
            with st.container(border=True, key="card_val_pending"):
                st.markdown(f"**Manual labelling progress:** `{n_labelled} / {n_total}` spots checked")
                st.progress(n_labelled / n_total if n_total else 0.0)
                st.markdown(
                    '<div class="eo-callout sage">'
                    "<strong>Validation metrics pending manual labelling.</strong> No numbers are fabricated."
                    "</div>",
                    unsafe_allow_html=True,
                )
        else:
            overall = val_df[val_df["region"] == "overall"].set_index("metric")["value"]
            cm_path = OUTPUTS_DIR / "confusion_matrix_overall.csv"
            with st.container(border=True, key="card_val_gauge"):
                st.markdown(f"**Manual checks completed:** `{n_labelled} / {n_total}` stratified random spots")
                st.progress(n_labelled / n_total if n_total else 0.0)
                st.write("")
                render_validation_gauge_and_tiles(overall, cm_path)

            if cm_path.exists():
                render_section_header("Confusion matrix")
                with st.container(border=True, key="card_cm"):
                    st.dataframe(pd.read_csv(cm_path, index_col=0), width="stretch")
                    st.markdown(
                        '<div class="eo-callout sky">'
                        "<strong>How to read this:</strong> Each row is what a human saw on the ground "
                        "(<em>true label</em>), and each column is what our map predicted. Diagonal numbers "
                        "are exact matches; off-diagonal numbers show class mix-ups (e.g., dry soil vs. built-up)."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            with st.expander("See validation scores broken down by region"):
                st.dataframe(val_df, width="stretch", hide_index=True)

        with st.expander("What do accuracy, precision, recall, and kappa mean?"):
            render_glossary()

        render_section_header(f"Checked spots on the map — {bounds['display_name']}", icon_name="pin")
        if not samples_reg.empty:
            with st.container(border=True, key="card_val_map"):
                vmap = folium.Map(
                    location=[float(samples_reg["lat"].mean()), float(samples_reg["lon"].mean())],
                    zoom_start=13,
                    tiles="OpenStreetMap",
                )
                for _, r in samples_reg.iterrows():
                    color = category_colors.get(r["predicted_label"], "#555555")
                    tl = r["true_label"] if pd.notna(r["true_label"]) and str(r["true_label"]).strip() else "(unlabelled)"
                    folium.CircleMarker(
                        location=[r["lat"], r["lon"]],
                        radius=5.5,
                        color="#1F2A37",
                        weight=1,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.92,
                        tooltip=f"Map: {r['predicted_label']} | Ground: {tl}",
                    ).add_to(vmap)
                vmap.fit_bounds(bounds["folium_bounds"])
                st_folium(vmap, width=None, height=340, returned_objects=[], key="val_map")

        with st.expander("Scene provenance & registration log"):
            scenes_df = load_scenes(selected_region)
            if not scenes_df.empty:
                st.dataframe(scenes_df, width="stretch", hide_index=True)

    # --- TAB 5: ABOUT & LIMITATIONS ---
    with tab_about:
        render_section_header(
            "About this project & honest limitations",
            "How the maps are built — and what satellite pixels can and cannot tell us.",
            icon_name="info",
        )
        st.markdown(
            f'<div class="eo-callout sand">'
            f"<strong>Season-difference caveat:</strong> For <strong>{html.escape(bounds['display_name'])}</strong>, "
            f"the two images are from <strong>{before_date}</strong> and <strong>{after_date}</strong> "
            f"({day_of_year_gap(before_date, after_date)} calendar days apart). Differences in rainfall, "
            "harvest timing, or soil dryness can shift farmland or vacant plots even without permanent construction."
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.container(border=True, key="card_about_simple"):
            st.markdown(
                """
**How it works in 4 plain steps:**
1. **Fetch clean satellite images:** Two nearly cloud-free Sentinel-2 scenes (~5×5 km) from Microsoft Planetary Computer.
2. **Align the grids:** Both dates are snapped to the same 10 m grid, and OpenCV checks/fixes tiny shifts.
3. **Classify every pixel:** Transparent spectral formulas (**NDVI** plants, **MNDWI** water, **NDBI** buildings).
4. **Filter noise & measure area:** Speckles under **0.5 ha** are removed; every remaining pixel = **0.01 ha**.
                """
            )
        limits_path = ROOT / "DATASET_LIMITATIONS.md"
        if limits_path.exists():
            with st.container(border=True, key="card_limits"):
                st.markdown(limits_path.read_text(encoding="utf-8"))
        with st.expander("Plain-English glossary"):
            render_glossary()

    render_footer()


if __name__ == "__main__":
    main()
