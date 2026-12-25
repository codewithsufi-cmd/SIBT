"""Streamlit dashboard for Satellite Image-Based Land Transformation Detection.

Reads ONLY precomputed files under outputs/ and data/landchange.db.
Never downloads satellite imagery or runs heavy geospatial processing.
"""

import base64
import html
import io
import json
import sqlite3
from datetime import datetime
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
STYLES_PATH = ROOT / "styles.css"

FOOTBALL_FIELD_HA = 0.714  # Standard FIFA pitch ≈ 105 m × 68 m = 0.714 ha

# Plain-English metadata (icons, definitions, and rule-based From → To wording).
# Overlay colors themselves ALWAYS come from bounds["category_colors"] so map & UI match.
CATEGORY_META = {
    "vegetation loss": {
        "icon": "🌿",
        "definition": "Trees or dense greenery that disappeared or dried out.",
        "from_to": "Dense vegetation → Bare or sparse cover",
        "impact": "less shade, weaker soil retention, and potential habitat loss",
    },
    "vegetation gain": {
        "icon": "🌳",
        "definition": "Bare or sparse ground that became greener, denser vegetation.",
        "from_to": "Bare or sparse cover → Dense vegetation",
        "impact": "more green cover, cooling shade, and improved surface absorption",
    },
    "urban expansion": {
        "icon": "🏗️",
        "definition": "Land that became buildings, concrete, roofs, or paved roads.",
        "from_to": "Other land → Built-up (buildings / roads)",
        "impact": "more stormwater runoff and warmer local temperatures",
    },
    "agricultural change": {
        "icon": "🌾",
        "definition": "Farmland, fallow soil, or sparse cover shifting between dates.",
        "from_to": "Farmland / sparse cover ↔ Bare soil",
        "impact": "seasonal harvest, tilling, or fallow-land transitions",
    },
    "water gain": {
        "icon": "💧",
        "definition": "Ground that became open surface water (ponds, flooded beds, lakes).",
        "from_to": "Dry land → Open surface water",
        "impact": "expanded standing water from rainfall, flooding, or restoration",
    },
    "water loss": {
        "icon": "🏜️",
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
    """Load and inject styles.css once per run."""
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# --- Data loaders (unchanged SQL / precomputed file logic) ---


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


# --- Plain-language UI helpers (zero hardcoded data numbers) ---


def ha_to_fields(ha: float) -> int:
    return int(round(ha / FOOTBALL_FIELD_HA)) if ha > 0 else 0


def hex_to_tint(hex_color: str, alpha: float = 0.14) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return "rgba(62, 142, 126, 0.12)"
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def format_countup(value: float, decimals: int = 1) -> str:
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


def render_section_header(title: str, subtitle: str = ""):
    sub_html = f'<p class="eo-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="eo-section-head">'
        f'<h3 class="eo-section-title">{html.escape(title)}</h3>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_hero_banner():
    st.markdown(
        """
        <div class="eo-hero">
          <div class="eo-hero-eyebrow">Earth Observation · Open Satellite Data</div>
          <h1 class="eo-hero-title">Satellite Land Transformation Monitor</h1>
          <p class="eo-hero-subtitle">
            See how land changed between two dates, in hectares, on a map.
          </p>
          <div class="eo-pill-row">
            <span class="eo-badge"><span class="eo-badge-dot"></span>Sentinel-2</span>
            <span class="eo-badge"><span class="eo-badge-dot sky"></span>10 m resolution</span>
            <span class="eo-badge"><span class="eo-badge-dot sand"></span>Free open data</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_headline_cards(stats_df: pd.DataFrame, valid_ha: float, colors: Dict[str, str]):
    """4 big headline count-up cards derived directly from SQLite change_stats."""
    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    pct_lookup = dict(zip(stats_df["category"], stats_df["percent"]))

    total_ha = float(stats_df["hectares"].sum()) if not stats_df.empty else 0.0
    total_pct = (total_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0
    total_fields = ha_to_fields(total_ha)

    if not stats_df.empty and total_ha > 0:
        top_row = stats_df.sort_values("hectares", ascending=False).iloc[0]
        top_cat = str(top_row["category"])
        top_ha = float(top_row["hectares"])
        top_pct = float(top_row["percent"])
    else:
        top_cat, top_ha, top_pct = "No change detected", 0.0, 0.0

    top_color = colors.get(top_cat, "#3E8E7E")
    top_icon = CATEGORY_META.get(top_cat, {}).get("icon", "📍")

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
              <span class="eo-metric-label">Total area changed</span>
              <span class="eo-pct-chip">{total_pct:.1f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(total_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {total_fields:,} football fields (patches ≥ 0.5 ha)</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{top_color};--chip-bg:{hex_to_tint(top_color, 0.15)};">
            <div class="eo-metric-top">
              <span class="eo-metric-label">Biggest change</span>
              <span class="eo-pct-chip">{top_pct:.1f}%</span>
            </div>
            <div class="eo-metric-value text-val">
              {top_icon} {html.escape(top_cat.title())}
            </div>
            <div class="eo-metric-foot">{top_ha:,.1f} ha · ≈ {ha_to_fields(top_ha):,} football fields</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{veg_loss_color};--chip-bg:{hex_to_tint(veg_loss_color, 0.14)};">
            <div class="eo-metric-top">
              <span class="eo-metric-label">🌿 Vegetation lost</span>
              <span class="eo-pct-chip">{veg_loss_pct:.2f}%</span>
            </div>
            <div class="eo-metric-value">
              {format_countup(veg_loss_ha, 1)}<span class="eo-metric-unit">ha</span>
            </div>
            <div class="eo-metric-foot">≈ {ha_to_fields(veg_loss_ha):,} football fields cleared / dried</div>
          </div>

          <div class="eo-metric-card" style="--card-accent:{urban_color};--chip-bg:{hex_to_tint(urban_color, 0.14)};">
            <div class="eo-metric-top">
              <span class="eo-metric-label">🏗️ Urban expansion</span>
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
    stats_df: pd.DataFrame,
    valid_ha: float,
    display_name: str,
    before_date: str,
    after_date: str,
):
    """Generate plain-English key findings directly from real DB rows."""
    if stats_df.empty:
        return

    total_ha = float(stats_df["hectares"].sum())
    total_pct = (total_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0
    total_fields = ha_to_fields(total_ha)
    before_lbl = friendly_short_date(before_date)
    after_lbl = friendly_short_date(after_date)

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
        f"About <strong>{total_ha:,.1f} hectares</strong> (roughly <strong>{total_fields:,} football fields</strong>, "
        f"or <strong>{total_pct:.1f}%</strong> of the cloud-free study area) changed in "
        f"<strong>{html.escape(display_name)}</strong> between <strong>{before_lbl}</strong> and "
        f"<strong>{after_lbl}</strong>."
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
        net_veg = veg_gain_ha - veg_loss_ha
        detail_parts.append(
            f"vegetation changed by <strong>{net_veg:+.1f} ha net</strong> "
            f"({veg_loss_ha:,.1f} ha lost vs {veg_gain_ha:,.1f} ha gained)"
        )
    if water_loss_ha > 0 or water_gain_ha > 0:
        net_water = water_gain_ha - water_loss_ha
        detail_parts.append(
            f"visible water shifted <strong>{net_water:+.1f} ha net</strong> "
            f"({water_loss_ha:,.1f} ha lost vs {water_gain_ha:,.1f} ha gained)"
        )
    p3 = ("Meanwhile, " + "; ".join(detail_parts) + ".") if detail_parts else ""

    gap_days = day_of_year_gap(before_date, after_date)
    season_note = ""
    if gap_days >= 14:
        season_note = (
            f'<p style="font-size:0.84rem;color:var(--muted);margin-top:0.45rem;">'
            f"📅 <em>Heads-up:</em> these two images were captured <strong>{gap_days} days apart in the calendar year</strong> "
            f"({before_date} vs {after_date}), so dry-season greenness can amplify farmland or sparse-cover shifts."
            f"</p>"
        )

    st.markdown(
        f'<div class="eo-findings">'
        f'<div class="eo-findings-title">✨ Key findings in plain English</div>'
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
    """Legend cards with icon, exact swatch, one-line plain definition & hectares."""
    lookup = dict(zip(stats_df["category"], stats_df["hectares"]))
    cards = []
    for cat in selected_categories:
        meta = CATEGORY_META.get(cat, {"icon": "📍", "definition": "Detected land-cover change."})
        color = colors.get(cat, "#3E8E7E")
        ha = float(lookup.get(cat, 0.0))
        cards.append(
            f'<div class="eo-legend-card">'
            f'<span class="eo-legend-swatch" style="background:{color};"></span>'
            f'<div style="flex:1;min-width:0;">'
            f'<div class="eo-legend-name">'
            f'<span>{meta["icon"]} {html.escape(cat.title())}</span>'
            f'<span class="eo-mono" style="font-size:0.75rem;color:var(--muted);">{ha:,.1f} ha</span>'
            f'</div>'
            f'<div class="eo-legend-def">{html.escape(meta["definition"])}</div>'
            f'</div>'
            f'</div>'
        )
    st.markdown('<div class="eo-legend-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_glossary():
    items = "".join(
        f'<div class="eo-glossary-item">'
        f'<div class="eo-glossary-term">i · {html.escape(term)}</div>'
        f'<div class="eo-glossary-def">{html.escape(defn)}</div>'
        f'</div>'
        for term, defn in GLOSSARY_TERMS
    )
    st.markdown(f'<div class="eo-glossary-grid">{items}</div>', unsafe_allow_html=True)


def build_donut_chart(filtered_stats: pd.DataFrame, colors: Dict[str, str]) -> alt.Chart:
    """Donut chart of share of total selected change (exact overlay colors)."""
    plot_df = filtered_stats[filtered_stats["hectares"] > 0].copy()
    plot_df["label"] = plot_df["category"].str.title()
    total = float(plot_df["hectares"].sum())
    plot_df["share_pct"] = (plot_df["hectares"] / total * 100.0) if total > 0 else 0.0
    domain = plot_df["label"].tolist()
    range_colors = [colors.get(cat, "#3E8E7E") for cat in plot_df["category"].tolist()]

    arc = (
        alt.Chart(plot_df)
        .mark_arc(innerRadius=68, outerRadius=112, stroke="#FFFFFF", strokeWidth=2.5)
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
        alt.Chart(pd.DataFrame({"text": [f"{total:,.0f} ha"], "sub": ["selected change"]}))
        .mark_text(font="JetBrains Mono, monospace", fontSize=18, fontWeight="bold", color="#1F2A37", dy=-6)
        .encode(text="text:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame({"sub": ["changed total"]}))
        .mark_text(font="Inter, sans-serif", fontSize=11, color="#536273", dy=14)
        .encode(text="sub:N")
    )

    return (arc + center + center_sub).properties(height=320, background="transparent").configure_view(strokeOpacity=0)


def build_horizontal_bar_chart(filtered_stats: pd.DataFrame, colors: Dict[str, str]) -> alt.Chart:
    """Sorted horizontal bar chart of hectares per category with direct labels."""
    plot_df = filtered_stats.sort_values("hectares", ascending=False).copy()
    plot_df["label"] = plot_df["category"].str.title()
    plot_df["ha_text"] = plot_df["hectares"].map(lambda v: f"{v:,.1f} ha")
    order = plot_df["label"].tolist()
    range_colors = [colors.get(cat, "#3E8E7E") for cat in plot_df["category"].tolist()]

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopRight=7, cornerRadiusBottomRight=7, height=26)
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
                alt.Tooltip("percent:Q", title="Share of valid AOI (%)", format=".2f"),
            ],
        )
    )

    labels = (
        alt.Chart(plot_df)
        .mark_text(
            align="left",
            dx=6,
            font="JetBrains Mono, monospace",
            fontSize=11,
            fontWeight="bold",
            color="#1F2A37",
        )
        .encode(
            y=alt.Y("label:N", sort=order),
            x=alt.X("hectares:Q"),
            text="ha_text:N",
        )
    )

    max_ha = float(plot_df["hectares"].max()) if not plot_df.empty else 1.0
    x_pad = max(10.0, max_ha * 1.24)
    return (
        (bars + labels)
        .encode(x=alt.X("hectares:Q", scale=alt.Scale(domain=[0, x_pad]), title="Hectares (ha)"))
        .properties(height=max(240, 44 * len(plot_df)), background="transparent")
        .configure_view(strokeOpacity=0)
    )


def render_flow_table(filtered_stats: pd.DataFrame, colors: Dict[str, str]):
    """Simple-words 'From → To' table matching pipeline transition rules."""
    rows_html = []
    for _, r in filtered_stats.sort_values("hectares", ascending=False).iterrows():
        cat = str(r["category"])
        ha = float(r["hectares"])
        pct = float(r["percent"])
        meta = CATEGORY_META.get(cat, {"icon": "📍", "from_to": cat.title(), "impact": ""})
        accent = colors.get(cat, "#3E8E7E")
        rows_html.append(
            f'<tr style="--row-accent:{accent};">'
            f'<td><strong>{meta["icon"]} {html.escape(meta["from_to"])}</strong>'
            f'<div style="font-size:0.78rem;color:var(--muted);margin-top:2px;">{html.escape(cat.title())} — {html.escape(meta["impact"])}</div></td>'
            f'<td class="num">{ha:,.1f} ha</td>'
            f'<td class="num">≈ {ha_to_fields(ha):,} fields</td>'
            f'<td class="num">{pct:.2f}%</td>'
            f'</tr>'
        )
    st.markdown(
        '<table class="eo-flow-table">'
        "<thead><tr><th>Transition (From → To)</th><th class='num'>Area</th>"
        "<th class='num'>Football fields</th><th class='num'>% of AOI</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>",
        unsafe_allow_html=True,
    )


def render_validation_gauge_and_tiles(overall: pd.Series, cm_path: Path):
    """Big circular accuracy gauge + plain-English verdict + 4 metric tiles."""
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
            <h4>{matched} of {total_cm} checked spots matched our map</h4>
            <p>
              We checked <strong>{total_cm} random satellite pixels</strong> by hand against
              high-resolution reference imagery. Exact matches across all classes equal
              <strong>{acc_pct:.1f}%</strong> — honest transparency showing both strengths
              (like water &amp; built-up detection) and where seasonal soil or crops confuse
              simple thresholds.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tiles = [
        (
            "Precision",
            float(overall.get("precision_macro", 0.0)),
            "#2D6F63",
            "When our map flags a change, how often that spot truly changed.",
        ),
        (
            "Recall",
            float(overall.get("recall_macro", 0.0)),
            "#2F7199",
            "Of all real changes checked on the ground, how many our map caught.",
        ),
        (
            "F1 Score",
            float(overall.get("f1_macro", 0.0)),
            "#8EC5E6",
            "Balanced average combining precision and recall into one score.",
        ),
        (
            "Kappa",
            float(overall.get("cohen_kappa", 0.0)),
            "#E9B872",
            "Agreement above random guessing (0 = chance, 1 = perfect match).",
        ),
    ]
    tiles_html = []
    for label, val, accent, desc in tiles:
        tiles_html.append(
            f'<div class="eo-metric-card" style="--card-accent:{accent};--chip-bg:{hex_to_tint(accent, 0.14)};">'
            f'<div class="eo-metric-top">'
            f'<span class="eo-metric-label">{html.escape(label)}</span>'
            f'<span class="eo-pct-chip">{val * 100:.1f}%</span>'
            f'</div>'
            f'<div class="eo-metric-value">{val:.3f}</div>'
            f'<div class="eo-metric-foot">{html.escape(desc)}</div>'
            f'</div>'
        )
    st.markdown('<div class="eo-val-tiles">' + "".join(tiles_html) + "</div>", unsafe_allow_html=True)


def render_footer():
    st.markdown(
        """
        <div class="eo-footer">
          <div>
            <span class="eo-footer-brand">SIBT</span> · Satellite Image-Based Land Transformation Detection
          </div>
          <div class="eo-footer-mono">
            Data source: Sentinel-2 L2A via Microsoft Planetary Computer · Free &amp; open data
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    inject_styles()

    regions_df = load_regions()
    if regions_df.empty:
        render_hero_banner()
        st.error(
            "No precomputed data found in `data/landchange.db`. "
            "Run `python -m pipeline.run_pipeline` offline first."
        )
        render_footer()
        return

    # ================= SIDEBAR (always visible, expanded by default) =================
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

    st.sidebar.markdown('<div class="eo-sidebar-heading">1 · Region &amp; Dates</div>', unsafe_allow_html=True)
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
    st.sidebar.markdown('<div class="eo-sidebar-heading">2 · Category Toggles</div>', unsafe_allow_html=True)
    selected_categories = st.sidebar.multiselect(
        "Show change categories",
        options=all_categories,
        default=all_categories,
        help="Toggle layers on or off across the map, legend, charts, and flow table.",
    )

    st.sidebar.markdown('<div class="eo-sidebar-heading">How to use</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        """
        <div class="eo-sidebar-box">
          <ol>
            <li><strong>Pick a region</strong> above to load its satellite pair.</li>
            <li><strong>Drag the slider</strong> in the hero to compare before &amp; after.</li>
            <li><strong>Toggle categories</strong> to filter the map and charts.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reg_info = bounds.get("registration", {})
    st.sidebar.markdown('<div class="eo-sidebar-heading">Scene &amp; Grid Info</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        f"""
        <div class="eo-sidebar-box">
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

    # Precompute slices from real SQLite stats
    stats_df = load_change_stats(selected_region)
    filtered_stats = stats_df[stats_df["category"].isin(selected_categories)].copy()
    valid_ha = float(bounds.get("valid_hectares", 0.0))

    # ================= FIRST IMPRESSION HERO =================
    render_hero_banner()

    # REAL before/after swipe comparison directly under hero title (with 1.5s scan beam)
    with st.container(border=True, key="hero_slider_card"):
        st.markdown(
            f'<div class="eo-slider-bar">'
            f'<span class="eo-slider-region">📍 {html.escape(bounds["display_name"])}</span>'
            f'<span class="eo-slider-hint">↔ Drag the slider</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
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
                width=1020,
                starting_position=50,
                show_labels=True,
                make_responsive=True,
                in_memory=True,
            )
            st.caption(
                f"Real Sentinel-2 L2A imagery · Before ({before_date}) vs After ({after_date}) · "
                f"Source: Microsoft Planetary Computer · Natural-color RGB (B04/B03/B02)"
            )
        else:
            st.warning("Preview images for this region were not found in outputs/.")

    # 4 big headline count-up cards from SQLite DB
    render_headline_cards(stats_df, valid_ha, category_colors)

    # 30-second tour + Plain-English Key Findings
    with st.expander("🧭 Take the 30-second tour"):
        tc1, tc2, tc3 = st.columns(3)
        tc1.markdown("**1 · Pick a region**\n\nUse the sidebar to switch between Greater Noida West and Varthur–Whitefield, Bengaluru.")
        tc2.markdown("**2 · Drag the slider**\n\nSlide the divider on the satellite photo above to spot new buildings, roads, and shrinking lakes.")
        tc3.markdown("**3 · Toggle categories**\n\nTurn change layers on or off in the sidebar to inspect each type on the **Change Map** and **Statistics** tabs.")

    render_key_findings(stats_df, valid_ha, bounds["display_name"], before_date, after_date)

    # ================= PILL TABS =================
    tab_map, tab_stats, tab_val, tab_about = st.tabs(
        ["Change Map", "Statistics", "Validation", "About & limitations"]
    )

    # --- TAB 1: CHANGE MAP ---
    with tab_map:
        render_section_header(
            "Where did the land change?",
            "Coloured patches show changes of at least 0.5 ha (~70% of a football field).",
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
            st.caption(
                f"Dates: {before_date} → {after_date} · Source: Sentinel-2 L2A (Microsoft Planetary Computer) · "
                "Switch between street map and satellite tiles using the top-right layer button."
            )

    # --- TAB 2: STATISTICS ---
    with tab_stats:
        render_section_header(
            "How much changed, and what did it turn into?",
            "Consistent category colours match the map overlay, legend, and charts.",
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
                        st.altair_chart(
                            build_donut_chart(filtered_stats, category_colors),
                            width="stretch",
                        )
                    else:
                        st.info("Selected categories have 0.0 ha detected in this region.")
                    st.caption("Percentages show each category's share of the selected change total.")

            with col_bar:
                with st.container(border=True, key="card_hbar"):
                    st.markdown("**Hectares per category (sorted largest first)**")
                    st.altair_chart(
                        build_horizontal_bar_chart(filtered_stats, category_colors),
                        width="stretch",
                    )
                    st.caption("1 hectare = 10,000 m² ≈ 1.4 standard football fields.")

            render_section_header(
                "From → To transitions in simple words",
                "Each row reflects the exact rule-based land-cover change category.",
            )
            with st.container(border=True, key="card_flow"):
                render_flow_table(filtered_stats, category_colors)

        with st.expander("ℹ️ Quick glossary — NDVI, hectare, accuracy, precision, recall, kappa"):
            render_glossary()

        with st.expander("📊 Net before vs after land-cover totals (hectares)"):
            b_cls = bounds.get("before_class_ha", {})
            a_cls = bounds.get("after_class_ha", {})
            lc_rows = []
            for k in sorted(set(b_cls.keys()) | set(a_cls.keys())):
                bh = b_cls.get(k, 0.0)
                ah = a_cls.get(k, 0.0)
                lc_rows.append(
                    {
                        "Land cover class": k.title(),
                        f"Before ({before_date}) ha": round(bh, 2),
                        f"After ({after_date}) ha": round(ah, 2),
                        "Net change (ha)": round(ah - bh, 2),
                    }
                )
            st.dataframe(pd.DataFrame(lc_rows), width="stretch", hide_index=True)

        st.markdown(
            '<div class="eo-callout sand">'
            "<strong>Indicative note:</strong> These numbers come from transparent 10 m satellite thresholds. "
            "They are helpful for screening where land is changing fast, but are <strong>not</strong> "
            "field-verified ecological or legal environmental impact assessments."
            "</div>",
            unsafe_allow_html=True,
        )

    # --- TAB 3: VALIDATION ---
    with tab_val:
        render_section_header(
            "How trustworthy is our map?",
            "Honest accuracy check against manually inspected reference points.",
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
                    "<strong>Validation metrics pending manual labelling.</strong> No numbers are fabricated. "
                    "Fill <code class='eo-mono'>true_label</code> in <code class='eo-mono'>data/validation_points.csv</code> "
                    "and run <code class='eo-mono'>python -m pipeline.validate</code>."
                    "</div>",
                    unsafe_allow_html=True,
                )
        else:
            overall = val_df[val_df["region"] == "overall"].set_index("metric")["value"]
            cm_path = OUTPUTS_DIR / "confusion_matrix_overall.csv"
            with st.container(border=True, key="card_val_gauge"):
                st.markdown(
                    f"**Manual checks completed:** `{n_labelled} / {n_total}` stratified random spots"
                )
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
                        "(<em>true label</em>), and each column is what our map predicted. Numbers on the "
                        "<strong>diagonal</strong> are exact matches; off-diagonal numbers show where "
                        "similar classes (like dry soil vs. built-up land, or crops vs. trees) got mixed up."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            with st.expander("See validation scores broken down by region"):
                st.dataframe(val_df, width="stretch", hide_index=True)

        with st.expander("ℹ️ What do accuracy, precision, recall, and kappa mean?"):
            render_glossary()

        render_section_header(
            f"Checked spots on the map — {bounds['display_name']}",
            "Each dot matches its predicted change category colour.",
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
                        tooltip=f"Map: {r['predicted_label']} | Ground: {tl}",
                    ).add_to(vmap)
                vmap.fit_bounds(bounds["folium_bounds"])
                st_folium(vmap, width=None, height=340, returned_objects=[], key="val_map")
                st.caption("Hover any circle to compare the map's label with the manual check.")

        with st.expander("Scene provenance & registration log"):
            scenes_df = load_scenes(selected_region)
            if not scenes_df.empty:
                st.dataframe(scenes_df, width="stretch", hide_index=True)

    # --- TAB 4: ABOUT & LIMITATIONS ---
    with tab_about:
        render_section_header(
            "About this project & honest limitations",
            "How the maps are built — and what satellite pixels can and cannot tell us.",
        )

        st.markdown(
            f'<div class="eo-callout sand">'
            f"<strong>Season-difference caveat:</strong> Even dry-season dates rarely fall on the exact "
            f"same day of the year. For <strong>{html.escape(bounds['display_name'])}</strong>, the two "
            f"images are from <strong>{before_date}</strong> and <strong>{after_date}</strong> "
            f"({day_of_year_gap(before_date, after_date)} calendar days apart). Differences in rainfall, "
            f"harvest timing, or soil dryness can make farmland or vacant plots shift colour even when "
            f"no permanent building was constructed."
            f"</div>",
            unsafe_allow_html=True,
        )

        with st.container(border=True, key="card_about_simple"):
            st.markdown(
                """
**How it works in 4 plain steps:**
1. **Fetch clean satellite images:** We download two nearly cloud-free Sentinel-2 scenes (~5×5 km) from Microsoft Planetary Computer.
2. **Align the grids:** Both dates are snapped to the same 10 m grid, and OpenCV checks/fixes any tiny shift between them.
3. **Classify every pixel:** Simple, transparent spectral formulas (**NDVI** for plants, **MNDWI** for water, **NDBI** for buildings) label each pixel.
4. **Filter noise & measure area:** Tiny speckles under **0.5 ha** are removed, and every remaining pixel counts as **0.01 ha**.
                """
            )

        limits_path = ROOT / "DATASET_LIMITATIONS.md"
        if limits_path.exists():
            with st.container(border=True, key="card_limits"):
                st.markdown(limits_path.read_text(encoding="utf-8"))

        with st.expander("ℹ️ Plain-English glossary"):
            render_glossary()

    render_footer()


if __name__ == "__main__":
    main()
