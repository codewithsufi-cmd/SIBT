"""Inline Lucide-style SVG icon system (stroke 1.75, rounded, lightweight).

Each icon can render bare or inside a soft rounded tinted square matching its
category color, with an optional pure-CSS tooltip (`data-tooltip`).
"""

import html
from typing import Dict

SVG_PATHS: Dict[str, str] = {
    # Urban expansion: building
    "urban expansion": (
        '<rect x="4" y="3" width="16" height="18" rx="2"/>'
        '<path d="M9 7h1m4 0h1M9 11h1m4 0h1M9 15h1m4 0h1"/>'
        '<path d="M10 21v-3h4v3"/>'
    ),
    # Vegetation loss: tree with down arrow
    "vegetation loss": (
        '<path d="M9 14H4l5-6H6l4-5 4 5h-3l5 6h-5"/>'
        '<path d="M9 14v6"/>'
        '<path d="M19 10v9m0 0-3-3m3 3 3-3"/>'
    ),
    # Vegetation gain: sprout
    "vegetation gain": (
        '<path d="M12 21V11"/>'
        '<path d="M12 11C12 6.5 8.5 4 4 4c0 4.5 3.5 7 8 7Z"/>'
        '<path d="M12 13c0-4 3-6.5 8-6.5 0 4.5-3 6.5-8 6.5Z"/>'
        '<path d="M7 21h10"/>'
    ),
    # Agricultural change: wheat
    "agricultural change": (
        '<path d="M12 21V4"/>'
        '<path d="M12 8c-2.5 0-4-1.5-4-4 2.5 0 4 1.5 4 4Z"/>'
        '<path d="M12 8c2.5 0 4-1.5 4-4-2.5 0-4 1.5-4 4Z"/>'
        '<path d="M12 13c-2.8 0-4.5-1.5-4.5-4 2.8 0 4.5 1.5 4.5 4Z"/>'
        '<path d="M12 13c2.8 0 4.5-1.5 4.5-4-2.8 0-4.5 1.5-4.5 4Z"/>'
        '<path d="M12 18c-2.5 0-4-1.5-4-4 2.5 0 4 1.5 4 4Z"/>'
        '<path d="M12 18c2.5 0 4-1.5 4-4-2.5 0-4 1.5-4 4Z"/>'
    ),
    # Water gain: droplet plus
    "water gain": (
        '<path d="M12 3s6 6.4 6 10.6a6 6 0 1 1-12 0C6 9.4 12 3 12 3Z"/>'
        '<path d="M12 11v5m-2.5-2.5h5"/>'
    ),
    # Water loss: droplet minus
    "water loss": (
        '<path d="M12 3s6 6.4 6 10.6a6 6 0 1 1-12 0C6 9.4 12 3 12 3Z"/>'
        '<path d="M9.5 13.5h5"/>'
    ),
    # Total change: layers
    "total_change": (
        '<path d="m12 3 9 5-9 5-9-5 9-5Z"/>'
        '<path d="m3 12 9 5 9-5"/>'
        '<path d="m3 16 9 5 9-5"/>'
    ),
    # Area: ruler
    "area": (
        '<rect x="3" y="8" width="18" height="8" rx="1.5"/>'
        '<path d="M7 8v3m4-3v4m4-4v3"/>'
    ),
    # Validation: shield-check
    "validation": (
        '<path d="M12 3 5 6v6c0 4.5 3 7.8 7 9 4-1.2 7-4.5 7-9V6l-7-3Z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    # Draw: pencil-ruler
    "draw": (
        '<path d="m14.5 4.5 5 5-10 10H4.5v-5l10-10Z"/>'
        '<path d="m12.5 6.5 5 5"/>'
        '<path d="m4 21 5.5-.5"/>'
    ),
    # Info circle
    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 16v-4"/>'
        '<path d="M12 8h.01"/>'
    ),
    # Region / pin
    "pin": (
        '<path d="M12 21s6-5.5 6-10a6 6 0 1 0-12 0c0 4.5 6 10 6 10Z"/>'
        '<circle cx="12" cy="11" r="2.2"/>'
    ),
}


def hex_to_rgba(hex_color: str, alpha: float = 0.14) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(62, 142, 126, {alpha:.2f})"
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def icon_svg(name: str, color: str = "#2D6F63", size: int = 18) -> str:
    """Return bare inline Lucide-style SVG markup."""
    body = SVG_PATHS.get(name, SVG_PATHS["info"])
    return (
        f'<svg class="eo-svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{html.escape(color)}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def icon_badge(
    name: str,
    color: str = "#3E8E7E",
    size: int = 18,
    tooltip: str = "",
    box_size: int = 34,
) -> str:
    """Return icon inside a soft rounded tinted square with optional CSS tooltip."""
    bg = hex_to_rgba(color, 0.14)
    border = hex_to_rgba(color, 0.28)
    tt_attr = f' data-tooltip="{html.escape(tooltip)}" tabindex="0"' if tooltip else ""
    cls = "eo-icon-badge eo-has-tooltip" if tooltip else "eo-icon-badge"
    return (
        f'<span class="{cls}" style="width:{box_size}px;height:{box_size}px;'
        f'background:{bg};border-color:{border};"{tt_attr}>'
        f"{icon_svg(name, color=color, size=size)}"
        f"</span>"
    )
