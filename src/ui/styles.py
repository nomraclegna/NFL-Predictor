import colorsys
import math

import plotly.graph_objects as go
import streamlit as st

TOKENS = {
    "bg": "#0F1115",
    "surface": "#181B21",
    "border": "#2A2F3A",
    "text_secondary": "#9CA3AF",
    "text_primary": "#F3F4F6",
    "accent": "#F97316",
}

THEME = {
    "bg": TOKENS["bg"],
    "surface": TOKENS["surface"],
    "surface_alt": TOKENS["surface"],
    "surface_elevated": TOKENS["surface"],
    "border": TOKENS["border"],
    "border_strong": TOKENS["border"],
    "border_gold": TOKENS["border"],
    "gold": TOKENS["accent"],
    "gold_soft": TOKENS["text_primary"],
    "gold_dim": TOKENS["surface"],
    "silver": TOKENS["text_secondary"],
    "text": TOKENS["text_primary"],
    "text_muted": TOKENS["text_secondary"],
    "text_dim": TOKENS["text_secondary"],
    "positive": TOKENS["text_primary"],
    "negative": TOKENS["text_secondary"],
    "neutral": TOKENS["accent"],
    "bar_muted": TOKENS["border"],
    "grid": TOKENS["border"],
}


def _parse_hex_rgb(hex_color: str) -> tuple[int, int, int] | None:
    """Parse a 6-digit hex color string into an (R, G, B) tuple in [0, 255]."""
    if not isinstance(hex_color, str):
        return None
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return None
    try:
        return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)
    except ValueError:
        return None


def _rgb_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    """Compute Euclidean distance in RGB space between two colors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def hex_to_rgba(hex_color: str, alpha: float = 0.22) -> str:
    """Convert a hex color to an rgba(...) CSS/Plotly string."""
    rgb = _parse_hex_rgb(hex_color)
    if rgb is None:
        rgb = (245, 166, 35)
    clamped_alpha = max(0.0, min(1.0, float(alpha)))
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {clamped_alpha:.3f})"


def ensure_legible_dark_color(hex_color: str, fallback: str = "#F5A623") -> str:
    """Lift overly dark team hex colors via HLS lightness so traces/bars stay vivid on #080A0F."""
    rgb = _parse_hex_rgb(hex_color)
    if rgb is None:
        return fallback

    r, g, b = rgb
    luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    if luminance >= 0.28:
        return f"#{r:02X}{g:02X}{b:02X}"

    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    if s < 0.10:
        return THEME["silver"]

    new_l = max(l, 0.56)
    new_s = max(s, 0.68)
    nr, ng, nb = colorsys.hls_to_rgb(h, new_l, new_s)
    return f"#{int(round(nr * 255)):02X}{int(round(ng * 255)):02X}{int(round(nb * 255)):02X}"


def resolve_matchup_colors(away_info: dict, home_info: dict) -> tuple[str, str]:
    """Return two distinct, dark-theme legible official team colors for a matchup."""
    away_color = ensure_legible_dark_color(
        str(away_info.get("team_color", "")), fallback="#60A5FA"
    )
    home_color = ensure_legible_dark_color(
        str(home_info.get("team_color", "")), fallback=THEME["gold"]
    )

    rgb_away = _parse_hex_rgb(away_color) or (96, 165, 250)
    rgb_home = _parse_hex_rgb(home_color) or (245, 166, 35)

    if _rgb_distance(rgb_away, rgb_home) < 90.0:
        alt_home = ensure_legible_dark_color(
            str(home_info.get("team_color2", "")), fallback=THEME["gold"]
        )
        rgb_alt = _parse_hex_rgb(alt_home) or (245, 166, 35)
        if _rgb_distance(rgb_away, rgb_alt) >= 90.0:
            return away_color, alt_home

        alt_away = ensure_legible_dark_color(
            str(away_info.get("team_color2", "")), fallback=THEME["silver"]
        )
        rgb_alt_away = _parse_hex_rgb(alt_away) or (203, 213, 225)
        if _rgb_distance(rgb_alt_away, rgb_home) >= 90.0:
            return alt_away, home_color

        gold_rgb = _parse_hex_rgb(THEME["gold"]) or (245, 166, 35)
        if _rgb_distance(rgb_away, gold_rgb) >= 90.0:
            return away_color, THEME["gold"]
        return away_color, THEME["silver"]

    return away_color, home_color


def inject_global_styles() -> None:
    """Inject design system CSS tokens, BaseWeb control styles, header, and hero rules."""
    st.markdown(
        f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    /* Tipografía */
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace;

    /* Escala tipográfica (mínimo 12px) */
    --text-xs: 12px;
    --text-sm: 14px;
    --text-base: 16px;
    --text-lg: 20px;
    --text-xl: 32px;

    /* Paleta: fondo plano + 3 grises + texto AA + 1 acento naranja */
    --bg: {TOKENS["bg"]};
    --surface: {TOKENS["surface"]};
    --border: {TOKENS["border"]};
    --text-secondary: {TOKENS["text_secondary"]};
    --text-primary: {TOKENS["text_primary"]};
    --accent: {TOKENS["accent"]};

    /* Geometría y espaciado (múltiplos de 8) */
    --radius: 8px;
    --space-1: 8px;
    --space-2: 16px;
    --space-3: 24px;
    --space-4: 32px;
}}

/* Global Shell */
html, body, [data-testid="stAppViewContainer"] {{
    font-family: var(--font-sans) !important;
    color: var(--text-primary);
    background-color: var(--bg);
    background-image: none !important;
    overflow-x: hidden;
}}

[data-testid="stHeader"] {{
    background: var(--bg) !important;
}}

[data-testid="stSidebarCollapsedControl"],
section[data-testid="stSidebar"] {{
    display: none !important;
}}

.block-container {{
    padding-top: var(--space-2) !important;
    padding-bottom: var(--space-4) !important;
    max-width: 1360px;
}}

/* Controles BaseWeb y Streamlit */
[data-testid="stWidgetLabel"] p,
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-xs) !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}}

[data-baseweb="select"] > div {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    min-height: 40px;
    box-shadow: none !important;
}}

[data-baseweb="select"] > div:hover,
[data-baseweb="select"] > div:focus-within {{
    border-color: var(--text-secondary) !important;
    box-shadow: none !important;
}}

[data-baseweb="select"] svg {{
    color: var(--text-secondary) !important;
    fill: var(--text-secondary) !important;
}}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: none !important;
}}

[data-baseweb="menu"] li,
[role="option"] {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    color: var(--text-primary) !important;
    background-color: var(--surface) !important;
}}

[data-baseweb="menu"] li:hover,
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
    background-color: var(--border) !important;
}}

[data-baseweb="slider"] [data-testid="stThumbValue"],
[data-testid="stSliderThumbValue"] {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-xs) !important;
    color: var(--text-primary) !important;
    font-variant-numeric: tabular-nums;
}}

[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-xs) !important;
    color: var(--text-secondary) !important;
    font-variant-numeric: tabular-nums;
}}

[data-baseweb="slider"] > div > div {{
    background-color: var(--border) !important;
}}

[data-baseweb="slider"] > div > div > div {{
    background-color: var(--text-primary) !important;
}}

[data-baseweb="slider"] [role="slider"] {{
    background-color: var(--text-primary) !important;
    border: 2px solid var(--bg) !important;
    box-shadow: none !important;
}}

div[data-testid="stPopover"] > button,
button[data-testid="stBaseButton-secondary"] {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    font-weight: 500 !important;
    min-height: 40px !important;
    box-shadow: none !important;
}}

div[data-testid="stPopover"] > button:hover,
button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: var(--text-secondary) !important;
}}

/* Widgets adicionales: expander, checkbox, radio, multiselect tags */
[data-testid="stExpander"] {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: none !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    font-weight: 500 !important;
    color: var(--text-primary) !important;
}}

[data-baseweb="checkbox"] span,
[data-baseweb="checkbox"] p,
[data-baseweb="radio"] span,
[data-baseweb="radio"] p {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    color: var(--text-primary) !important;
}}

[data-baseweb="tag"] {{
    background-color: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    font-size: var(--text-xs) !important;
}}

/* Pestañas */
.stTabs [data-baseweb="tab-list"] {{
    gap: var(--space-1);
    border-bottom: 1px solid var(--border);
    margin-top: var(--space-1);
    margin-bottom: var(--space-2);
    flex-wrap: wrap;
}}

.stTabs [data-baseweb="tab"] {{
    font-family: var(--font-sans) !important;
    font-size: var(--text-sm) !important;
    font-weight: 500 !important;
    padding: var(--space-1) var(--space-2) !important;
    color: var(--text-secondary) !important;
    border-radius: var(--radius) var(--radius) 0 0 !important;
    background: transparent !important;
}}

.stTabs [data-baseweb="tab"]:hover {{
    color: var(--text-primary) !important;
    background: transparent !important;
}}

.stTabs [aria-selected="true"] {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--text-primary) !important;
    background: transparent !important;
}}

.stTabs [data-baseweb="tab-highlight"] {{
    background-color: var(--text-primary) !important;
}}

/* Cabecera */
.app-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--space-2);
    padding-bottom: var(--space-2);
    margin-bottom: var(--space-2);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
}}

.app-title {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.app-context {{
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}}

/* Estado del modelo (Popover) */
.ms-header {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-primary);
    border-bottom: 1px solid var(--border);
    padding-bottom: var(--space-1);
    margin-bottom: var(--space-1);
}}

.ms-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-1);
    margin-bottom: var(--space-2);
}}

.ms-tile {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-1);
    min-width: 0;
}}

.ms-lbl {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.ms-val {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}}

/* Hero */
.hero-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-3);
    margin-bottom: var(--space-3);
}}

.hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-2);
    padding-bottom: var(--space-2);
    margin-bottom: var(--space-2);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
    font-size: var(--text-xs);
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}}

.hero-main {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(240px, auto) minmax(0, 1fr);
    align-items: center;
    gap: var(--space-3);
}}

.hero-side {{
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
}}

.hero-side.home {{
    justify-content: flex-end;
    text-align: right;
}}

.hero-logo {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    flex-shrink: 0;
}}

.hero-logo-fallback {{
    width: 80px;
    height: 80px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--text-base);
    font-weight: 700;
    color: var(--text-secondary);
    flex-shrink: 0;
}}

.hero-team-meta {{
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 0;
}}

.hero-abbr {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.hero-name {{
    font-size: var(--text-sm);
    color: var(--text-secondary);
    line-height: 1.4;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.hero-prob {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}}

.hero-prob.is-fav {{
    color: var(--text-primary);
    font-weight: 600;
}}

.hero-center {{
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: var(--space-1);
}}

.hero-pick {{
    font-size: var(--text-xl);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.1;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
}}

.hero-spreads {{
    font-size: var(--text-base);
    font-weight: 500;
    color: var(--text-primary);
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}}

.hero-spread-muted {{
    color: var(--text-secondary);
    font-weight: 400;
}}

.hero-value-badge {{
    display: inline-flex;
    align-items: center;
    background: var(--accent);
    color: var(--bg);
    font-size: var(--text-sm);
    font-weight: 700;
    padding: var(--space-1) var(--space-2);
    border-radius: var(--radius);
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
}}

.hero-edge-neutral {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}}

.hero-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-2);
    flex-wrap: wrap;
    margin-top: var(--space-2);
    padding-top: var(--space-2);
    border-top: 1px solid var(--border);
    font-size: var(--text-xs);
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}}

@media (max-width: 900px) {{
    .hero-card {{
        padding: var(--space-2);
    }}
    .hero-main {{
        grid-template-columns: 1fr;
        gap: var(--space-2);
    }}
    .hero-side.home {{
        justify-content: flex-start;
        text-align: left;
        flex-direction: row-reverse;
    }}
    .hero-logo,
    .hero-logo-fallback {{
        width: 64px;
        height: 64px;
    }}
}}

/* Encabezados de sección */
.section-heading {{
    margin: var(--space-3) 0 var(--space-2) 0;
    padding-bottom: var(--space-1);
    border-bottom: 1px solid var(--border);
}}

.section-title {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.section-sub {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    margin-top: var(--space-1);
    line-height: 1.4;
}}

/* Tarjetas KPI */
.kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-2);
    margin-bottom: var(--space-2);
    box-sizing: border-box;
}}

.kpi-label {{
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--text-secondary);
    line-height: 1.3;
}}

.kpi-value {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    margin-top: var(--space-1);
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
}}

.kpi-value.is-accent {{
    color: var(--accent);
}}

.kpi-sub {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    margin-top: var(--space-1);
    line-height: 1.3;
    font-variant-numeric: tabular-nums;
}}

/* Separadores de jornada por día */
.slate-divider {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--space-2);
    border-bottom: 1px solid var(--border);
    padding: var(--space-1) 0;
    margin: var(--space-3) 0 var(--space-2) 0;
    flex-wrap: wrap;
}}

.slate-title {{
    font-size: var(--text-base);
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.3;
}}

.slate-meta {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}}

/* Tarjetas de partido */
.game-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0;
    margin-bottom: var(--space-2);
    box-sizing: border-box;
    overflow: hidden;
}}

.gc-inner {{
    padding: var(--space-2);
}}

.gc-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-1);
    padding-bottom: var(--space-1);
    margin-bottom: var(--space-2);
    border-bottom: 1px solid var(--border);
    font-size: var(--text-xs);
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
}}

.gc-value-badge {{
    display: inline-flex;
    align-items: center;
    background: var(--accent);
    color: var(--bg);
    font-size: var(--text-xs);
    font-weight: 700;
    padding: 0 var(--space-1);
    min-height: 24px;
    border-radius: var(--radius);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}}

.gc-matchup {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
    align-items: center;
    gap: var(--space-2);
    margin-bottom: var(--space-2);
}}

.gc-side {{
    display: flex;
    align-items: center;
    gap: var(--space-1);
    min-width: 0;
}}

.gc-side.home {{
    justify-content: flex-end;
    text-align: right;
}}

.gc-logo {{
    width: 40px;
    height: 40px;
    object-fit: contain;
    flex-shrink: 0;
}}

.gc-logo-fallback {{
    width: 40px;
    height: 40px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--text-xs);
    font-weight: 700;
    color: var(--text-secondary);
    flex-shrink: 0;
}}

.gc-team-info {{
    min-width: 0;
}}

.gc-team-abbr {{
    font-size: var(--text-base);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.gc-team-name {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.gc-prob {{
    font-size: var(--text-sm);
    font-weight: 500;
    color: var(--text-secondary);
    line-height: 1.3;
    font-variant-numeric: tabular-nums;
}}

.gc-prob.is-fav {{
    color: var(--text-primary);
    font-weight: 700;
}}

.gc-at {{
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--text-secondary);
}}

.gc-pick-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--space-1);
    padding-top: var(--space-2);
    border-top: 1px solid var(--border);
    flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
}}

.gc-spreads {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.4;
}}

.gc-muted {{
    color: var(--text-secondary);
    font-weight: 400;
}}

.gc-summary {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    line-height: 1.4;
}}

/* Desplegable de análisis estadístico */
.gc-details {{
    border-top: 1px solid var(--border);
    background: var(--bg);
}}

.gc-details-summary {{
    list-style: none;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: var(--space-1) var(--space-2);
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--text-secondary);
    user-select: none;
}}

.gc-details-summary::-webkit-details-marker {{
    display: none;
}}

.gc-details-summary:hover,
.gc-details[open] .gc-details-summary {{
    color: var(--text-primary);
}}

.gc-details[open] .gc-details-summary {{
    border-bottom: 1px solid var(--border);
}}

.gc-chevron {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.gc-details[open] .gc-chevron {{
    transform: rotate(180deg);
}}

.gc-details-body {{
    padding: var(--space-2);
}}

.detail-header-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: var(--space-1);
    padding-bottom: var(--space-1);
    border-bottom: 1px solid var(--border);
}}

.detail-ctx-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-1);
    margin-bottom: var(--space-2);
}}

.detail-ctx-chip {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-1);
    min-width: 0;
}}

.detail-ctx-lbl {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.detail-ctx-val {{
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

.detail-group-title {{
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--text-secondary);
    margin: var(--space-2) 0 var(--space-1) 0;
    padding-bottom: var(--space-1);
    border-bottom: 1px solid var(--border);
}}

.comp-row {{
    margin-bottom: var(--space-1);
}}

.comp-row-head {{
    display: grid;
    grid-template-columns: minmax(56px, auto) 1fr minmax(56px, auto);
    align-items: center;
    gap: var(--space-1);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
}}

.comp-val-left {{
    text-align: left;
    font-weight: 600;
}}

.comp-val-right {{
    text-align: right;
    font-weight: 600;
}}

.comp-lbl {{
    text-align: center;
    color: var(--text-secondary);
    font-size: var(--text-xs);
}}

.comp-bar-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: var(--space-1);
    margin-top: 4px;
}}

.comp-track-left {{
    display: flex;
    justify-content: flex-end;
    background: var(--surface);
    border: 1px solid var(--border);
    height: 8px;
    border-radius: var(--radius);
    overflow: hidden;
}}

.comp-track-right {{
    display: flex;
    justify-content: flex-start;
    background: var(--surface);
    border: 1px solid var(--border);
    height: 8px;
    border-radius: var(--radius);
    overflow: hidden;
}}

.detail-net-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-1);
    margin-top: var(--space-1);
}}

.detail-net-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-1);
    min-width: 0;
}}

.detail-net-lbl {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.detail-net-val {{
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

/* Banner del simulador */
.sim-banner {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-3);
    margin: var(--space-2) 0;
}}

.sim-matchup {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
    align-items: center;
    gap: var(--space-2);
    margin-bottom: var(--space-2);
}}

.sim-side {{
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
}}

.sim-side.home {{
    justify-content: flex-end;
    text-align: right;
}}

.sim-logo {{
    width: 64px;
    height: 64px;
    object-fit: contain;
    flex-shrink: 0;
}}

.sim-logo-fallback {{
    width: 64px;
    height: 64px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--text-base);
    font-weight: 700;
    color: var(--text-secondary);
    flex-shrink: 0;
}}

.sim-abbr {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.sim-meta {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

.sim-vs {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-secondary);
}}

.sim-prob-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--space-2);
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    padding-top: var(--space-2);
    border-top: 1px solid var(--border);
}}

.sim-prob-muted {{
    color: var(--text-secondary);
    font-weight: 500;
}}

.sim-prob-bar {{
    display: flex;
    width: 100%;
    height: 8px;
    border-radius: var(--radius);
    overflow: hidden;
    background: var(--border);
    gap: 2px;
    margin-top: var(--space-1);
}}

/* Podio de clasificación Elo */
.podium-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-2);
    margin: var(--space-2) 0;
}}

.podium-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-2);
}}

.podium-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: var(--space-1);
    margin-bottom: var(--space-2);
    border-bottom: 1px solid var(--border);
}}

.podium-rank {{
    font-size: var(--text-sm);
    font-weight: 700;
    color: var(--text-primary);
}}

.podium-div {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.podium-team {{
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin-bottom: var(--space-2);
}}

.podium-logo {{
    width: 48px;
    height: 48px;
    object-fit: contain;
    flex-shrink: 0;
}}

.podium-logo-fallback {{
    width: 48px;
    height: 48px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--text-xs);
    font-weight: 700;
    color: var(--text-secondary);
    flex-shrink: 0;
}}

.podium-abbr {{
    font-size: var(--text-lg);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.podium-name {{
    font-size: var(--text-sm);
    color: var(--text-secondary);
    line-height: 1.3;
}}

.podium-stats {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-1);
    border-top: 1px solid var(--border);
    padding-top: var(--space-2);
}}

.podium-stat-lbl {{
    font-size: var(--text-xs);
    color: var(--text-secondary);
}}

.podium-stat-val {{
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

/* Ajustes responsivos */
@media (max-width: 900px) {{
    .podium-grid,
    .detail-net-grid,
    .detail-ctx-grid,
    .gc-matchup,
    .sim-matchup {{
        grid-template-columns: 1fr;
        gap: var(--space-1);
    }}
    .gc-side.home,
    .sim-side.home {{
        justify-content: flex-start;
        text-align: left;
        flex-direction: row-reverse;
    }}
    .sim-banner {{
        padding: var(--space-2);
    }}
}}
</style>""",
        unsafe_allow_html=True,
    )


def apply_plotly_dark_theme(
    fig: go.Figure,
    title: str = "",
    height: int = 420,
) -> go.Figure:
    """Apply flat dark design-system layout, Inter typography, and hairline gridlines to Plotly."""
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(family="Inter, sans-serif", color=TOKENS["text_primary"], size=12),
        "height": height,
        "margin": dict(l=16, r=16, t=48 if title else 24, b=40),
        "hoverlabel": dict(
            bgcolor=TOKENS["surface"],
            bordercolor=TOKENS["border"],
            font_color=TOKENS["text_primary"],
        ),
        "xaxis": dict(
            gridcolor=TOKENS["border"],
            zerolinecolor=TOKENS["border"],
        ),
        "yaxis": dict(
            gridcolor=TOKENS["border"],
            zerolinecolor=TOKENS["border"],
        ),
    }
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=16, color=TOKENS["text_primary"]),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    return fig
