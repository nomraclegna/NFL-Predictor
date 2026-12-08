import pandas as pd
import streamlit as st

from build_dataset import ELO_HFA


def get_value_pick_team(row: pd.Series) -> str | None:
    """Return the team favored by the model relative to the Vegas spread."""
    if pd.isna(row.get("spread_line")) or not bool(row.get("is_value_pick", False)):
        return None
    return row["home_team"] if float(row["edge_vs_vegas"]) > 0 else row["away_team"]


def _format_fav_margin(margin: float, home: str, away: str) -> str:
    """Format a home-perspective point spread into '<TEAM> por X.X' or 'Empate'."""
    if abs(margin) < 0.05:
        return "Empate"
    fav = home if margin > 0 else away
    return f"{fav} por {abs(margin):.1f}"


def render_header(
    artifact: dict,
    target_season: int | None,
    target_week: int | None,
) -> None:
    """Render flat app header with title and active season/week context."""
    del artifact
    context_txt = (
        f"Temporada {target_season} · Semana {target_week}"
        if target_season is not None and target_week is not None
        else "Sin jornada programada"
    )
    html = (
        f'<div class="app-header">'
        f'<div class="app-title">NFL Predictor</div>'
        f'<div class="app-context">{context_txt}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_model_status_grid(artifact: dict) -> None:
    """Render structured 6-tile model telemetry grid inside the top controls popover."""
    trained = artifact["trained_through"]
    wm = artifact["metrics"][artifact["model_name"]]
    calib_method = str(artifact["calibration_method"])
    is_norm = calib_method == "normal_cdf"
    win_ll = wm["logloss_normal"] if is_norm else wm["logloss_platt"]
    calib_label = {"normal_cdf": "Normal", "platt_scaling": "Platt"}.get(
        calib_method, calib_method
    )

    tiles = [
        ("Modelo activo", str(artifact["model_name"])),
        ("Calibración", calib_label),
        ("Sigma (normal)", f"{artifact['sigma']:.2f} pts"),
        ("MAE fuera de muestra", f"{wm['mae']:.3f} pts"),
        ("Log-Loss fuera de muestra", f"{win_ll:.4f}"),
        ("Corte de entrenamiento", f"{trained['season']} · Sem. {trained['week']} ({trained['n_games']:,})"),
    ]
    tiles_html = "".join(
        f'<div class="ms-tile"><div class="ms-lbl">{lbl}</div><div class="ms-val">{val}</div></div>'
        for lbl, val in tiles
    )
    st.markdown(
        f'<div class="ms-header">Estado del modelo</div><div class="ms-grid">{tiles_html}</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "", kicker: str = "") -> None:
    """Render a flat section heading with title and optional subtitle."""
    del kicker
    sub_html = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-heading"><div class="section-title">{title}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    tone: str = "default",
) -> None:
    """Render a flat KPI card using neutral typography and optional value-pick accent."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    val_cls = "kpi-value is-accent" if tone == "accent" else "kpi-value"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{val_cls}">{value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_slate_divider(day_title: str, date_label: str, game_count: int) -> None:
    """Render a flat day-of-week slate separator for Tab 1."""
    partidos_lbl = "1 partido" if game_count == 1 else f"{game_count} partidos"
    meta_txt = f"{date_label} · {partidos_lbl}" if date_label else partidos_lbl
    st.markdown(
        f'<div class="slate-divider">'
        f'<span class="slate-title">{day_title}</span>'
        f'<span class="slate-meta">{meta_txt}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_hero_matchup(
    row: pd.Series,
    team_meta: dict[str, dict],
    is_value_hero: bool = False,
) -> None:
    """Render the flat, high-hierarchy Hero card for the featured matchup in Tab 1."""
    away = str(row["away_team"])
    home = str(row["home_team"])
    away_info = team_meta.get(away, {})
    home_info = team_meta.get(home, {})

    away_logo = away_info.get("team_logo_espn", "")
    home_logo = home_info.get("team_logo_espn", "")
    away_name = away_info.get("team_name", away)
    home_name = home_info.get("team_name", home)

    p_away = float(row["prob_away"]) * 100.0
    p_home = float(row["prob_home"]) * 100.0
    pred_diff = float(row["pred_diff"])
    pred_winner = str(row["pred_winner"])
    win_prob = p_home if pred_winner == home else p_away

    away_prob_cls = "hero-prob is-fav" if pred_winner == away else "hero-prob"
    home_prob_cls = "hero-prob is-fav" if pred_winner == home else "hero-prob"

    has_vegas = pd.notna(row.get("spread_line"))
    model_line = _format_fav_margin(pred_diff, home, away)
    vegas_line = (
        _format_fav_margin(float(row["spread_line"]), home, away)
        if has_vegas
        else "sin línea"
    )
    edge_val = (
        float(row["edge_vs_vegas"])
        if has_vegas and pd.notna(row.get("edge_vs_vegas"))
        else None
    )
    vp_team = row.get("value_pick_team")

    if is_value_hero and vp_team and has_vegas and edge_val is not None:
        edge_html = (
            f'<div class="hero-value-badge">'
            f'Valor: {vp_team} · +{abs(edge_val):.1f} pts frente a Vegas'
            f'</div>'
        )
    elif has_vegas and edge_val is not None:
        edge_html = (
            f'<div class="hero-edge-neutral">'
            f'Diferencia frente a Vegas: {abs(edge_val):.1f} pts'
            f'</div>'
        )
    else:
        edge_html = ""

    is_neutral = int(row.get("is_neutral_site", 0)) == 1
    is_playoff = int(row.get("is_playoff", 0)) == 1
    context_parts = ["Partido destacado"]
    if is_neutral:
        context_parts.append("Sede neutral")
    if is_playoff:
        context_parts.append("Postemporada")
    context_txt = " · ".join(context_parts)

    gameday = str(row["gameday"]) if pd.notna(row.get("gameday")) else "-"
    gametime = str(row["gametime"]) if pd.notna(row.get("gametime")) else ""
    venue_txt = "Sede neutral" if is_neutral else f"Sede de {home}"
    date_parts = " ".join(p for p in [gameday, gametime] if p)
    schedule_txt = f"{date_parts} · {venue_txt}"

    away_img = (
        f'<img class="hero-logo" src="{away_logo}" alt="{away}"/>'
        if away_logo
        else f'<div class="hero-logo-fallback">{away}</div>'
    )
    home_img = (
        f'<img class="hero-logo" src="{home_logo}" alt="{home}"/>'
        if home_logo
        else f'<div class="hero-logo-fallback">{home}</div>'
    )

    away_rest = float(row["away_rest"]) if pd.notna(row.get("away_rest")) else 7.0
    home_rest = float(row["home_rest"]) if pd.notna(row.get("home_rest")) else 7.0
    away_elo = float(row["away_elo_pre"])
    home_elo = float(row["home_elo_pre"])
    elo_diff = float(row["elo_diff"])
    away_epa = float(row["away_off_epa_pass"])
    home_epa = float(row["home_off_epa_pass"])

    html = (
        f'<div class="hero-card">'
        f'<div class="hero-top">'
        f'<span>{context_txt}</span>'
        f'<span>{schedule_txt}</span>'
        f'</div>'
        f'<div class="hero-main">'
        f'<div class="hero-side">'
        f'{away_img}'
        f'<div class="hero-team-meta">'
        f'<div class="hero-abbr">{away}</div>'
        f'<div class="hero-name">{away_name}</div>'
        f'<div class="{away_prob_cls}">Visitante · {p_away:.1f}%</div>'
        f'</div>'
        f'</div>'
        f'<div class="hero-center">'
        f'<div class="hero-pick">{pred_winner} · {win_prob:.1f}%</div>'
        f'<div class="hero-spreads">'
        f'<span class="hero-spread-muted">Modelo:</span> {model_line} '
        f'<span class="hero-spread-muted">· Vegas:</span> {vegas_line}'
        f'</div>'
        f'{edge_html}'
        f'</div>'
        f'<div class="hero-side home">'
        f'<div class="hero-team-meta">'
        f'<div class="hero-abbr">{home}</div>'
        f'<div class="hero-name">{home_name}</div>'
        f'<div class="{home_prob_cls}">Local · {p_home:.1f}%</div>'
        f'</div>'
        f'{home_img}'
        f'</div>'
        f'</div>'
        f'<div class="hero-meta">'
        f'<span>Elo: {away} {away_elo:.0f} · {home} {home_elo:.0f} (dif. {elo_diff:+.0f})</span>'
        f'<span>Descanso: {away} {away_rest:.0f} d · {home} {home_rest:.0f} d</span>'
        f'<span>EPA pase: {away} {away_epa:+.3f} · {home} {home_epa:+.3f}</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def _strength_pct(val: float, low: float, high: float, higher_is_better: bool = True) -> float:
    """Scale a metric into [10, 100]% bar width for comparative visual display."""
    if high <= low:
        return 50.0
    ratio = (val - low) / (high - low)
    if not higher_is_better:
        ratio = 1.0 - ratio
    clamped = max(0.0, min(1.0, ratio))
    return 10.0 + clamped * 90.0


def _render_butterfly_bar(
    label: str,
    away_val: float,
    home_val: float,
    fmt: str,
    low: float,
    high: float,
    away_color: str = "",
    home_color: str = "",
    higher_is_better: bool = True,
) -> str:
    """Render a flat horizontal split comparison bar row in neutral tones."""
    del away_color, home_color
    away_w = _strength_pct(away_val, low, high, higher_is_better=higher_is_better)
    home_w = _strength_pct(home_val, low, high, higher_is_better=higher_is_better)

    if abs(away_val - home_val) < 1e-9:
        away_better = False
        home_better = False
    elif higher_is_better:
        away_better = away_val > home_val
        home_better = home_val > away_val
    else:
        away_better = away_val < home_val
        home_better = home_val < away_val

    away_bar = "var(--text-primary)" if away_better else "var(--text-secondary)"
    home_bar = "var(--text-primary)" if home_better else "var(--text-secondary)"
    away_txt = "var(--text-primary)" if away_better else "var(--text-secondary)"
    home_txt = "var(--text-primary)" if home_better else "var(--text-secondary)"

    return (
        f'<div class="comp-row">'
        f'<div class="comp-row-head">'
        f'<span class="comp-val-left" style="color:{away_txt};">{format(away_val, fmt)}</span>'
        f'<span class="comp-lbl">{label}</span>'
        f'<span class="comp-val-right" style="color:{home_txt};">{format(home_val, fmt)}</span>'
        f'</div>'
        f'<div class="comp-bar-pair">'
        f'<div class="comp-track-left"><div style="width:{away_w:.1f}%;background:{away_bar};height:100%;"></div></div>'
        f'<div class="comp-track-right"><div style="width:{home_w:.1f}%;background:{home_bar};height:100%;"></div></div>'
        f'</div>'
        f'</div>'
    )


def _build_game_details_html(
    row: pd.Series,
    away_color: str = "",
    home_color: str = "",
) -> str:
    """Build integrated native <details> breakdown HTML fused to the bottom of each game card."""
    del away_color, home_color
    away = str(row["away_team"])
    home = str(row["home_team"])
    is_neutral = int(row.get("is_neutral_site", 0)) == 1
    hfa_pts = 0.0 if is_neutral else ELO_HFA
    away_rest = float(row["away_rest"]) if pd.notna(row.get("away_rest")) else 7.0
    home_rest = float(row["home_rest"]) if pd.notna(row.get("home_rest")) else 7.0

    header_html = (
        f'<div class="detail-header-row">'
        f'<span>{away} · Visitante</span>'
        f'<span>{home} · Local</span>'
        f'</div>'
    )
    hfa_txt = "Sede neutral (0)" if is_neutral else f"+{hfa_pts:.0f} Elo ({home})"
    ctx_html = (
        f'<div class="detail-ctx-grid">'
        f'<div class="detail-ctx-chip"><div class="detail-ctx-lbl">Elo pre-partido</div>'
        f'<div class="detail-ctx-val">{float(row["away_elo_pre"]):.0f} vs {float(row["home_elo_pre"]):.0f} ({float(row["elo_diff"]):+.0f})</div></div>'
        f'<div class="detail-ctx-chip"><div class="detail-ctx-lbl">Ventaja de localía</div>'
        f'<div class="detail-ctx-val">{hfa_txt}</div></div>'
        f'<div class="detail-ctx-chip"><div class="detail-ctx-lbl">Descanso</div>'
        f'<div class="detail-ctx-val">{away_rest:.0f} d vs {home_rest:.0f} d ({float(row["rest_diff"]):+.0f} d)</div></div>'
        f'</div>'
    )

    off_bars = "".join(
        [
            _render_butterfly_bar(
                "EPA pase of.",
                float(row["away_off_epa_pass"]),
                float(row["home_off_epa_pass"]),
                "+.3f",
                -0.30,
                0.35,
                higher_is_better=True,
            ),
            _render_butterfly_bar(
                "EPA carrera of.",
                float(row["away_off_epa_rush"]),
                float(row["home_off_epa_rush"]),
                "+.3f",
                -0.30,
                0.25,
                higher_is_better=True,
            ),
            _render_butterfly_bar(
                "Tasa de éxito of.",
                float(row["away_off_success_rate"]),
                float(row["home_off_success_rate"]),
                ".3f",
                0.32,
                0.56,
                higher_is_better=True,
            ),
        ]
    )

    def_bars = "".join(
        [
            _render_butterfly_bar(
                "EPA pase perm.",
                float(row["away_def_epa_pass_allowed"]),
                float(row["home_def_epa_pass_allowed"]),
                "+.3f",
                -0.30,
                0.35,
                higher_is_better=False,
            ),
            _render_butterfly_bar(
                "EPA carrera perm.",
                float(row["away_def_epa_rush_allowed"]),
                float(row["home_def_epa_rush_allowed"]),
                "+.3f",
                -0.30,
                0.25,
                higher_is_better=False,
            ),
            _render_butterfly_bar(
                "Pérdidas forz.",
                float(row["away_def_turnover_rate_forced"]),
                float(row["home_def_turnover_rate_forced"]),
                ".3f",
                0.00,
                0.05,
                higher_is_better=True,
            ),
        ]
    )

    net_html = (
        f'<div class="detail-net-grid">'
        f'<div class="detail-net-card"><div class="detail-net-lbl">Dif. puntos EWM (ventana 5)</div>'
        f'<div class="detail-net-val">{away} {float(row["away_team_point_diff"]):+.1f} · {home} {float(row["home_team_point_diff"]):+.1f} '
        f'<span style="color:var(--text-secondary);">(Neto {float(row["net_ewm_point_diff"]):+.1f})</span></div></div>'
        f'<div class="detail-net-card"><div class="detail-net-lbl">Cruce de pase (ataque vs. defensa)</div>'
        f'<div class="detail-net-val">{away} {float(row["matchup_pass_away"]):+.3f} · {home} {float(row["matchup_pass_home"]):+.3f}</div></div>'
        f'<div class="detail-net-card"><div class="detail-net-lbl">Cruce de carrera (ataque vs. defensa)</div>'
        f'<div class="detail-net-val">{away} {float(row["matchup_rush_away"]):+.3f} · {home} {float(row["matchup_rush_home"]):+.3f}</div></div>'
        f'<div class="detail-net-card"><div class="detail-net-lbl">Pérdidas of. y balance neto</div>'
        f'<div class="detail-net-val">Pérd. of.: {float(row["away_off_turnover_rate"]):.3f} vs {float(row["home_off_turnover_rate"]):.3f} · '
        f'<span style="color:var(--text-secondary);">Éxito neto {float(row["net_success_rate"]):+.3f}</span></div></div>'
        f'</div>'
    )

    return (
        f'<details class="gc-details">'
        f'<summary class="gc-details-summary">'
        f'<span>Análisis estadístico · {away} @ {home}</span>'
        f'<span class="gc-chevron">&#9662;</span>'
        f'</summary>'
        f'<div class="gc-details-body">'
        f'{header_html}{ctx_html}'
        f'<div class="detail-group-title">Ofensiva (EWM, ventana 5)</div>{off_bars}'
        f'<div class="detail-group-title">Defensiva (barra mayor = mejor defensa)</div>{def_bars}'
        f'<div class="detail-group-title">Rendimiento reciente y cruces directos</div>{net_html}'
        f'</div>'
        f'</details>'
    )


def render_game_card(row: pd.Series, team_meta: dict[str, dict]) -> str:
    """Build flat matchup HTML card following the design system with integrated details drawer."""
    away = str(row["away_team"])
    home = str(row["home_team"])
    away_info = team_meta.get(away, {})
    home_info = team_meta.get(home, {})

    away_logo = away_info.get("team_logo_espn", "")
    home_logo = home_info.get("team_logo_espn", "")
    away_name = away_info.get("team_name", away)
    home_name = home_info.get("team_name", home)

    prob_away_pct = float(row["prob_away"]) * 100.0
    prob_home_pct = float(row["prob_home"]) * 100.0
    pred_diff = float(row["pred_diff"])
    pred_winner = str(row["pred_winner"])

    away_prob_cls = "gc-prob is-fav" if pred_winner == away else "gc-prob"
    home_prob_cls = "gc-prob is-fav" if pred_winner == home else "gc-prob"

    is_vp = bool(row.get("is_value_pick", False))
    vp_team = row.get("value_pick_team")
    has_vegas = pd.notna(row.get("spread_line"))

    model_line = _format_fav_margin(pred_diff, home, away)
    vegas_line = (
        _format_fav_margin(float(row["spread_line"]), home, away)
        if has_vegas
        else "sin línea"
    )
    edge_val = (
        float(row["edge_vs_vegas"])
        if has_vegas and pd.notna(row.get("edge_vs_vegas"))
        else None
    )

    badge_html = ""
    if is_vp and vp_team and has_vegas and edge_val is not None:
        badge_html = (
            f'<span class="gc-value-badge">'
            f'Valor: {vp_team} (+{abs(edge_val):.1f} pts)'
            f'</span>'
        )

    is_neutral = int(row.get("is_neutral_site", 0)) == 1
    is_playoff = int(row.get("is_playoff", 0)) == 1
    gameday = str(row["gameday"]) if pd.notna(row.get("gameday")) else "-"
    gametime = str(row["gametime"]) if pd.notna(row.get("gametime")) else ""
    top_parts = [" ".join(p for p in [gameday, gametime] if p)]
    if is_neutral:
        top_parts.append("Sede neutral")
    if is_playoff:
        top_parts.append("Postemporada")
    top_left = " · ".join(top_parts)

    vs_sep = "vs." if is_neutral else "@"

    away_img = (
        f'<img class="gc-logo" src="{away_logo}" alt="{away}"/>'
        if away_logo
        else f'<div class="gc-logo-fallback">{away}</div>'
    )
    home_img = (
        f'<img class="gc-logo" src="{home_logo}" alt="{home}"/>'
        if home_logo
        else f'<div class="gc-logo-fallback">{home}</div>'
    )

    if has_vegas and not is_vp and edge_val is not None:
        summary_txt = f"Dif. {abs(edge_val):.1f} pts"
    else:
        summary_txt = f"Ganador: {pred_winner}"

    details_html = _build_game_details_html(row)

    return (
        f'<div class="game-card">'
        f'<div class="gc-inner">'
        f'<div class="gc-top"><span>{top_left}</span>{badge_html}</div>'
        f'<div class="gc-matchup">'
        f'<div class="gc-side">'
        f'{away_img}'
        f'<div class="gc-team-info">'
        f'<div class="gc-team-abbr">{away}</div>'
        f'<div class="gc-team-name">{away_name}</div>'
        f'<div class="{away_prob_cls}">{prob_away_pct:.1f}%</div>'
        f'</div>'
        f'</div>'
        f'<div class="gc-at">{vs_sep}</div>'
        f'<div class="gc-side home">'
        f'<div class="gc-team-info">'
        f'<div class="gc-team-abbr">{home}</div>'
        f'<div class="gc-team-name">{home_name}</div>'
        f'<div class="{home_prob_cls}">{prob_home_pct:.1f}%</div>'
        f'</div>'
        f'{home_img}'
        f'</div>'
        f'</div>'
        f'<div class="gc-pick-row">'
        f'<div class="gc-spreads">'
        f'<span class="gc-muted">Modelo:</span> {model_line} '
        f'<span class="gc-muted">· Vegas:</span> {vegas_line}'
        f'</div>'
        f'<div class="gc-summary">{summary_txt}</div>'
        f'</div>'
        f'</div>'
        f'{details_html}'
        f'</div>'
    )


def render_simulator_matchup_banner(
    away_team: str,
    home_team: str,
    away_info: dict,
    home_info: dict,
    away_elo: float,
    home_elo: float,
    away_rest: int,
    home_rest: int,
    p_away: float,
    p_home: float,
    is_neutral: bool,
    away_color: str = "",
    home_color: str = "",
) -> None:
    """Render flat simulator matchup banner in neutral design-system styling."""
    del away_color, home_color
    away_logo = away_info.get("team_logo_espn", "")
    home_logo = home_info.get("team_logo_espn", "")
    away_img = (
        f'<img class="sim-logo" src="{away_logo}" alt="{away_team}"/>'
        if away_logo
        else f'<div class="sim-logo-fallback">{away_team}</div>'
    )
    home_img = (
        f'<img class="sim-logo" src="{home_logo}" alt="{home_team}"/>'
        if home_logo
        else f'<div class="sim-logo-fallback">{home_team}</div>'
    )
    vs_label = "Neutral" if is_neutral else "@"

    away_bar = "var(--text-primary)" if p_away > p_home else "var(--text-secondary)"
    home_bar = "var(--text-primary)" if p_home >= p_away else "var(--text-secondary)"
    away_cls = "" if p_away > p_home else "sim-prob-muted"
    home_cls = "" if p_home >= p_away else "sim-prob-muted"

    html = (
        f'<div class="sim-banner">'
        f'<div class="sim-matchup">'
        f'<div class="sim-side">'
        f'{away_img}'
        f'<div>'
        f'<div class="sim-abbr">{away_team} · {away_info.get("team_name", away_team)}</div>'
        f'<div class="sim-meta">Visitante · Elo {away_elo:.1f} · Descanso {away_rest} d</div>'
        f'</div>'
        f'</div>'
        f'<div class="sim-vs">{vs_label}</div>'
        f'<div class="sim-side home">'
        f'<div>'
        f'<div class="sim-abbr">{home_team} · {home_info.get("team_name", home_team)}</div>'
        f'<div class="sim-meta">Local · Elo {home_elo:.1f} · Descanso {home_rest} d</div>'
        f'</div>'
        f'{home_img}'
        f'</div>'
        f'</div>'
        f'<div class="sim-prob-row">'
        f'<span class="{away_cls}">{away_team} (visitante): {p_away * 100:.1f}%</span>'
        f'<span class="{home_cls}">{home_team} (local): {p_home * 100:.1f}%</span>'
        f'</div>'
        f'<div class="sim-prob-bar">'
        f'<div style="width:{p_away * 100:.2f}%;background:{away_bar};"></div>'
        f'<div style="width:{p_home * 100:.2f}%;background:{home_bar};"></div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_podium_cards(
    top3_df: pd.DataFrame,
    team_meta: dict[str, dict],
    last_season: int,
) -> None:
    """Render flat Top 3 Elo podium cards in neutral design-system styling."""
    cards_html = []

    for _, row in top3_df.head(3).iterrows():
        rank = int(row["Rank"])
        abbr = str(row["team_abbr"])
        info = team_meta.get(abbr, {})
        logo = row.get("team_logo_espn", "") or info.get("team_logo_espn", "")
        team_name = row.get("team_name", info.get("team_name", abbr))
        logo_img = (
            f'<img class="podium-logo" src="{logo}" alt="{abbr}"/>'
            if logo
            else f'<div class="podium-logo-fallback">{abbr}</div>'
        )
        delta_elo = float(row["elo_delta_temp"])

        cards_html.append(
            f'<div class="podium-card">'
            f'<div class="podium-top">'
            f'<span class="podium-rank">#{rank}</span>'
            f'<span class="podium-div">{row["team_division"]}</span>'
            f'</div>'
            f'<div class="podium-team">'
            f'{logo_img}'
            f'<div><div class="podium-abbr">{abbr}</div><div class="podium-name">{team_name}</div></div>'
            f'</div>'
            f'<div class="podium-stats">'
            f'<div><div class="podium-stat-lbl">Elo actual</div><div class="podium-stat-val">{float(row["elo_actual"]):.1f}</div></div>'
            f'<div><div class="podium-stat-lbl">Cambio {last_season}</div><div class="podium-stat-val">{delta_elo:+.1f}</div></div>'
            f'<div><div class="podium-stat-lbl">EPA of. prom.</div><div class="podium-stat-val">{float(row["off_epa_prom"]):+.3f}</div></div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(f'<div class="podium-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)
