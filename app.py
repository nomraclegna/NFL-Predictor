import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import nflreadpy as nfl
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error

from build_dataset import (
    ELO_HFA,
    ELO_INIT,
    FEATURE_COLS,
    SEASONS,
    TEAM_METRICS,
    build_matchup_features,
    compute_elo_ratings,
    compute_latest_team_ewm,
    compute_team_game_stats,
    configure_nflreadpy,
    load_schedules,
    regress_elo_to_mean,
)
from train import (
    CALIB_START_SEASON,
    CLIP_POINTS,
    DATA_PATH,
    MODEL_PATH,
    VAL_START_SEASON,
    calibrate_oos_series,
    make_model,
)
from ui.components import (
    get_value_pick_team,
    render_game_card,
    render_header,
    render_hero_matchup,
    render_kpi_card,
    render_model_status_grid,
    render_podium_cards,
    render_section_heading,
    render_simulator_matchup_banner,
    render_slate_divider,
)
from ui.styles import (
    THEME,
    apply_plotly_dark_theme,
    ensure_legible_dark_color,
    hex_to_rgba,
    inject_global_styles,
    resolve_matchup_colors,
)

LEGACY_TEAM_ABBRS = {"LAR", "OAK", "SD", "STL"}

FEATURE_LABELS = {
    "home_elo_pre": "Elo previo (local)",
    "away_elo_pre": "Elo previo (visitante)",
    "elo_diff": "Diferencial Elo (incl. localía)",
    "home_off_epa_pass": "EPA pase ofensivo (local)",
    "home_off_epa_rush": "EPA carrera ofensivo (local)",
    "home_def_epa_pass_allowed": "EPA pase permitido def. (local)",
    "home_def_epa_rush_allowed": "EPA carrera permitido def. (local)",
    "home_off_success_rate": "Tasa de éxito ofensiva (local)",
    "home_def_success_rate_allowed": "Tasa de éxito permitida def. (local)",
    "home_off_turnover_rate": "Tasa de pérdidas ofensiva (local)",
    "home_def_turnover_rate_forced": "Tasa de pérdidas forzada def. (local)",
    "home_team_point_diff": "Dif. puntos EWM (local)",
    "away_off_epa_pass": "EPA pase ofensivo (visitante)",
    "away_off_epa_rush": "EPA carrera ofensivo (visitante)",
    "away_def_epa_pass_allowed": "EPA pase permitido def. (visitante)",
    "away_def_epa_rush_allowed": "EPA carrera permitido def. (visitante)",
    "away_off_success_rate": "Tasa de éxito ofensiva (visitante)",
    "away_def_success_rate_allowed": "Tasa de éxito permitida def. (visitante)",
    "away_off_turnover_rate": "Tasa de pérdidas ofensiva (visitante)",
    "away_def_turnover_rate_forced": "Tasa de pérdidas forzada def. (visitante)",
    "away_team_point_diff": "Dif. puntos EWM (visitante)",
    "matchup_pass_home": "Cruce pase (ataque local vs. def. vis.)",
    "matchup_pass_away": "Cruce pase (ataque vis. vs. def. local)",
    "matchup_rush_home": "Cruce carrera (ataque local vs. def. vis.)",
    "matchup_rush_away": "Cruce carrera (ataque vis. vs. def. local)",
    "net_success_rate": "Diferencial neto de tasa de éxito",
    "net_turnover_rate": "Diferencial neto de pérdidas",
    "net_ewm_point_diff": "Diferencial neto de puntos EWM",
    "rest_diff": "Diferencial días de descanso",
    "is_neutral_site": "Sede neutral",
    "is_playoff": "Partido de postemporada",
}

st.set_page_config(
    page_title="NFL Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_artifact() -> dict:
    """Load the trained model artifact from disk once per server session."""
    if not MODEL_PATH.exists():
        st.error(
            f"No se encontro el artefacto del modelo en `{MODEL_PATH}`. "
            "Ejecuta primero `uv run src/train.py`."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=3600)
def load_historical_df() -> pd.DataFrame:
    """Load the pre-game historical feature dataset."""
    if not DATA_PATH.exists():
        st.error(
            f"No se encontro el dataset en `{DATA_PATH}`. "
            "Ejecuta primero `uv run src/build_dataset.py`."
        )
        st.stop()
    df = pd.read_parquet(DATA_PATH)
    return df.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)


@st.cache_data(ttl=86400)
def load_teams_df() -> pd.DataFrame:
    """Load metadata, official colors, and ESPN logos for the 32 active NFL franchises."""
    configure_nflreadpy()
    teams = nfl.load_teams().to_pandas()
    teams = teams[~teams["team_abbr"].isin(LEGACY_TEAM_ABBRS)].copy()
    teams = (
        teams.drop_duplicates(subset=["team_abbr"])
        .sort_values("team_abbr")
        .reset_index(drop=True)
    )
    teams["team_color"] = teams["team_color"].fillna("#3B82F6")
    teams["team_color2"] = teams["team_color2"].fillna("#64748B")
    teams["team_logo_espn"] = teams["team_logo_espn"].fillna("")
    return teams


@st.cache_data(ttl=3600)
def load_live_state() -> dict:
    """Load schedules, up-to-date Elo ratings, weekly Elo trajectory, and latest EWM metrics."""
    configure_nflreadpy()
    schedules = load_schedules(SEASONS)
    completed = schedules.dropna(subset=["home_score", "away_score"]).copy()
    upcoming = schedules[
        schedules["home_score"].isna() | schedules["away_score"].isna()
    ].copy()

    elo_df, elo_dict, last_elo_season = compute_elo_ratings(completed)

    latest_season = int(completed["season"].max())
    pbp_seasons = sorted({s for s in [latest_season - 1, latest_season] if s in SEASONS})
    pbp_recent = nfl.load_pbp(pbp_seasons).to_pandas()
    completed_recent = completed[completed["season"].isin(pbp_seasons)].copy()
    team_games = compute_team_game_stats(completed_recent, pbp_recent)
    latest_ewm = compute_latest_team_ewm(team_games, span=5)

    merged_elo = completed[["game_id", "season", "week", "home_team", "away_team"]].merge(
        elo_df[["game_id", "home_elo_pre", "away_elo_pre"]], on="game_id", how="inner"
    )
    home_hist = merged_elo[["season", "week", "home_team", "home_elo_pre"]].rename(
        columns={"home_team": "team", "home_elo_pre": "elo"}
    )
    away_hist = merged_elo[["season", "week", "away_team", "away_elo_pre"]].rename(
        columns={"away_team": "team", "away_elo_pre": "elo"}
    )
    elo_history = pd.concat([home_hist, away_hist], ignore_index=True)

    max_week_latest = int(completed.loc[completed["season"] == last_elo_season, "week"].max())
    current_points = pd.DataFrame(
        [
            {"season": last_elo_season, "week": max_week_latest + 1, "team": t, "elo": float(val)}
            for t, val in elo_dict.items()
        ]
    )
    elo_history = (
        pd.concat([elo_history, current_points], ignore_index=True)
        .sort_values(["season", "team", "week"])
        .reset_index(drop=True)
    )

    return {
        "completed": completed,
        "upcoming": upcoming,
        "elo_df": elo_df,
        "elo_dict": elo_dict,
        "last_elo_season": last_elo_season,
        "latest_ewm": latest_ewm,
        "elo_history": elo_history,
    }


@st.cache_data(ttl=3600)
def load_oos_calibration_data(model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run walk-forward OOS evaluation for the winning model and Vegas spread_line."""
    df = load_historical_df()
    weeks = (
        df[df["season"] >= CALIB_START_SEASON][["season", "week"]]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .itertuples(index=False, name=None)
    )

    chunks: list[pd.DataFrame] = []
    for season, week in weeks:
        train_mask = (df["season"] < season) | (
            (df["season"] == season) & (df["week"] < week)
        )
        val_mask = (df["season"] == season) & (df["week"] == week)

        X_train = df.loc[train_mask, FEATURE_COLS].to_numpy(dtype=np.float64)
        y_train = np.clip(
            df.loc[train_mask, "point_diff"].to_numpy(dtype=np.float64),
            -CLIP_POINTS,
            CLIP_POINTS,
        )
        X_val = df.loc[val_mask, FEATURE_COLS].to_numpy(dtype=np.float64)

        reg = make_model(model_name)
        reg.fit(X_train, y_train)
        preds = reg.predict(X_val)

        out = df.loc[
            val_mask,
            ["game_id", "season", "week", "home_team", "away_team", "point_diff", "home_win", "spread_line"],
        ].copy()
        out["pred_diff"] = preds
        chunks.append(out)

    oos_df = pd.concat(chunks, ignore_index=True)
    model_eval, _ = calibrate_oos_series(
        oos_df, signal_col="pred_diff", val_start_season=VAL_START_SEASON
    )
    vegas_eval, _ = calibrate_oos_series(
        oos_df.drop(columns=["pred_diff"]),
        signal_col="spread_line",
        val_start_season=VAL_START_SEASON,
    )
    return model_eval, vegas_eval


def predict_with_artifact(
    features_df: pd.DataFrame,
    artifact: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict expected point differential and calibrated home/away win probabilities."""
    X = features_df[artifact["feature_cols"]].to_numpy(dtype=np.float64)
    pred_diff = artifact["model"].predict(X)

    calib_method = artifact["calibration_method"]
    if calib_method == "normal_cdf":
        prob_home = np.clip(norm.cdf(pred_diff / artifact["sigma"]), 1e-6, 1.0 - 1e-6)
    elif calib_method == "platt_scaling":
        prob_home = np.clip(
            artifact["platt_model"].predict_proba(pred_diff.reshape(-1, 1))[:, 1],
            1e-6,
            1.0 - 1e-6,
        )
    else:
        raise ValueError(f"Metodo de calibracion no soportado: {calib_method}")

    return pred_diff, prob_home, 1.0 - prob_home


def compute_reliability_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Group predicted probabilities into quantile bins and compute empirical win frequency."""
    df_tmp = pd.DataFrame({"prob": probs, "y": y_true})
    df_tmp["bin"] = pd.qcut(df_tmp["prob"], q=n_bins, duplicates="drop")
    grouped = (
        df_tmp.groupby("bin", observed=True)
        .agg(
            mean_pred=("prob", "mean"),
            frac_pos=("y", "mean"),
            count=("y", "count"),
        )
        .reset_index(drop=True)
    )
    return grouped


def extract_feature_weights(artifact: dict) -> pd.DataFrame | None:
    """Extract standardized coefficients from Ridge or importances from tree models."""
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    if hasattr(model, "named_steps") and "ridgecv" in model.named_steps:
        weights = model.named_steps["ridgecv"].coef_
    elif hasattr(model, "coef_"):
        weights = model.coef_
    elif hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
    else:
        return None

    df_w = pd.DataFrame(
        {
            "feature": feature_cols,
            "label": [FEATURE_LABELS.get(f, f) for f in feature_cols],
            "weight": weights,
            "abs_weight": np.abs(weights),
        }
    )
    return df_w.sort_values("abs_weight", ascending=False).reset_index(drop=True)


def _format_gameday_slate(gameday_str: object) -> tuple[str, str]:
    """Map a YYYY-MM-DD gameday string to a Spanish day-of-week title and short date."""
    if pd.isna(gameday_str):
        return "Partidos programados", ""
    dt = pd.to_datetime(str(gameday_str), errors="coerce")
    if pd.isna(dt):
        return f"Jornada · {gameday_str}", ""

    day_titles = {
        3: "Jueves",
        4: "Viernes",
        5: "Sábado",
        6: "Domingo",
        0: "Lunes",
        1: "Martes",
        2: "Miércoles",
    }
    months_es = {
        1: "ene", 2: "feb", 3: "mar", 4: "abr", 5: "may", 6: "jun",
        7: "jul", 8: "ago", 9: "sep", 10: "oct", 11: "nov", 12: "dic",
    }
    date_label = f"{dt.day:02d} {months_es.get(dt.month, '')}"
    return day_titles.get(dt.weekday(), "Cartelera NFL"), date_label


def _assign_power_tier(rank: int) -> str:
    """Assign a competitive NFL tier label based on 1-based Elo rank."""
    if rank <= 5:
        return "Élite"
    if rank <= 12:
        return "Contendiente"
    if rank <= 22:
        return "En pelea"
    return "Reconstrucción"


def render_tab_predictions(
    artifact: dict,
    live_state: dict,
    team_meta: dict[str, dict],
    target_season: int | None,
    target_week: int | None,
    value_threshold: float,
) -> None:
    """Render Tab 1: Hero Spotlight, KPI Ticker, and day-grouped Broadcast Matchup Cards."""
    upcoming = live_state["upcoming"]

    if upcoming.empty or target_season is None or target_week is None:
        st.info("No hay partidos pendientes programados en los calendarios disponibles.")
        return

    games = upcoming[
        (upcoming["season"] == target_season) & (upcoming["week"] == target_week)
    ].copy()
    if games.empty:
        st.warning(f"No hay partidos pendientes para {target_season} Semana {target_week}.")
        return

    elo_dict = live_state["elo_dict"]
    last_elo_season = live_state["last_elo_season"]
    if target_season > last_elo_season and last_elo_season > 0:
        elo_dict = regress_elo_to_mean(elo_dict, seasons_elapsed=target_season - last_elo_season)

    games["home_elo_pre"] = games["home_team"].map(lambda t: elo_dict.get(t, ELO_INIT))
    games["away_elo_pre"] = games["away_team"].map(lambda t: elo_dict.get(t, ELO_INIT))
    hfa = np.where(games["location"] == "Neutral", 0.0, ELO_HFA)
    games["elo_diff"] = (games["home_elo_pre"] + hfa) - games["away_elo_pre"]

    latest_ewm = live_state["latest_ewm"]
    games = (
        games.merge(latest_ewm, left_on="home_team", right_on="team", how="left")
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"home_{m}" for m in TEAM_METRICS})
    )
    games = (
        games.merge(latest_ewm, left_on="away_team", right_on="team", how="left")
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"away_{m}" for m in TEAM_METRICS})
    )

    games = build_matchup_features(games)
    games = games.sort_values(["gameday", "gametime_sort", "game_id"]).reset_index(drop=True)

    pred_diff, prob_home, prob_away = predict_with_artifact(games, artifact)
    games["pred_diff"] = pred_diff
    games["prob_home"] = prob_home
    games["prob_away"] = prob_away
    games["pred_winner"] = np.where(prob_home >= 0.5, games["home_team"], games["away_team"])
    games["edge_vs_vegas"] = games["pred_diff"] - games["spread_line"]
    games["abs_edge"] = games["edge_vs_vegas"].abs()
    games["is_value_pick"] = games["abs_edge"].fillna(0.0) >= value_threshold
    games["value_pick_team"] = games.apply(get_value_pick_team, axis=1)

    n_games = len(games)
    n_home_fav = int((games["prob_home"] >= 0.5).sum())
    home_fav_pct = (n_home_fav / n_games) * 100.0
    n_value = int(games["is_value_pick"].sum())
    value_pct = (n_value / n_games) * 100.0

    # Hero Spotlight: strongest Value Pick if present, otherwise highest combined Elo matchup
    if n_value > 0:
        hero_idx = games.loc[games["is_value_pick"], "abs_edge"].idxmax()
        hero_row = games.loc[hero_idx]
        is_value_hero = True
    else:
        combined_elo = games["home_elo_pre"] + games["away_elo_pre"]
        hero_row = games.loc[combined_elo.idxmax()]
        is_value_hero = False

    render_hero_matchup(hero_row, team_meta, is_value_hero=is_value_hero)

    max_prob_idx = games[["prob_home", "prob_away"]].max(axis=1).idxmax()
    top_game = games.loc[max_prob_idx]
    top_prob = max(float(top_game["prob_home"]), float(top_game["prob_away"])) * 100.0
    top_opp = (
        top_game["away_team"]
        if top_game["pred_winner"] == top_game["home_team"]
        else top_game["home_team"]
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Partidos en jornada", f"{n_games}", f"Temporada {target_season} · Semana {target_week}")
    with c2:
        render_kpi_card("Favoritos locales", f"{home_fav_pct:.1f}%", f"{n_home_fav} de {n_games} locales")
    with c3:
        render_kpi_card(
            "Oportunidades de valor",
            f"{n_value}",
            f"{value_pct:.1f}% (|dif.| >= {value_threshold:.1f} pts)",
            "accent" if n_value > 0 else "default",
        )
    with c4:
        render_kpi_card(
            "Favorito más sólido",
            f"{top_game['pred_winner']} · {top_prob:.1f}%",
            f"vs. {top_opp} ({float(top_game['pred_diff']):+.1f} pts)",
        )

    render_section_heading(
        "Cartelera de partidos",
        "Margen proyectado, probabilidad calibrada y comparativa frente a la línea de Vegas",
    )

    ctrl_c1, ctrl_c2 = st.columns([2, 1])
    with ctrl_c1:
        only_value = st.checkbox(
            f"Mostrar solo oportunidades de valor (|Modelo - Vegas| >= {value_threshold:.1f} pts)",
            value=False,
            key="wp_only_value",
        )
    with ctrl_c2:
        sort_mode = st.selectbox(
            "Ordenar partidos por",
            options=["Fecha y hora", "Mayor discrepancia vs. Vegas", "Mayor probabilidad"],
            index=0,
            key="wp_sort_mode",
        )

    if n_value > 0:
        vp_df = games[games["is_value_pick"]].sort_values("abs_edge", ascending=False)
        with st.expander(f"Resumen de oportunidades de valor ({n_value} destacadas)", expanded=only_value):
            vp_table = pd.DataFrame(
                {
                    "Partido": vp_df["away_team"] + " @ " + vp_df["home_team"],
                    "Selección de valor": vp_df["value_pick_team"].map(
                        lambda t: f"{t} - {team_meta.get(t, {}).get('team_nick', t)}"
                    ),
                    "Modelo (loc.)": vp_df["pred_diff"].round(1),
                    "Vegas (loc.)": vp_df["spread_line"].round(1),
                    "Diferencial": vp_df["edge_vs_vegas"].round(1),
                    "Ganador modelo": vp_df["pred_winner"],
                    "Prob. ganador": np.maximum(vp_df["prob_home"], vp_df["prob_away"]),
                }
            )
            st.dataframe(
                vp_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Modelo (loc.)": st.column_config.NumberColumn(format="%+.1f"),
                    "Vegas (loc.)": st.column_config.NumberColumn(format="%+.1f"),
                    "Diferencial": st.column_config.NumberColumn(format="%+.1f pts"),
                    "Prob. ganador": st.column_config.ProgressColumn(
                        "Prob. ganador", min_value=0.0, max_value=1.0, format="%.1%"
                    ),
                },
            )

    display_games = games[games["is_value_pick"]].copy() if only_value else games.copy()
    if sort_mode == "Mayor discrepancia vs. Vegas":
        display_games = display_games.sort_values("abs_edge", ascending=False, na_position="last")
    elif sort_mode == "Mayor probabilidad":
        display_games["max_prob"] = np.maximum(display_games["prob_home"], display_games["prob_away"])
        display_games = display_games.sort_values("max_prob", ascending=False)

    if display_games.empty:
        st.info("Ningún partido supera el umbral actual.")
    elif sort_mode == "Fecha y hora":
        for gameday_val, day_group in display_games.groupby("gameday", sort=False, dropna=False):
            day_title, date_label = _format_gameday_slate(gameday_val)
            render_slate_divider(day_title, date_label, len(day_group))
            col_left, col_right = st.columns(2)
            for idx, (_, row) in enumerate(day_group.iterrows()):
                target_col = col_left if idx % 2 == 0 else col_right
                with target_col:
                    st.markdown(render_game_card(row, team_meta), unsafe_allow_html=True)
    else:
        col_left, col_right = st.columns(2)
        for idx, (_, row) in enumerate(display_games.iterrows()):
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                st.markdown(render_game_card(row, team_meta), unsafe_allow_html=True)

    with st.expander("Tabla completa de la jornada", expanded=False):
        table_df = pd.DataFrame(
            {
                "Fecha": games["gameday"],
                "Hora": games["gametime"],
                "Visitante": games["away_team"].map(
                    lambda t: f"{t} - {team_meta.get(t, {}).get('team_nick', t)}"
                ),
                "Local": games["home_team"].map(
                    lambda t: f"{t} - {team_meta.get(t, {}).get('team_nick', t)}"
                ),
                "Margen proy. (loc.)": games["pred_diff"].round(2),
                "Prob. local": games["prob_home"],
                "Prob. visitante": games["prob_away"],
                "Ganador": games["pred_winner"],
                "Línea Vegas (loc.)": games["spread_line"],
                "Dif. vs. Vegas": games["edge_vs_vegas"].round(2),
                "Valor": games["value_pick_team"].fillna("-"),
            }
        )
        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Prob. local": st.column_config.ProgressColumn(
                    "Prob. local", min_value=0.0, max_value=1.0, format="%.1%"
                ),
                "Prob. visitante": st.column_config.ProgressColumn(
                    "Prob. visitante", min_value=0.0, max_value=1.0, format="%.1%"
                ),
                "Margen proy. (loc.)": st.column_config.NumberColumn(format="%+.1f"),
                "Línea Vegas (loc.)": st.column_config.NumberColumn(format="%+.1f"),
                "Dif. vs. Vegas": st.column_config.NumberColumn(format="%+.1f"),
            },
        )


def render_tab_simulator(
    artifact: dict,
    live_state: dict,
    teams_df: pd.DataFrame,
    team_meta: dict[str, dict],
) -> None:
    """Render Tab 2: Matchup Simulator."""
    render_section_heading(
        "Simulador de enfrentamientos",
        "Cruza cualquier par de equipos con su Elo y EWM actual ajustando sede neutral, postemporada y días de descanso",
    )

    abbr_list = teams_df["team_abbr"].tolist()
    labels = {
        row["team_abbr"]: f"{row['team_abbr']} - {row['team_name']}"
        for _, row in teams_df.iterrows()
    }
    default_away = abbr_list.index("KC") if "KC" in abbr_list else 0
    default_home = abbr_list.index("BUF") if "BUF" in abbr_list else 1

    sel_c1, sel_c2 = st.columns(2)
    with sel_c1:
        away_team = st.selectbox(
            "Equipo visitante",
            options=abbr_list,
            index=default_away,
            format_func=lambda t: labels[t],
            key="sim_away_team",
        )
    with sel_c2:
        home_team = st.selectbox(
            "Equipo local",
            options=abbr_list,
            index=default_home,
            format_func=lambda t: labels[t],
            key="sim_home_team",
        )

    if away_team == home_team:
        st.warning("Selecciona dos equipos distintos para simular el enfrentamiento.")
        return

    ctx_c1, ctx_c2, ctx_c3, ctx_c4 = st.columns(4)
    is_neutral = ctx_c1.checkbox("Sede neutral", value=False, key="sim_neutral")
    is_playoff = ctx_c2.checkbox("Partido de postemporada", value=False, key="sim_playoff")
    away_rest = ctx_c3.slider("Descanso visitante (días)", 4, 14, 7, key="sim_away_rest")
    home_rest = ctx_c4.slider("Descanso local (días)", 4, 14, 7, key="sim_home_rest")

    elo_dict = live_state["elo_dict"]
    latest_ewm = live_state["latest_ewm"].set_index("team")

    home_elo = elo_dict.get(home_team, ELO_INIT)
    away_elo = elo_dict.get(away_team, ELO_INIT)
    hfa = 0.0 if is_neutral else ELO_HFA
    elo_diff = (home_elo + hfa) - away_elo

    sim_row: dict[str, object] = {
        "home_team": home_team,
        "away_team": away_team,
        "home_elo_pre": home_elo,
        "away_elo_pre": away_elo,
        "elo_diff": elo_diff,
        "home_rest": float(home_rest),
        "away_rest": float(away_rest),
        "location": "Neutral" if is_neutral else "Home",
        "game_type": "POST" if is_playoff else "REG",
    }
    for m in TEAM_METRICS:
        sim_row[f"home_{m}"] = float(latest_ewm.loc[home_team, f"ewm_{m}"])
        sim_row[f"away_{m}"] = float(latest_ewm.loc[away_team, f"ewm_{m}"])

    sim_df = build_matchup_features(pd.DataFrame([sim_row]))
    pred_diff, prob_home, prob_away = predict_with_artifact(sim_df, artifact)
    margin = float(pred_diff[0])
    p_home = float(prob_home[0])
    p_away = float(prob_away[0])
    winner = home_team if p_home >= 0.5 else away_team

    away_info = team_meta[away_team]
    home_info = team_meta[home_team]
    away_color, home_color = resolve_matchup_colors(away_info, home_info)

    render_simulator_matchup_banner(
        away_team=away_team,
        home_team=home_team,
        away_info=away_info,
        home_info=home_info,
        away_elo=away_elo,
        home_elo=home_elo,
        away_rest=away_rest,
        home_rest=home_rest,
        p_away=p_away,
        p_home=p_home,
        is_neutral=is_neutral,
        away_color=away_color,
        home_color=home_color,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Ganador proyectado", winner, f"Dif. Elo: {elo_diff:+.1f}")
    with k2:
        render_kpi_card(
            "Margen esperado (local)",
            f"{margin:+.1f} pts",
            f"Favorece a {winner}",
        )
    with k3:
        render_kpi_card(f"Prob. {home_team} (local)", f"{p_home * 100:.1f}%", "Local")
    with k4:
        render_kpi_card(f"Prob. {away_team} (visitante)", f"{p_away * 100:.1f}%", "Visitante")

    # League-wide percentiles across all 32 teams
    league_df = latest_ewm.copy()
    league_df["elo"] = league_df.index.map(lambda t: elo_dict.get(t, ELO_INIT))
    pct_df = pd.DataFrame(index=league_df.index)
    pct_df["Elo actual"] = league_df["elo"].rank(pct=True) * 100.0
    pct_df["EPA pase of."] = league_df["ewm_off_epa_pass"].rank(pct=True) * 100.0
    pct_df["EPA carrera of."] = league_df["ewm_off_epa_rush"].rank(pct=True) * 100.0
    pct_df["Defensa pase"] = (-league_df["ewm_def_epa_pass_allowed"]).rank(pct=True) * 100.0
    pct_df["Defensa carrera"] = (-league_df["ewm_def_epa_rush_allowed"]).rank(pct=True) * 100.0
    pct_df["Tasa de éxito of."] = league_df["ewm_off_success_rate"].rank(pct=True) * 100.0

    radar_axes = list(pct_df.columns)
    away_vals = pct_df.loc[away_team, radar_axes].tolist()
    home_vals = pct_df.loc[home_team, radar_axes].tolist()

    fig_radar = go.Figure()
    fig_radar.add_trace(
        go.Scatterpolar(
            r=away_vals + [away_vals[0]],
            theta=radar_axes + [radar_axes[0]],
            fill="toself",
            name=f"{away_team} (vis.)",
            line=dict(color=away_color, width=2.8),
            fillcolor=hex_to_rgba(away_color, 0.24),
        )
    )
    fig_radar.add_trace(
        go.Scatterpolar(
            r=home_vals + [home_vals[0]],
            theta=radar_axes + [radar_axes[0]],
            fill="toself",
            name=f"{home_team} (loc.)",
            line=dict(color=home_color, width=2.8),
            fillcolor=hex_to_rgba(home_color, 0.24),
        )
    )
    apply_plotly_dark_theme(fig_radar, "Perfil percentil NFL (0-100, mayor = mejor)", height=415)
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=THEME["grid"]),
            angularaxis=dict(gridcolor=THEME["grid"]),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )

    epa_cats = ["EPA pase of.", "EPA carrera of.", "EPA pase def.", "EPA carrera def."]
    epa_cols = [
        "ewm_off_epa_pass",
        "ewm_off_epa_rush",
        "ewm_def_epa_pass_allowed",
        "ewm_def_epa_rush_allowed",
    ]
    fig_bar = go.Figure()
    fig_bar.add_trace(
        go.Bar(
            name=f"{away_team} (vis.)",
            x=epa_cats,
            y=[float(latest_ewm.loc[away_team, c]) for c in epa_cols],
            marker_color=away_color,
        )
    )
    fig_bar.add_trace(
        go.Bar(
            name=f"{home_team} (loc.)",
            x=epa_cats,
            y=[float(latest_ewm.loc[home_team, c]) for c in epa_cols],
            marker_color=home_color,
        )
    )
    fig_bar.add_hline(y=0.0, line_dash="dash", line_color=THEME["text_dim"])
    apply_plotly_dark_theme(fig_bar, "Comparativa EPA por jugada (EWM, ventana 5)", height=415)
    fig_bar.update_layout(
        barmode="group",
        yaxis_title="EPA / jugada (en def., menor = mejor)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )

    render_section_heading(
        "Comparativa estadística",
        "Perfil percentil en la NFL y eficiencia EPA por jugada (EWM, ventana 5)",
    )
    ch1, ch2 = st.columns(2)
    ch1.plotly_chart(fig_radar, width="stretch")
    ch2.plotly_chart(fig_bar, width="stretch")


def render_tab_power_rankings(
    live_state: dict,
    teams_df: pd.DataFrame,
    team_meta: dict[str, dict],
) -> None:
    """Render Tab 3: Current Elo Power Rankings and weekly Elo evolution chart."""
    elo_dict = live_state["elo_dict"]
    last_season = live_state["last_elo_season"]
    elo_history = live_state["elo_history"]
    latest_ewm = live_state["latest_ewm"]

    season_start = (
        elo_history[elo_history["season"] == last_season]
        .sort_values("week")
        .groupby("team", as_index=False)
        .first()[["team", "elo"]]
        .rename(columns={"elo": "elo_start"})
    )

    rankings = teams_df[
        ["team_abbr", "team_logo_espn", "team_name", "team_conf", "team_division"]
    ].merge(latest_ewm, left_on="team_abbr", right_on="team", how="left")
    rankings = rankings.merge(season_start, left_on="team_abbr", right_on="team", how="left")
    rankings["elo_actual"] = rankings["team_abbr"].map(lambda t: elo_dict.get(t, ELO_INIT))
    rankings["elo_delta_temp"] = rankings["elo_actual"] - rankings["elo_start"]
    rankings["off_epa_prom"] = (
        rankings["ewm_off_epa_pass"] + rankings["ewm_off_epa_rush"]
    ) / 2.0
    rankings["def_epa_prom"] = (
        rankings["ewm_def_epa_pass_allowed"] + rankings["ewm_def_epa_rush_allowed"]
    ) / 2.0
    rankings = rankings.sort_values("elo_actual", ascending=False).reset_index(drop=True)
    rankings.insert(0, "Rank", np.arange(1, len(rankings) + 1))
    rankings["Tier"] = rankings["Rank"].map(_assign_power_tier)

    render_section_heading(
        "Podio de contendientes NFL",
        f"Las tres franquicias mejor evaluadas por Elo al corte de {last_season}",
    )
    render_podium_cards(rankings.head(3), team_meta, last_season)

    top_elo_row = rankings.iloc[0]
    best_off_row = rankings.loc[rankings["off_epa_prom"].idxmax()]
    best_def_row = rankings.loc[rankings["def_epa_prom"].idxmin()]
    top_rise_row = rankings.loc[rankings["elo_delta_temp"].idxmax()]

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card("#1 Elo actual", f"{top_elo_row['team_abbr']} · {top_elo_row['elo_actual']:.1f}", top_elo_row["team_name"])
    with r2:
        render_kpi_card("Mejor ofensiva (EPA)", f"{best_off_row['team_abbr']} · {best_off_row['off_epa_prom']:+.3f}", "Promedio pase/carrera")
    with r3:
        render_kpi_card("Mejor defensiva (EPA)", f"{best_def_row['team_abbr']} · {best_def_row['def_epa_prom']:+.3f}", "Menor EPA permitido")
    with r4:
        render_kpi_card(f"Mayor ascenso {last_season}", f"{top_rise_row['team_abbr']} · {top_rise_row['elo_delta_temp']:+.1f}", "Puntos Elo en temporada")

    render_section_heading(
        "Clasificación de los 32 equipos",
        "Ordenado por Elo actual junto con estadísticas ofensivas y defensivas EWM (ventana 5)",
    )

    conf_filter = st.radio(
        "Filtrar por conferencia",
        options=["Todas", "AFC", "NFC"],
        horizontal=True,
        key="pr_conf_filter",
    )
    filtered = (
        rankings if conf_filter == "Todas" else rankings[rankings["team_conf"] == conf_filter]
    )

    table_display = filtered[
        [
            "Rank",
            "Tier",
            "team_logo_espn",
            "team_abbr",
            "team_name",
            "team_division",
            "elo_actual",
            "elo_delta_temp",
            "ewm_off_epa_pass",
            "ewm_off_epa_rush",
            "ewm_def_epa_pass_allowed",
            "ewm_def_epa_rush_allowed",
            "ewm_off_success_rate",
            "ewm_team_point_diff",
        ]
    ].rename(
        columns={
            "Rank": "Pos.",
            "Tier": "Nivel",
            "team_logo_espn": "Logo",
            "team_abbr": "Equipo",
            "team_name": "Franquicia",
            "team_division": "División",
            "elo_actual": "Elo actual",
            "elo_delta_temp": f"Cambio {last_season}",
            "ewm_off_epa_pass": "EPA pase of.",
            "ewm_off_epa_rush": "EPA carr. of.",
            "ewm_def_epa_pass_allowed": "EPA pase def.",
            "ewm_def_epa_rush_allowed": "EPA carr. def.",
            "ewm_off_success_rate": "Tasa de éxito of.",
            "ewm_team_point_diff": "Dif. pts EWM",
        }
    )

    st.dataframe(
        table_display,
        width="stretch",
        hide_index=True,
        height=430,
        column_config={
            "Logo": st.column_config.ImageColumn("Logo", width="small"),
            "Elo actual": st.column_config.NumberColumn(format="%.1f"),
            f"Cambio {last_season}": st.column_config.NumberColumn(format="%+.1f"),
            "EPA pase of.": st.column_config.NumberColumn(format="%+.3f"),
            "EPA carr. of.": st.column_config.NumberColumn(format="%+.3f"),
            "EPA pase def.": st.column_config.NumberColumn(format="%+.3f"),
            "EPA carr. def.": st.column_config.NumberColumn(format="%+.3f"),
            "Tasa de éxito of.": st.column_config.NumberColumn(format="%.3f"),
            "Dif. pts EWM": st.column_config.NumberColumn(format="%+.1f"),
        },
    )

    render_section_heading(
        "Evolución semanal de Elo",
        "Trayectoria por semana comparando franquicias dentro de una temporada",
    )
    avail_seasons = sorted(elo_history["season"].unique(), reverse=True)
    f1, f2 = st.columns([1, 3])
    sel_season = f1.selectbox("Temporada (evolución Elo)", options=avail_seasons, index=0, key="pr_season")

    season_hist = elo_history[elo_history["season"] == sel_season].copy()
    season_top = (
        season_hist.sort_values("week")
        .groupby("team")
        .last()
        .sort_values("elo", ascending=False)
        .index.tolist()
    )
    sel_teams = f2.multiselect(
        "Equipos a comparar",
        options=sorted(season_hist["team"].unique()),
        default=season_top[:6],
        key="pr_teams",
    )

    if not sel_teams:
        st.info("Selecciona al menos un equipo para visualizar su evolución semanal de Elo.")
        return

    fig_elo = go.Figure()
    for team in sel_teams:
        sub = season_hist[season_hist["team"] == team].sort_values("week")
        raw_color = team_meta.get(team, {}).get("team_color", THEME["text"])
        line_color = ensure_legible_dark_color(raw_color)
        fig_elo.add_trace(
            go.Scatter(
                x=sub["week"],
                y=sub["elo"],
                mode="lines+markers",
                name=team,
                line=dict(color=line_color, width=2.5),
                marker=dict(size=6),
                hovertemplate=f"<b>{team}</b> · Sem. %{{x}}: <b>%{{y:.1f}}</b><extra></extra>",
            )
        )

    fig_elo.add_hline(
        y=ELO_INIT,
        line_dash="dash",
        line_color=THEME["text_muted"],
        line_width=1.4,
        annotation_text="Promedio NFL (1500)",
        annotation_position="bottom right",
        annotation_font_color=THEME["text_muted"],
    )
    apply_plotly_dark_theme(fig_elo, f"Evolución semanal de Elo · Temporada {sel_season}", height=445)
    fig_elo.update_layout(
        xaxis_title="Semana",
        yaxis_title="Elo",
        hovermode="x unified",
    )
    st.plotly_chart(fig_elo, width="stretch")


def render_tab_performance(artifact: dict) -> None:
    """Render Tab 4: Walk-forward performance, seasonal breakdown, Reliability Diagram, and weights."""
    winner_name = artifact["model_name"]
    calib_method = artifact["calibration_method"]
    metrics_dict = artifact["metrics"]
    vegas = artifact["vegas_metrics"]
    wm = metrics_dict[winner_name]

    is_norm = calib_method == "normal_cdf"
    win_acc = wm["acc_normal"] if is_norm else wm["acc_platt"]
    win_brier = wm["brier_normal"] if is_norm else wm["brier_platt"]
    win_ll = wm["logloss_normal"] if is_norm else wm["logloss_platt"]
    vegas_acc = vegas["acc_normal"] if is_norm else vegas["acc_platt"]
    vegas_brier = vegas["brier_normal"] if is_norm else vegas["brier_platt"]
    vegas_ll = vegas["logloss_normal"] if is_norm else vegas["logloss_platt"]

    mae_diff = wm["mae"] - vegas["mae"]
    acc_diff = (win_acc - vegas_acc) * 100.0
    brier_diff = win_brier - vegas_brier
    ll_diff = win_ll - vegas_ll

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "MAE (diferencial)",
            f"{wm['mae']:.3f} pts",
            f"{mae_diff:+.3f} vs. Vegas ({vegas['mae']:.3f})",
        )
    with k2:
        render_kpi_card(
            "Precisión (ganador)",
            f"{win_acc * 100:.2f}%",
            f"{acc_diff:+.2f}% vs. Vegas ({vegas_acc * 100:.2f}%)",
        )
    with k3:
        render_kpi_card(
            "Índice Brier",
            f"{win_brier:.4f}",
            f"{brier_diff:+.4f} vs. Vegas ({vegas_brier:.4f})",
        )
    with k4:
        render_kpi_card(
            "Log-Loss",
            f"{win_ll:.4f}",
            f"{ll_diff:+.4f} vs. Vegas ({vegas_ll:.4f})",
        )

    with st.spinner("Cargando evaluación temporal fuera de muestra (2024-2026)..."):
        model_eval, vegas_eval = load_oos_calibration_data(winner_name)

    prob_col = "prob_normal" if is_norm else "prob_platt"

    render_section_heading(
        "Comparativa histórica y validación temporal",
        "Evaluación estricta semana por semana (2024-2026) frente a la referencia del mercado",
    )

    # Model comparison + Historical season breakdown
    t_left, t_right = st.columns([3, 2])
    with t_left:
        st.caption("Comparativa global (2024-2026)")
        rows = []
        for name, m in metrics_dict.items():
            rows.append(
                {
                    "Modelo": f"{name} (ganador)" if name == winner_name else name,
                    "MAE (pts)": round(m["mae"], 3),
                    "Precisión (%)": round(
                        (m["acc_normal"] if is_norm or name != winner_name else m["acc_platt"]) * 100.0,
                        2,
                    ),
                    "Brier (Normal)": round(m["brier_normal"], 4),
                    "Log-Loss (Normal)": round(m["logloss_normal"], 4),
                    "Brier (Platt)": round(m["brier_platt"], 4),
                    "Log-Loss (Platt)": round(m["logloss_platt"], 4),
                }
            )
        rows.append(
            {
                "Modelo": "Vegas (línea)",
                "MAE (pts)": round(vegas["mae"], 3),
                "Precisión (%)": round(vegas["acc_normal"] * 100.0, 2),
                "Brier (Normal)": round(vegas["brier_normal"], 4),
                "Log-Loss (Normal)": round(vegas["logloss_normal"], 4),
                "Brier (Platt)": round(vegas["brier_platt"], 4),
                "Log-Loss (Platt)": round(vegas["logloss_platt"], 4),
            }
        )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t_right:
        st.caption(f"Rendimiento por temporada ({winner_name})")
        season_rows = []
        for season in sorted(model_eval["season"].unique()):
            sm = model_eval[model_eval["season"] == season]
            sv = vegas_eval[vegas_eval["season"] == season]
            season_rows.append(
                {
                    "Temp.": int(season),
                    "Partidos": int(len(sm)),
                    "MAE": round(float(mean_absolute_error(sm["point_diff"], sm["pred_diff"])), 2),
                    "MAE Vegas": round(float(mean_absolute_error(sv["point_diff"], sv["spread_line"])), 2),
                    "Prec. (%)": round(
                        float(accuracy_score(sm["home_win"], (sm[prob_col] >= 0.5).astype(int))) * 100.0,
                        1,
                    ),
                    "Brier": round(float(brier_score_loss(sm["home_win"], sm[prob_col])), 4),
                    "Log-Loss": round(float(log_loss(sm["home_win"], sm[prob_col])), 4),
                }
            )
        st.dataframe(pd.DataFrame(season_rows), width="stretch", hide_index=True)

    render_section_heading(
        "Calibración probabilística e importancia de variables",
        "Diagrama de fiabilidad fuera de muestra por deciles y pesos estandarizados del modelo",
    )

    c_left, c_right = st.columns(2)

    with c_left:
        bins_model = compute_reliability_bins(
            model_eval[prob_col].to_numpy(), model_eval["home_win"].to_numpy(), n_bins=10
        )
        bins_vegas = compute_reliability_bins(
            vegas_eval["prob_normal"].to_numpy(), vegas_eval["home_win"].to_numpy(), n_bins=10
        )
        calib_lbl = "Normal" if calib_method == "normal_cdf" else "Platt"

        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Calibración perfecta (y=x)",
                line=dict(color=THEME["text_dim"], dash="dash", width=1.5),
            )
        )
        fig_rel.add_trace(
            go.Scatter(
                x=bins_model["mean_pred"],
                y=bins_model["frac_pos"],
                mode="lines+markers",
                name=f"{winner_name} ({calib_lbl})",
                line=dict(color=THEME["text"], width=3.0),
                marker=dict(size=8, color=THEME["text"]),
                customdata=bins_model["count"],
                hovertemplate=(
                    f"<b>{winner_name}</b><br>Prob. predicha: %{{x:.1%}}<br>"
                    "Frecuencia real: %{y:.1%}<br>Partidos: %{customdata}<extra></extra>"
                ),
            )
        )
        fig_rel.add_trace(
            go.Scatter(
                x=bins_vegas["mean_pred"],
                y=bins_vegas["frac_pos"],
                mode="lines+markers",
                name="Vegas (línea)",
                line=dict(color=THEME["text_muted"], width=2, dash="dot"),
                marker=dict(size=6),
                customdata=bins_vegas["count"],
                hovertemplate=(
                    "<b>Vegas</b><br>Prob. predicha: %{x:.1%}<br>"
                    "Frecuencia real: %{y:.1%}<br>Partidos: %{customdata}<extra></extra>"
                ),
            )
        )
        apply_plotly_dark_theme(
            fig_rel,
            f"Diagrama de fiabilidad fuera de muestra (2024-2026, n={len(model_eval)})",
            height=460,
        )
        fig_rel.update_layout(
            xaxis_title="Probabilidad predicha (victoria local)",
            yaxis_title="Frecuencia observada (victoria local)",
            xaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=THEME["grid"]),
            yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=THEME["grid"]),
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_rel, width="stretch")

    with c_right:
        df_w = extract_feature_weights(artifact)
        if df_w is None:
            st.info("El modelo actual no expone coeficientes lineales ni importancia directa.")
        else:
            show_all = st.checkbox("Mostrar las 31 variables completas", value=False, key="perf_all_weights")
            top_w = df_w if show_all else df_w.head(15)
            plot_w = top_w.iloc[::-1]
            colors = [
                THEME["text"] if w >= 0 else THEME["text_muted"]
                for w in plot_w["weight"]
            ]

            fig_imp = go.Figure(
                go.Bar(
                    x=plot_w["weight"],
                    y=plot_w["label"],
                    orientation="h",
                    marker_color=colors,
                    hovertemplate="<b>%{y}</b><br>Peso estandarizado: %{x:+.3f} pts<extra></extra>",
                )
            )
            fig_imp.add_vline(x=0.0, line_color=THEME["text_dim"], line_width=1)
            apply_plotly_dark_theme(
                fig_imp,
                f"Pesos estandarizados ({winner_name})",
                height=520 if show_all else 435,
            )
            fig_imp.update_layout(
                xaxis_title="Impacto en margen local (pts por +1 desv.)",
                margin=dict(l=10, r=15, t=44, b=40),
            )
            st.plotly_chart(fig_imp, width="stretch")


def main() -> None:
    inject_global_styles()
    artifact = load_artifact()
    teams_df = load_teams_df()
    live_state = load_live_state()

    team_meta = teams_df.set_index("team_abbr").to_dict(orient="index")
    upcoming = live_state["upcoming"]

    # Pre-determine default season/week before rendering Masthead & top controls
    if not upcoming.empty:
        avail_seasons = sorted(upcoming["season"].astype(int).unique().tolist())
        sel_season_state = st.session_state.get("ctrl_season", avail_seasons[0])
        if sel_season_state not in avail_seasons:
            sel_season_state = avail_seasons[0]
        avail_weeks_preview = sorted(
            upcoming.loc[upcoming["season"] == sel_season_state, "week"].astype(int).unique().tolist()
        )
        sel_week_state = st.session_state.get("ctrl_week", avail_weeks_preview[0] if avail_weeks_preview else None)
        if sel_week_state not in avail_weeks_preview and avail_weeks_preview:
            sel_week_state = avail_weeks_preview[0]
    else:
        avail_seasons = []
        sel_season_state, sel_week_state = None, None

    render_header(artifact, sel_season_state, sel_week_state)

    # Top Broadcast Control Strip (replaces fixed sidebar)
    ctrl_s, ctrl_w, ctrl_t, ctrl_m = st.columns([1.15, 1.15, 2.3, 1.4], vertical_alignment="bottom")

    if not upcoming.empty:
        target_season = int(
            ctrl_s.selectbox(
                "Temporada",
                options=avail_seasons,
                index=avail_seasons.index(sel_season_state),
                key="ctrl_season",
            )
        )
        avail_weeks = sorted(
            upcoming.loc[upcoming["season"] == target_season, "week"].astype(int).unique().tolist()
        )
        week_idx = avail_weeks.index(sel_week_state) if sel_week_state in avail_weeks else 0
        target_week = int(
            ctrl_w.selectbox(
                "Jornada",
                options=avail_weeks,
                index=week_idx,
                format_func=lambda w: f"Semana {w}",
                key="ctrl_week",
            )
        )
    else:
        target_season, target_week = None, None
        ctrl_s.info("Sin partidos futuros.")

    value_threshold = ctrl_t.slider(
        "Umbral de valor (pts frente a Vegas)",
        min_value=1.0,
        max_value=6.0,
        value=2.5,
        step=0.5,
        key="ctrl_value_threshold",
    )

    with ctrl_m.popover("Modelo y datos", width="stretch"):
        render_model_status_grid(artifact)
        act_c1, act_c2 = st.columns(2)
        if act_c1.button("Recargar datos", width="stretch", key="btn_reload_data"):
            st.cache_data.clear()
            st.rerun()
        if act_c2.button("Limpiar caché", width="stretch", key="btn_clear_cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Predicciones de la jornada",
            "Simulador",
            "Clasificación Elo",
            "Rendimiento y calibración",
        ]
    )

    with tab1:
        render_tab_predictions(
            artifact, live_state, team_meta, target_season, target_week, value_threshold
        )
    with tab2:
        render_tab_simulator(artifact, live_state, teams_df, team_meta)
    with tab3:
        render_tab_power_rankings(live_state, teams_df, team_meta)
    with tab4:
        render_tab_performance(artifact)


if __name__ == "__main__":
    main()
