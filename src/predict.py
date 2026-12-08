import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import nflreadpy as nfl
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.stats import norm

from build_dataset import (
    ELO_HFA,
    ELO_INIT,
    PROJECT_ROOT,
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

MODEL_PATH = PROJECT_ROOT / "models" / "nfl_hybrid_model.joblib"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for target NFL season and week."""
    parser = argparse.ArgumentParser(
        description="Prediccion pre-partido de la proxima jornada de la NFL."
    )
    parser.add_argument("--season", type=int, default=None, help="Temporada objetivo (ej. 2026)")
    parser.add_argument("--week", type=int, default=None, help="Semana objetivo (ej. 13)")
    return parser.parse_args()


def resolve_target_week(
    upcoming: pd.DataFrame,
    season: int | None,
    week: int | None,
) -> tuple[int, int] | None:
    """Determine the target (season, week) from CLI args or earliest unplayed week."""
    if upcoming.empty:
        return None

    if season is not None and week is not None:
        return season, week

    if season is not None:
        sub = upcoming[upcoming["season"] == season]
        if sub.empty:
            return None
        return season, int(sub["week"].min())

    if week is not None:
        latest_season = int(upcoming["season"].max())
        return latest_season, week

    first_row = upcoming.sort_values(["season", "week"]).iloc[0]
    return int(first_row["season"]), int(first_row["week"])


def format_margin(margin_home: float, home_team: str, away_team: str) -> str:
    """Format projected home margin with favored team label."""
    fav = home_team if margin_home >= 0 else away_team
    return f"{margin_home:+.1f} ({fav})"


def main() -> None:
    args = parse_args()
    console = Console()

    if not MODEL_PATH.exists():
        console.print(
            f"[red]No se encontro el modelo en {MODEL_PATH}. Ejecuta primero: uv run src/train.py[/red]"
        )
        raise SystemExit(1)

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    calib_method = artifact["calibration_method"]

    configure_nflreadpy()
    schedules = load_schedules(SEASONS)

    completed_all = schedules.dropna(subset=["home_score", "away_score"]).copy()
    upcoming_all = schedules[
        schedules["home_score"].isna() | schedules["away_score"].isna()
    ].copy()

    target = resolve_target_week(upcoming_all, args.season, args.week)
    if target is None:
        console.print("[yellow]No hay partidos programados pendientes por disputar.[/yellow]")
        return

    target_season, target_week = target
    target_games = upcoming_all[
        (upcoming_all["season"] == target_season) & (upcoming_all["week"] == target_week)
    ].copy()

    if target_games.empty:
        console.print(
            f"[yellow]No se encontraron partidos pendientes para {target_season} Semana {target_week}.[/yellow]"
        )
        return

    # Use strictly completed games prior to the target week
    completed_prior = completed_all[
        (completed_all["season"] < target_season)
        | ((completed_all["season"] == target_season) & (completed_all["week"] < target_week))
    ].copy()

    _, elo_dict, last_elo_season = compute_elo_ratings(completed_prior)
    if target_season > last_elo_season and last_elo_season > 0:
        elo_dict = regress_elo_to_mean(
            elo_dict, seasons_elapsed=target_season - last_elo_season
        )

    pbp_seasons = sorted({s for s in [target_season - 1, target_season] if s in SEASONS})
    pbp_recent = nfl.load_pbp(pbp_seasons).to_pandas()
    completed_recent = completed_prior[completed_prior["season"].isin(pbp_seasons)].copy()

    team_games = compute_team_game_stats(completed_recent, pbp_recent)
    latest_ewm = compute_latest_team_ewm(team_games, span=5)

    target_games["home_elo_pre"] = target_games["home_team"].map(
        lambda t: elo_dict.get(t, ELO_INIT)
    )
    target_games["away_elo_pre"] = target_games["away_team"].map(
        lambda t: elo_dict.get(t, ELO_INIT)
    )
    hfa = np.where(target_games["location"] == "Neutral", 0.0, ELO_HFA)
    target_games["elo_diff"] = (target_games["home_elo_pre"] + hfa) - target_games["away_elo_pre"]

    target_games = (
        target_games.merge(
            latest_ewm,
            left_on="home_team",
            right_on="team",
            how="left",
        )
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"home_{m}" for m in TEAM_METRICS})
    )
    target_games = (
        target_games.merge(
            latest_ewm,
            left_on="away_team",
            right_on="team",
            how="left",
        )
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"away_{m}" for m in TEAM_METRICS})
    )

    target_games = build_matchup_features(target_games)
    target_games = target_games.sort_values(
        ["gameday", "gametime_sort", "game_id"]
    ).reset_index(drop=True)

    X_pred = target_games[feature_cols].to_numpy(dtype=np.float64)
    if np.isnan(X_pred).any():
        missing_cols = [
            col for col in feature_cols if target_games[col].isna().any()
        ]
        raise ValueError(f"Se encontraron NaNs en features de inferencia: {missing_cols}")

    pred_diff = model.predict(X_pred)
    if calib_method == "normal_cdf":
        prob_home = np.clip(norm.cdf(pred_diff / artifact["sigma"]), 1e-6, 1.0 - 1e-6)
    elif calib_method == "platt_scaling":
        prob_home = np.clip(
            artifact["platt_model"].predict_proba(pred_diff.reshape(-1, 1))[:, 1],
            1e-6,
            1.0 - 1e-6,
        )
    else:
        raise ValueError(f"Metodo de calibracion desconocido: {calib_method}")

    prob_away = 1.0 - prob_home
    target_games["pred_diff"] = pred_diff
    target_games["prob_home"] = prob_home
    target_games["prob_away"] = prob_away
    target_games["pred_winner"] = np.where(
        prob_home >= 0.5, target_games["home_team"], target_games["away_team"]
    )

    last_completed = completed_prior.iloc[-1]
    console.print(
        f"\n[bold cyan]NFL Game Predictor[/bold cyan] | "
        f"Temporada {target_season} - Semana {target_week} ({len(target_games)} partidos)"
    )
    console.print(
        f"Modelo: [bold]{artifact['model_name']}[/bold] | "
        f"Calibracion: [bold]{calib_method}[/bold] | "
        f"Historia hasta: {int(last_completed['season'])} Sem {int(last_completed['week'])}"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Fecha", style="dim")
    table.add_column("Partido (Vis @ Loc)", style="bold")
    table.add_column("Margen Proy. (Loc)", justify="right")
    table.add_column("Prob. Local", justify="right")
    table.add_column("Prob. Visitante", justify="right")
    table.add_column("Ganador Predicho", justify="center", style="bold green")
    table.add_column("Vegas Spread (Loc)", justify="right")

    for row in target_games.itertuples(index=False):
        matchup_str = f"{row.away_team} @ {row.home_team}"
        margin_str = format_margin(float(row.pred_diff), row.home_team, row.away_team)
        vegas_str = f"{row.spread_line:+.1f}" if pd.notna(row.spread_line) else "-"
        date_str = str(row.gameday) if pd.notna(row.gameday) else "-"
        table.add_row(
            date_str,
            matchup_str,
            margin_str,
            f"{row.prob_home * 100:.1f}%",
            f"{row.prob_away * 100:.1f}%",
            row.pred_winner,
            vegas_str,
        )

    console.print(table)


if __name__ == "__main__":
    main()
