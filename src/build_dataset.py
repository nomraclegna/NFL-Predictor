from pathlib import Path
import nflreadpy as nfl
from nflreadpy.config import CacheMode, update_config
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache" / "nflreadpy"
OUTPUT_PATH = DATA_DIR / "nfl_features.parquet"

SEASONS = list(range(2017, 2027))

TEAM_ABBR_MAP = {
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LA",
    "LAR": "LA",
    "WSH": "WAS",
}

ELO_INIT = 1500.0
ELO_REGRESSION = 0.33
ELO_K = 20.0
ELO_HFA = 48.0

TEAM_METRICS = [
    "off_epa_pass",
    "off_epa_rush",
    "def_epa_pass_allowed",
    "def_epa_rush_allowed",
    "off_success_rate",
    "def_success_rate_allowed",
    "off_turnover_rate",
    "def_turnover_rate_forced",
    "team_point_diff",
]

FEATURE_COLS = (
    ["home_elo_pre", "away_elo_pre", "elo_diff"]
    + [f"home_{m}" for m in TEAM_METRICS]
    + [f"away_{m}" for m in TEAM_METRICS]
    + [
        "matchup_pass_home",
        "matchup_pass_away",
        "matchup_rush_home",
        "matchup_rush_away",
        "net_success_rate",
        "net_turnover_rate",
        "net_ewm_point_diff",
        "rest_diff",
        "is_neutral_site",
        "is_playoff",
    ]
)


def configure_nflreadpy() -> None:
    """Configure persistent local disk caching for nflreadpy downloads."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    update_config(
        cache_mode=CacheMode.FILESYSTEM,
        cache_dir=CACHE_DIR,
        cache_duration=86400,
    )


def normalize_team_abbr(series: pd.Series) -> pd.Series:
    """Normalize historical NFL team abbreviations to current franchise codes."""
    return series.replace(TEAM_ABBR_MAP)


def load_schedules(seasons: list[int]) -> pd.DataFrame:
    """Load schedules sorted strictly chronologically with normalized team codes."""
    schedules = nfl.load_schedules(seasons).to_pandas()
    schedules["home_team"] = normalize_team_abbr(schedules["home_team"])
    schedules["away_team"] = normalize_team_abbr(schedules["away_team"])
    schedules["gametime_sort"] = schedules["gametime"].fillna("00:00").astype(str)
    schedules = schedules.sort_values(
        ["season", "week", "gameday", "gametime_sort", "game_id"]
    ).reset_index(drop=True)
    return schedules


def regress_elo_to_mean(elo: dict[str, float], seasons_elapsed: int = 1) -> dict[str, float]:
    """Apply off-season 33% mean reversion toward 1500.0 per elapsed season."""
    updated = dict(elo)
    for _ in range(seasons_elapsed):
        for team in updated:
            updated[team] = (1.0 - ELO_REGRESSION) * updated[team] + ELO_REGRESSION * ELO_INIT
    return updated


def compute_elo_ratings(
    completed_games: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float], int]:
    """Compute pre-game dynamic Elo ratings and post-game updates with MOV multiplier."""
    ordered = completed_games.sort_values(
        ["season", "week", "gameday", "gametime_sort", "game_id"]
    ).reset_index(drop=True)

    elo: dict[str, float] = {}
    current_season: int | None = None
    records: list[dict[str, float | str]] = []

    for row in ordered.itertuples(index=False):
        season = int(row.season)
        if current_season is not None and season != current_season:
            elo = regress_elo_to_mean(elo, seasons_elapsed=max(1, season - current_season))
        current_season = season

        home = row.home_team
        away = row.away_team
        home_elo = elo.get(home, ELO_INIT)
        away_elo = elo.get(away, ELO_INIT)

        hfa = 0.0 if row.location == "Neutral" else ELO_HFA
        elo_diff = (home_elo + hfa) - away_elo
        elo_prob_home = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

        records.append(
            {
                "game_id": row.game_id,
                "home_elo_pre": home_elo,
                "away_elo_pre": away_elo,
                "elo_diff": elo_diff,
                "elo_prob_home": elo_prob_home,
            }
        )

        point_diff = float(row.home_score - row.away_score)
        if point_diff > 0:
            actual_home = 1.0
        elif point_diff == 0:
            actual_home = 0.5
        else:
            actual_home = 0.0

        if point_diff == 0:
            mov_mult = 1.0
        else:
            elo_diff_winner = elo_diff if point_diff > 0 else -elo_diff
            mov_mult = float(np.log(abs(point_diff) + 1.0) * (2.2 / (elo_diff_winner * 0.001 + 2.2)))

        delta = ELO_K * mov_mult * (actual_home - elo_prob_home)
        elo[home] = home_elo + delta
        elo[away] = away_elo - delta

    elo_df = pd.DataFrame(records)
    return elo_df, elo, int(current_season or 0)


def compute_team_game_stats(
    completed_games: pd.DataFrame,
    pbp: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate per-team, per-game offensive and defensive stats from play-by-play."""
    pbp_clean = pbp[
        (pbp["play_type"].isin(["pass", "run"])) & (pbp["epa"].notna())
    ].copy()
    pbp_clean["posteam"] = normalize_team_abbr(pbp_clean["posteam"])
    pbp_clean["defteam"] = normalize_team_abbr(pbp_clean["defteam"])
    pbp_clean["is_turnover"] = (
        (pbp_clean["interception"].fillna(0) == 1)
        | (pbp_clean["fumble_lost"].fillna(0) == 1)
    ).astype(float)
    pbp_clean["success_val"] = pbp_clean["success"].fillna(0).astype(float)

    off_epa = (
        pbp_clean.groupby(["game_id", "posteam", "play_type"])["epa"]
        .mean()
        .unstack()
        .reindex(columns=["pass", "run"])
        .fillna(0.0)
        .rename(columns={"pass": "off_epa_pass", "run": "off_epa_rush"})
        .reset_index()
        .rename(columns={"posteam": "team"})
    )
    off_rates = (
        pbp_clean.groupby(["game_id", "posteam"])
        .agg(
            off_success_rate=("success_val", "mean"),
            off_turnover_rate=("is_turnover", "mean"),
        )
        .reset_index()
        .rename(columns={"posteam": "team"})
    )
    off_stats = off_epa.merge(off_rates, on=["game_id", "team"], how="inner")

    def_epa = (
        pbp_clean.groupby(["game_id", "defteam", "play_type"])["epa"]
        .mean()
        .unstack()
        .reindex(columns=["pass", "run"])
        .fillna(0.0)
        .rename(columns={"pass": "def_epa_pass_allowed", "run": "def_epa_rush_allowed"})
        .reset_index()
        .rename(columns={"defteam": "team"})
    )
    def_rates = (
        pbp_clean.groupby(["game_id", "defteam"])
        .agg(
            def_success_rate_allowed=("success_val", "mean"),
            def_turnover_rate_forced=("is_turnover", "mean"),
        )
        .reset_index()
        .rename(columns={"defteam": "team"})
    )
    def_stats = def_epa.merge(def_rates, on=["game_id", "team"], how="inner")

    home_rows = completed_games[
        ["game_id", "season", "week", "gameday", "gametime_sort", "home_team"]
    ].rename(columns={"home_team": "team"})
    home_rows["team_point_diff"] = (
        completed_games["home_score"] - completed_games["away_score"]
    ).astype(float)

    away_rows = completed_games[
        ["game_id", "season", "week", "gameday", "gametime_sort", "away_team"]
    ].rename(columns={"away_team": "team"})
    away_rows["team_point_diff"] = (
        completed_games["away_score"] - completed_games["home_score"]
    ).astype(float)

    team_schedule = pd.concat([home_rows, away_rows], ignore_index=True)

    team_games = (
        team_schedule.merge(off_stats, on=["game_id", "team"], how="inner")
        .merge(def_stats, on=["game_id", "team"], how="inner")
        .sort_values(["team", "season", "week", "gameday", "gametime_sort", "game_id"])
        .reset_index(drop=True)
    )
    return team_games


def add_ewm_features(team_games: pd.DataFrame, span: int = 5) -> pd.DataFrame:
    """Compute strictly pre-game exponential moving averages using shift(1)."""
    ordered = team_games.sort_values(
        ["team", "season", "week", "gameday", "gametime_sort", "game_id"]
    ).reset_index(drop=True)

    for col in TEAM_METRICS:
        ordered[f"ewm_{col}"] = ordered.groupby("team")[col].transform(
            lambda s: s.shift(1).ewm(span=span, min_periods=1).mean()
        )
    return ordered


def compute_latest_team_ewm(team_games: pd.DataFrame, span: int = 5) -> pd.DataFrame:
    """Compute each team's most recent EWM stats including all completed games."""
    ordered = team_games.sort_values(
        ["team", "season", "week", "gameday", "gametime_sort", "game_id"]
    ).reset_index(drop=True)

    rows: list[dict[str, float | str]] = []
    for team, group in ordered.groupby("team"):
        row: dict[str, float | str] = {"team": str(team)}
        for col in TEAM_METRICS:
            row[f"ewm_{col}"] = float(group[col].ewm(span=span, min_periods=1).mean().iloc[-1])
        rows.append(row)
    return pd.DataFrame(rows)


def build_matchup_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct head-to-head matchup and situational context features."""
    out = df.copy()

    # Expected EPA advantage = offense EPA + opponent defense EPA allowed
    # (negative defense EPA allowed = strong defense, so addition lowers expected EPA)
    out["matchup_pass_home"] = out["home_off_epa_pass"] + out["away_def_epa_pass_allowed"]
    out["matchup_pass_away"] = out["away_off_epa_pass"] + out["home_def_epa_pass_allowed"]
    out["matchup_rush_home"] = out["home_off_epa_rush"] + out["away_def_epa_rush_allowed"]
    out["matchup_rush_away"] = out["away_off_epa_rush"] + out["home_def_epa_rush_allowed"]

    out["net_success_rate"] = (
        (out["home_off_success_rate"] + out["away_def_success_rate_allowed"])
        - (out["away_off_success_rate"] + out["home_def_success_rate_allowed"])
    )
    out["net_turnover_rate"] = (
        (out["home_def_turnover_rate_forced"] - out["home_off_turnover_rate"])
        - (out["away_def_turnover_rate_forced"] - out["away_off_turnover_rate"])
    )
    out["net_ewm_point_diff"] = out["home_team_point_diff"] - out["away_team_point_diff"]

    out["rest_diff"] = out["home_rest"].fillna(7) - out["away_rest"].fillna(7)
    out["is_neutral_site"] = (out["location"] == "Neutral").astype(int)
    out["is_playoff"] = (out["game_type"] != "REG").astype(int)
    return out


def build_dataset() -> pd.DataFrame:
    """Run the full historical feature pipeline and save nfl_features.parquet."""
    configure_nflreadpy()

    print("1. Descargando calendarios y play-by-play (2017-2026)...")
    schedules = load_schedules(SEASONS)
    completed = schedules.dropna(subset=["home_score", "away_score"]).copy()
    pbp = nfl.load_pbp(SEASONS).to_pandas()

    print("2. Calculando sistema Elo dinamico con regresion del 33% entre temporadas...")
    elo_df, _, _ = compute_elo_ratings(completed)

    print("3. Agregando estadisticas EPA, Success Rate, Turnovers y EWM(span=5) con shift(1)...")
    team_games = compute_team_game_stats(completed, pbp)
    team_ewm = add_ewm_features(team_games, span=5)

    ewm_cols = ["game_id", "team"] + [f"ewm_{m}" for m in TEAM_METRICS]
    team_features = team_ewm[ewm_cols]

    print("4. Construyendo enfrentamientos directos y variables contextuales...")
    base_cols = [
        "game_id",
        "season",
        "week",
        "gameday",
        "game_type",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_rest",
        "away_rest",
        "location",
        "spread_line",
    ]
    df = completed[base_cols].merge(elo_df, on="game_id", how="inner")

    df = (
        df.merge(
            team_features,
            left_on=["game_id", "home_team"],
            right_on=["game_id", "team"],
            how="left",
        )
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"home_{m}" for m in TEAM_METRICS})
    )

    df = (
        df.merge(
            team_features,
            left_on=["game_id", "away_team"],
            right_on=["game_id", "team"],
            how="left",
        )
        .drop(columns=["team"])
        .rename(columns={f"ewm_{m}": f"away_{m}" for m in TEAM_METRICS})
    )

    df = build_matchup_features(df)

    df["point_diff"] = (df["home_score"] - df["away_score"]).astype(float)
    df["home_win"] = (df["point_diff"] > 0).astype(int)

    df_clean = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    keep_cols = [
        "game_id",
        "season",
        "week",
        "gameday",
        "game_type",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "location",
        "spread_line",
        "elo_prob_home",
        *FEATURE_COLS,
        "point_diff",
        "home_win",
    ]
    df_clean = df_clean[keep_cols]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(OUTPUT_PATH, index=False)
    return df_clean


def main() -> None:
    df = build_dataset()
    teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
    nan_count = int(df[FEATURE_COLS].isna().sum().sum())

    print(f"\nDataset guardado en: {OUTPUT_PATH}")
    print(
        f"Partidos: {len(df)} | Temporadas: {df['season'].min()}-{df['season'].max()} "
        f"| Equipos unicos: {len(teams)} | NaNs en features: {nan_count}"
    )
    print(f"Features totales: {len(FEATURE_COLS)}")
    print(
        "Correlacion con point_diff -> "
        f"elo_diff: {df['elo_diff'].corr(df['point_diff']):.3f}, "
        f"matchup_pass_home: {df['matchup_pass_home'].corr(df['point_diff']):.3f}, "
        f"spread_line: {df['spread_line'].corr(df['point_diff']):.3f}"
    )


if __name__ == "__main__":
    main()
