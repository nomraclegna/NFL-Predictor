import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rich.console import Console
from rich.table import Table
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from build_dataset import FEATURE_COLS, PROJECT_ROOT

DATA_PATH = PROJECT_ROOT / "data" / "nfl_features.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "nfl_hybrid_model.joblib"

CLIP_POINTS = 28.0
CALIB_START_SEASON = 2022
VAL_START_SEASON = 2024
BLEND_WEIGHTS = [0.5, 0.25, 0.25]


def make_ridge():
    """Create the Ridge linear baseline pipeline."""
    return make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(0.0, 3.5, 25)),
    )


def make_xgb():
    """Create a regularized XGBoost regressor with pseudo-Huber loss."""
    return XGBRegressor(
        objective="reg:pseudohubererror",
        huber_slope=10.0,
        n_estimators=250,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def make_lgbm():
    """Create a regularized LightGBM regressor with Huber loss."""
    return LGBMRegressor(
        objective="huber",
        alpha=10.0,
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=8,
        max_depth=3,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_model(model_name: str):
    """Instantiate a candidate regression model by name."""
    if model_name == "Ridge":
        return make_ridge()
    if model_name == "XGBoost":
        return make_xgb()
    if model_name == "LightGBM":
        return make_lgbm()
    if model_name == "HybridBlend":
        return VotingRegressor(
            estimators=[
                ("ridge", make_ridge()),
                ("xgb", make_xgb()),
                ("lgbm", make_lgbm()),
            ],
            weights=BLEND_WEIGHTS,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def fit_optimal_sigma(pred_diff: np.ndarray, y_win: np.ndarray) -> float:
    """Optimize Normal CDF scale sigma on past out-of-sample predictions."""

    def objective(sigma: float) -> float:
        probs = np.clip(norm.cdf(pred_diff / sigma), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_win, probs))

    res = minimize_scalar(objective, bounds=(8.0, 22.0), method="bounded")
    return float(res.x)


def fit_platt_scaler(pred_diff: np.ndarray, y_win: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling logistic regression on expected point margin."""
    platt = LogisticRegression(C=1.0)
    platt.fit(pred_diff.reshape(-1, 1), y_win)
    return platt


def run_walk_forward(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run strict chronological week-by-week walk-forward predictions."""
    weeks = (
        df[df["season"] >= CALIB_START_SEASON][["season", "week"]]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .itertuples(index=False, name=None)
    )

    base_models = ["Ridge", "XGBoost", "LightGBM"]
    all_models = [*base_models, "HybridBlend"]
    records: dict[str, list[pd.DataFrame]] = {name: [] for name in all_models}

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

        val_meta = df.loc[
            val_mask,
            ["game_id", "season", "week", "home_team", "away_team", "point_diff", "home_win", "spread_line"],
        ].copy()

        base_preds: dict[str, np.ndarray] = {}
        for name in base_models:
            reg = make_model(name)
            reg.fit(X_train, y_train)
            preds = reg.predict(X_val)
            base_preds[name] = preds

            out = val_meta.copy()
            out["pred_diff"] = preds
            records[name].append(out)

        blend_preds = (
            BLEND_WEIGHTS[0] * base_preds["Ridge"]
            + BLEND_WEIGHTS[1] * base_preds["XGBoost"]
            + BLEND_WEIGHTS[2] * base_preds["LightGBM"]
        )
        blend_out = val_meta.copy()
        blend_out["pred_diff"] = blend_preds
        records["HybridBlend"].append(blend_out)

    return {name: pd.concat(chunks, ignore_index=True) for name, chunks in records.items()}


def calibrate_oos_series(
    oos_df: pd.DataFrame,
    signal_col: str = "pred_diff",
    val_start_season: int = VAL_START_SEASON,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply expanding out-of-sample Normal CDF and Platt Scaling calibration."""
    clean = oos_df.dropna(subset=[signal_col]).sort_values(
        ["season", "week", "game_id"]
    ).reset_index(drop=True)

    eval_weeks = (
        clean[clean["season"] >= val_start_season][["season", "week"]]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .itertuples(index=False, name=None)
    )

    calibrated_chunks: list[pd.DataFrame] = []
    sigmas: list[float] = []

    for season, week in eval_weeks:
        past_mask = (clean["season"] < season) | (
            (clean["season"] == season) & (clean["week"] < week)
        )
        curr_mask = (clean["season"] == season) & (clean["week"] == week)

        past = clean[past_mask]
        curr = clean[curr_mask].copy()

        past_x = past[signal_col].to_numpy(dtype=np.float64)
        past_y = past["home_win"].to_numpy(dtype=int)
        curr_x = curr[signal_col].to_numpy(dtype=np.float64)

        best_sigma = fit_optimal_sigma(past_x, past_y)
        sigmas.append(best_sigma)

        platt = fit_platt_scaler(past_x, past_y)

        curr["prob_normal"] = np.clip(norm.cdf(curr_x / best_sigma), 1e-6, 1.0 - 1e-6)
        curr["prob_platt"] = np.clip(
            platt.predict_proba(curr_x.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6
        )
        curr["sigma_used"] = best_sigma
        calibrated_chunks.append(curr)

    eval_df = pd.concat(calibrated_chunks, ignore_index=True)
    y_true_margin = eval_df["point_diff"].to_numpy(dtype=np.float64)
    y_true_win = eval_df["home_win"].to_numpy(dtype=int)
    pred_margin = eval_df[signal_col].to_numpy(dtype=np.float64)

    metrics = {
        "n_games": float(len(eval_df)),
        "mae": float(mean_absolute_error(y_true_margin, pred_margin)),
        "acc_normal": float(accuracy_score(y_true_win, (eval_df["prob_normal"] >= 0.5).astype(int))),
        "brier_normal": float(brier_score_loss(y_true_win, eval_df["prob_normal"])),
        "logloss_normal": float(log_loss(y_true_win, eval_df["prob_normal"])),
        "acc_platt": float(accuracy_score(y_true_win, (eval_df["prob_platt"] >= 0.5).astype(int))),
        "brier_platt": float(brier_score_loss(y_true_win, eval_df["prob_platt"])),
        "logloss_platt": float(log_loss(y_true_win, eval_df["prob_platt"])),
        "avg_sigma": float(np.mean(sigmas)),
    }
    return eval_df, metrics


def select_best_configuration(
    summary_metrics: dict[str, dict[str, float]],
) -> tuple[str, str]:
    """Select the winning model and calibration method using Log-Loss and Brier Score."""
    candidates: list[tuple[str, str, float, float]] = []
    for model_name, m in summary_metrics.items():
        candidates.append((model_name, "normal_cdf", m["logloss_normal"], m["brier_normal"]))
        candidates.append((model_name, "platt_scaling", m["logloss_platt"], m["brier_platt"]))

    # Rank by log-loss (primary) and brier score (tie-breaker / combined check)
    ll_sorted = sorted(candidates, key=lambda item: (item[2], item[3]))
    brier_sorted = sorted(candidates, key=lambda item: (item[3], item[2]))

    if ll_sorted[0][:2] == brier_sorted[0][:2]:
        return ll_sorted[0][0], ll_sorted[0][1]

    ll_ranks = {(c[0], c[1]): idx for idx, c in enumerate(ll_sorted)}
    brier_ranks = {(c[0], c[1]): idx for idx, c in enumerate(brier_sorted)}
    best = min(
        candidates,
        key=lambda c: (ll_ranks[(c[0], c[1])] + brier_ranks[(c[0], c[1])], c[2]),
    )
    return best[0], best[1]


def print_comparison_table(
    console: Console,
    summary_metrics: dict[str, dict[str, float]],
    vegas_metrics: dict[str, float],
    winner_model: str,
    winner_calib: str,
) -> None:
    """Render walk-forward evaluation metrics using Rich."""
    n_games = int(vegas_metrics["n_games"])
    table = Table(
        title=f"Validacion Temporal Walk-Forward ({VAL_START_SEASON}-2026, n={n_games} partidos)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Modelo", style="bold")
    table.add_column("MAE (pts)", justify="right")
    table.add_column("Acc (%)", justify="right")
    table.add_column("Brier (Norm)", justify="right")
    table.add_column("LogLoss (Norm)", justify="right")
    table.add_column("Brier (Platt)", justify="right")
    table.add_column("LogLoss (Platt)", justify="right")
    table.add_column("Sigma Prom.", justify="right")

    for name, m in summary_metrics.items():
        tag = f"{name} *" if name == winner_model else name
        style = "green" if name == winner_model else None
        acc = m["acc_normal"] if winner_calib == "normal_cdf" or name != winner_model else m["acc_platt"]
        table.add_row(
            tag,
            f"{m['mae']:.3f}",
            f"{acc * 100:.2f}%",
            f"{m['brier_normal']:.4f}",
            f"{m['logloss_normal']:.4f}",
            f"{m['brier_platt']:.4f}",
            f"{m['logloss_platt']:.4f}",
            f"{m['avg_sigma']:.2f}",
            style=style,
        )

    table.add_section()
    table.add_row(
        "Vegas (spread_line)",
        f"{vegas_metrics['mae']:.3f}",
        f"{vegas_metrics['acc_normal'] * 100:.2f}%",
        f"{vegas_metrics['brier_normal']:.4f}",
        f"{vegas_metrics['logloss_normal']:.4f}",
        f"{vegas_metrics['brier_platt']:.4f}",
        f"{vegas_metrics['logloss_platt']:.4f}",
        f"{vegas_metrics['avg_sigma']:.2f}",
        style="yellow",
    )
    console.print(table)


def main() -> None:
    console = Console()
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)

    console.print(
        f"Dataset cargado: {len(df)} partidos ({df['season'].min()}-{df['season'].max()}), "
        f"{len(FEATURE_COLS)} features."
    )
    console.print(
        f"Ejecutando walk-forward validation (calibracion OOS desde {CALIB_START_SEASON}, "
        f"evaluacion oficial {VAL_START_SEASON}-{df['season'].max()})..."
    )

    oos_predictions = run_walk_forward(df)

    summary_metrics: dict[str, dict[str, float]] = {}
    for model_name, oos_df in oos_predictions.items():
        _, metrics = calibrate_oos_series(
            oos_df, signal_col="pred_diff", val_start_season=VAL_START_SEASON
        )
        summary_metrics[model_name] = metrics

    # Benchmark Vegas spread_line over the exact same OOS schedule
    vegas_base = next(iter(oos_predictions.values()))[
        ["game_id", "season", "week", "point_diff", "home_win", "spread_line"]
    ].copy()
    _, vegas_metrics = calibrate_oos_series(
        vegas_base, signal_col="spread_line", val_start_season=VAL_START_SEASON
    )

    winner_model, winner_calib = select_best_configuration(summary_metrics)
    print_comparison_table(console, summary_metrics, vegas_metrics, winner_model, winner_calib)

    console.print(
        f"\nModelo ganador: [bold green]{winner_model}[/bold green] | "
        f"Calibrador ganador: [bold green]{winner_calib}[/bold green]"
    )

    # Fit final regressor on 100% of historical dataset (clipped target)
    X_full = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_full = np.clip(df["point_diff"].to_numpy(dtype=np.float64), -CLIP_POINTS, CLIP_POINTS)
    final_model = make_model(winner_model)
    final_model.fit(X_full, y_full)

    # Fit final calibrators on all OOS walk-forward predictions (2022-2026)
    winner_oos = oos_predictions[winner_model]
    oos_x = winner_oos["pred_diff"].to_numpy(dtype=np.float64)
    oos_y = winner_oos["home_win"].to_numpy(dtype=int)
    final_sigma = fit_optimal_sigma(oos_x, oos_y)
    final_platt = fit_platt_scaler(oos_x, oos_y)

    last_row = df.iloc[-1]
    artifact = {
        "model": final_model,
        "model_name": winner_model,
        "calibration_method": winner_calib,
        "sigma": final_sigma,
        "platt_model": final_platt,
        "feature_cols": FEATURE_COLS,
        "clip_points": CLIP_POINTS,
        "metrics": summary_metrics,
        "vegas_metrics": vegas_metrics,
        "trained_through": {
            "season": int(last_row["season"]),
            "week": int(last_row["week"]),
            "n_games": int(len(df)),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    console.print(
        f"Artefacto guardado en: {MODEL_PATH} "
        f"(sigma final={final_sigma:.2f}, entrenado hasta {last_row['season']} Sem {last_row['week']})"
    )


if __name__ == "__main__":
    main()
