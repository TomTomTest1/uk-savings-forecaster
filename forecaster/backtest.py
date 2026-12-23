"""Expanding-window back-test, accuracy metrics and prediction intervals."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

HORIZON = 6
MIN_TRAIN_MONTHS = 72
HOLDOUT_MONTHS = 36
INTERVAL_LEVELS = (0.80, 0.95)


def _forecast_from(df, models, end, horizon) -> list[tuple]:
    """Fit every model on the first `end` months and pair its forecasts with the outcomes."""
    train, future = df.iloc[:end], df["deposits"].iloc[end : end + horizon]
    rows = []
    for name, model_class in models.items():
        forecast = model_class().fit(train).predict(horizon)
        for step, (date, actual) in enumerate(future.items(), start=1):
            rows.append((name, train.index[-1], date, step, actual, forecast.loc[date]))
    return rows


def run_backtest(df, models, horizon=HORIZON, min_train=MIN_TRAIN_MONTHS, n_jobs=1):
    """Refit every model at every month end and forecast the next `horizon` months.

    Returns one row per model, origin and horizon. Only outcomes already in df are scored.
    """
    batches = Parallel(n_jobs=n_jobs)(
        delayed(_forecast_from)(df, models, end, horizon) for end in range(min_train, len(df))
    )
    columns = ["model", "origin", "date", "horizon", "actual", "forecast"]
    results = pd.DataFrame([row for batch in batches for row in batch], columns=columns)
    # Errors relative to the forecast can be applied straight to a new forecast.
    results["error"] = results["actual"] / results["forecast"] - 1
    return results


def split_periods(results: pd.DataFrame, holdout_months: int = HOLDOUT_MONTHS):
    """Split into a selection period and a later holdout, by the date being forecast.

    Holdout forecasts must also be made after the selection period ends, so that no
    forecast straddles the two.
    """
    cutoff = results["date"].max() - pd.offsets.MonthEnd(holdout_months)
    selection = results[results["date"] <= cutoff]
    holdout = results[results["origin"] >= cutoff]
    return selection, holdout


def accuracy(results: pd.DataFrame) -> pd.DataFrame:
    """MAPE (%) and RMSE (£bn) for each model and horizon."""
    scored = results.assign(
        ape=(results["forecast"] / results["actual"] - 1).abs() * 100,
        sq=(results["forecast"] - results["actual"]) ** 2,
    )
    table = scored.groupby(["model", "horizon"]).agg(
        mape=("ape", "mean"), mse=("sq", "mean"), n=("sq", "size")
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    return table[["mape", "rmse", "n"]]


def overall_accuracy(results: pd.DataFrame) -> pd.DataFrame:
    """Accuracy averaged over the horizons, each horizon counting equally."""
    return accuracy(results)[["mape", "rmse"]].groupby("model").mean().sort_values("rmse")


def conformal_width(errors: pd.Series, level: float) -> float:
    """Half-width that covered `level` of past errors, with the small-sample correction."""
    n = len(errors)
    rank = int(np.ceil((n + 1) * level))
    if rank > n:
        return np.nan  # Too few past errors to support this level.
    return float(np.sort(np.abs(errors))[rank - 1])


def add_intervals(results: pd.DataFrame, levels=INTERVAL_LEVELS) -> pd.DataFrame:
    """Add prediction intervals to each back-test forecast.

    The width uses only errors that were already known on the forecast's origin date, so the
    coverage measured later is a fair test of the method.
    """
    out = results.sort_values(["model", "horizon", "origin"]).reset_index(drop=True)
    for level in levels:
        widths = pd.Series(np.nan, index=out.index)
        for _, group in out.groupby(["model", "horizon"]):
            for row in group.itertuples():
                known = group.loc[group["date"] <= row.origin, "error"]
                widths[row.Index] = conformal_width(known, level)
        tag = round(level * 100)
        out[f"lower_{tag}"] = out["forecast"] * (1 - widths)
        out[f"upper_{tag}"] = out["forecast"] * (1 + widths)
    return out


def coverage(results: pd.DataFrame, levels=INTERVAL_LEVELS) -> pd.DataFrame:
    """Share of outcomes inside each interval, and the average interval width in £bn."""
    rows = {}
    for level in levels:
        tag = round(level * 100)
        valid = results.dropna(subset=[f"lower_{tag}"])
        inside = valid["actual"].between(valid[f"lower_{tag}"], valid[f"upper_{tag}"])
        width = valid[f"upper_{tag}"] - valid[f"lower_{tag}"]
        rows[f"coverage_{tag}"] = inside.groupby(valid["model"]).mean() * 100
        rows[f"width_{tag}"] = width.groupby(valid["model"]).mean()
    return pd.DataFrame(rows)


def diebold_mariano(results: pd.DataFrame, model: str, baseline: str, horizon: int) -> float:
    """Two-sided p-value for equal squared error, with the Harvey small-sample correction."""
    picked = results[results["horizon"] == horizon]
    loss = (
        ((picked["actual"] - picked["forecast"]) ** 2)
        .groupby([picked["model"], picked["origin"]])
        .first()
    )
    diff = (loss[model] - loss[baseline]).to_numpy()
    n = len(diff)
    centred = diff - diff.mean()
    # Forecasts several months ahead overlap, so nearby errors are correlated.
    # Bartlett weights keep the variance estimate positive.
    variance = centred @ centred / n
    for lag in range(1, horizon):
        weight = 1 - lag / horizon
        variance += 2 * weight * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return np.nan
    statistic = diff.mean() / np.sqrt(variance / n)
    statistic *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    return float(2 * stats.t.sf(abs(statistic), df=n - 1))


def forecast_with_intervals(df, model_class, model_name, results, horizon=HORIZON):
    """Refit on all the data and forecast ahead, with intervals from the back-test errors."""
    point = model_class().fit(df).predict(horizon)
    out = pd.DataFrame({"horizon": range(1, horizon + 1), "forecast": point})
    errors = results[results["model"] == model_name].groupby("horizon")["error"]
    for level in INTERVAL_LEVELS:
        tag = round(level * 100)
        width = errors.apply(conformal_width, level=level).to_numpy()
        out[f"lower_{tag}"] = out["forecast"] * (1 - width)
        out[f"upper_{tag}"] = out["forecast"] * (1 + width)
    return out
