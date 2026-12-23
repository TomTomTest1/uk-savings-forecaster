"""Build the interactive page. The data is written into the HTML, so it is one file."""

import json
from pathlib import Path

from forecaster import backtest as bt

TEMPLATE = Path(__file__).resolve().parents[1] / "web" / "template.html"
BANDS = ["lower_80", "upper_80", "lower_95", "upper_95"]


def _dates(values) -> list[str]:
    # Month-end points would sit on the axis label of the following month, so show day one.
    return [f"{value:%Y-%m}-01" for value in values]


def _columns(frame, digits=1) -> dict:
    # NaN is not valid JSON, so early months with no interval become null.
    rounded = frame[["forecast", *BANDS]].astype(float).round(digits)
    return {c: [None if v != v else v for v in rounded[c]] for c in rounded}


def build_payload(df, champion, forecasts, results, selection, holdout, scenarios) -> dict:
    """Collect everything the page shows into plain lists and dictionaries."""
    backtest = {}
    for (model, origin), group in results.sort_values("horizon").groupby(["model", "origin"]):
        backtest.setdefault(model, {})[f"{origin:%Y-%m}-01"] = _columns(group)
    accuracy = {}
    for period, data in (("holdout", holdout), ("selection", selection)):
        table = bt.accuracy(data)
        accuracy[period] = {
            "from": f"{data['date'].min():%b %Y}",
            "to": f"{data['date'].max():%b %Y}",
            "rmse": {m: list(table.loc[m, "rmse"].round(2)) for m in forecasts},
            "mape": {m: list(table.loc[m, "mape"].round(3)) for m in forecasts},
        }
    return {
        "champion": champion,
        "history": {
            "dates": _dates(df.index),
            "deposits": list(df["deposits"].round(1)),
            "bank_rate": list(df["bank_rate"]),
        },
        "forecast_dates": _dates(forecasts[champion].index),
        "forecasts": {name: _columns(frame) for name, frame in forecasts.items()},
        "backtest": backtest,
        "accuracy": accuracy,
        "scenarios": scenarios,
    }


def build_page(payload: dict, path: Path) -> None:
    data = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    path.write_text(html, encoding="utf-8")
