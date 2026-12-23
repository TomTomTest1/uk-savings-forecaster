"""Run the full pipeline: data, back-test, model choice, forecast and report.

python main.py             download the latest data, then run
python main.py --offline   use the saved snapshot in data/
"""

import argparse
import json
from pathlib import Path

from forecaster import backtest as bt
from forecaster.fetch_data import BANK_RATE_CODE, DEPOSITS_CODE, get_historical_data
from forecaster.models import BASELINE, CHOSEN_MODEL, MODELS, Sarimax
from forecaster.plots import plot_accuracy, plot_forecast
from forecaster.site import build_page, build_payload

OUTPUTS = Path(__file__).parent / "outputs"


def markdown_table(frame, index_name) -> str:
    header = [index_name, *frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in frame.iterrows():
        lines.append("| " + " | ".join([str(name), *(str(v) for v in row)]) + " |")
    return "\n".join(lines)


def accuracy_table(period_results):
    overall = bt.overall_accuracy(period_results)
    by_horizon = bt.accuracy(period_results)["rmse"].unstack()
    table = overall[["mape", "rmse"]].join(by_horizon[[1, 3, 6]])
    table.columns = ["MAPE, %", "RMSE, £bn", "RMSE 1m", "RMSE 3m", "RMSE 6m"]
    return table.map("{:.2f}".format)


def scenario_table(df):
    """What SARIMAX says for the last month if Bank Rate moves now and stays there."""
    model = Sarimax().fit(df)
    changes = [step / 4 for step in range(-4, 5)]
    paths = [
        {"change": c, "value": round(float(model.predict(bt.HORIZON, c).iloc[-1]), 1)}
        for c in changes
    ]
    return {"p_value": round(model.bank_rate_p_value(), 3), "paths": paths}


def write_report(df, forecast, champion, selection, holdout, coverage, p_values, scenarios):
    shown = forecast.drop(columns="horizon").map("{:,.0f}".format)
    shown.index = shown.index.strftime("%b %Y")
    shown.columns = ["Forecast", "80% low", "80% high", "95% low", "95% high"]
    cover = coverage.map("{:.1f}".format)
    cover.columns = ["80%: % inside", "80%: width, £bn", "95%: % inside", "95%: width, £bn"]
    p_text = ", ".join(f"{h} month(s): {p:.2f}" for h, p in p_values.items())
    scenario_text = "\n".join(
        f"- {s['change']:+.1f} points: £{s['value']:,.0f}bn"
        for s in scenarios["paths"]
        if s["change"] in (-0.5, 0, 0.5)
    )
    text = f"""# Latest results

Data to **{df.index[-1]:%B %Y}**: deposits £{df["deposits"].iloc[-1]:,.1f}bn, \
Bank Rate {df["bank_rate"].iloc[-1]:.2f}%.
Source: Bank of England series {DEPOSITS_CODE} and {BANK_RATE_CODE}.
This file is written by `main.py`.

## Forecast, £bn ({champion})

{markdown_table(shown, "Month")}

![Forecast](forecast.png)

## Accuracy in the selection period

Months forecast: {selection["date"].min():%b %Y} to {selection["date"].max():%b %Y}. \
Used for the first choice of model.

{markdown_table(accuracy_table(selection), "Model")}

## Accuracy in the holdout

Months forecast: {holdout["date"].min():%b %Y} to {holdout["date"].max():%b %Y}. \
Used to check that choice.

{markdown_table(accuracy_table(holdout), "Model")}

![Accuracy](accuracy.png)

Diebold-Mariano p-values, {champion} against {BASELINE}, holdout: {p_text}.

## Interval coverage in the holdout

{markdown_table(cover, "Model")}

## Bank Rate scenarios

SARIMAX forecast for {forecast.index[-1]:%B %Y} if Bank Rate moves now and stays there. \
These show association in past data, not cause and effect. \
The p-value of the Bank Rate effect is {scenarios["p_value"]:.2f}.

{scenario_text}
"""
    (OUTPUTS / "RESULTS.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use the saved data snapshot")
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)

    df = get_historical_data(offline=args.offline)
    print(f"Data: {df.index[0]:%b %Y} to {df.index[-1]:%b %Y}, {len(df)} months")

    print("Back-testing. This takes a few minutes.")
    results = bt.add_intervals(bt.run_backtest(df, MODELS, n_jobs=-1))
    selection, holdout = bt.split_periods(results)
    champion = CHOSEN_MODEL
    coverage = bt.coverage(holdout)
    p_values = {h: bt.diebold_mariano(holdout, champion, BASELINE, h) for h in (1, 3, 6)}
    forecasts = {
        name: bt.forecast_with_intervals(df, model, name, results) for name, model in MODELS.items()
    }
    forecast = forecasts[champion]
    scenarios = scenario_table(df)

    results.to_csv(OUTPUTS / "backtest.csv", index=False, float_format="%.4f")
    forecast.round(1).to_csv(OUTPUTS / "forecast.csv")
    summary = {
        "data_to": f"{df.index[-1]:%Y-%m-%d}",
        "series": {"deposits": DEPOSITS_CODE, "bank_rate": BANK_RATE_CODE},
        "chosen_model": champion,
        "selection": bt.overall_accuracy(selection).round(3).to_dict("index"),
        "holdout": bt.overall_accuracy(holdout).round(3).to_dict("index"),
        "holdout_coverage": coverage.round(1).to_dict("index"),
        "scenarios_gbp_bn": scenarios,
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    period = f"{holdout['date'].min():%b %Y} to {holdout['date'].max():%b %Y}"
    plot_forecast(df, forecast, champion, OUTPUTS / "forecast.png")
    plot_accuracy(bt.accuracy(holdout), period, OUTPUTS / "accuracy.png")
    write_report(df, forecast, champion, selection, holdout, coverage, p_values, scenarios)
    payload = build_payload(df, champion, forecasts, results, selection, holdout, scenarios)
    build_page(payload, OUTPUTS / "index.html")
    print(f"Chosen model: {champion}")
    print(bt.overall_accuracy(holdout).round(2).to_string())


if __name__ == "__main__":
    main()
