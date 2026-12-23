import json
import re

from forecaster import backtest as bt
from forecaster.models import SeasonalNaive, SeasonalNaiveGrowth
from forecaster.site import build_page, build_payload


def test_page_contains_valid_data(df, tmp_path):
    models = {"Seasonal naive": SeasonalNaive, "Seasonal naive + growth": SeasonalNaiveGrowth}
    results = bt.add_intervals(bt.run_backtest(df, models))
    selection, holdout = bt.split_periods(results, holdout_months=20)
    forecasts = {n: bt.forecast_with_intervals(df, m, n, results) for n, m in models.items()}
    champion = "Seasonal naive + growth"
    payload = build_payload(df, champion, forecasts, results, selection, holdout, {})
    build_page(payload, tmp_path / "index.html")

    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (.*);\n", html).group(1))
    assert data["champion"] == champion
    assert len(data["forecasts"][champion]["forecast"]) == 6
    assert len(data["history"]["dates"]) == len(df)
