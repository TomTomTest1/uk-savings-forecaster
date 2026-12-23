import numpy as np
import pandas as pd
import pytest

from forecaster import backtest as bt
from forecaster.models import MODELS, SeasonalNaive, SeasonalNaiveGrowth

FAST = {"Seasonal naive": SeasonalNaive, "Seasonal naive + growth": SeasonalNaiveGrowth}


@pytest.fixture
def results(df):
    return bt.run_backtest(df, FAST)


def test_each_origin_only_sees_the_past(df):
    seen = []

    class Spy(SeasonalNaive):
        def fit(self, history):
            seen.append(history.index[-1])
            return super().fit(history)

    results = bt.run_backtest(df, {"spy": Spy}, min_train=110)
    assert seen == list(df.index[109:-1])
    assert (results["origin"] < results["date"]).all()


@pytest.mark.parametrize("name", MODELS)
def test_changing_the_future_does_not_change_a_forecast(df, name):
    altered = df.copy()
    altered.iloc[-1] = [1.0, 19.0]
    original, changed = (
        bt.run_backtest(data, {name: MODELS[name]}, min_train=119) for data in (df, altered)
    )
    assert np.allclose(original["forecast"], changed["forecast"])


def test_accuracy_matches_a_hand_calculation():
    results = pd.DataFrame(
        {"model": "m", "horizon": 1, "actual": [100.0, 200.0], "forecast": [110.0, 200.0]}
    )
    row = bt.accuracy(results).loc[("m", 1)]
    assert row["mape"] == pytest.approx(5.0)
    assert row["rmse"] == pytest.approx(np.sqrt(50))


def test_selection_and_holdout_do_not_overlap(results):
    selection, holdout = bt.split_periods(results, holdout_months=24)
    assert selection["date"].max() <= holdout["origin"].min()


def test_conformal_width():
    errors = pd.Series(np.arange(1, 20) / 100)  # 19 past errors, 1% to 19%
    assert bt.conformal_width(errors, 0.80) == pytest.approx(0.16)
    assert bt.conformal_width(errors, 0.95) == pytest.approx(0.19)
    assert np.isnan(bt.conformal_width(errors.iloc[:10], 0.95))


def test_intervals_use_only_errors_known_at_the_time(results):
    first = bt.add_intervals(results)
    changed = results.copy()
    last = changed["date"].max()
    changed.loc[changed["date"] == last, "error"] = 0.5
    second = bt.add_intervals(changed)
    pd.testing.assert_series_equal(first["upper_80"], second["upper_80"])


def test_forecast_intervals_are_nested(df, results):
    name = "Seasonal naive + growth"
    out = bt.forecast_with_intervals(df, SeasonalNaiveGrowth, name, results)
    assert (out["lower_95"] <= out["lower_80"]).all()
    assert (out["lower_80"] <= out["forecast"]).all()
    assert (out["upper_80"] <= out["upper_95"]).all()


def test_diebold_mariano_detects_a_clearly_worse_model(results):
    p_value = bt.diebold_mariano(results, "Seasonal naive", "Seasonal naive + growth", 1)
    assert p_value < 0.01
