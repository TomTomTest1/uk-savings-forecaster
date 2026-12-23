import numpy as np
import pandas as pd
import pytest

from forecaster.models import MODELS, LightGBMModel, SeasonalNaive, SeasonalNaiveGrowth


@pytest.mark.parametrize("name", MODELS)
def test_forecast_starts_the_month_after_the_data(df, name):
    forecast = MODELS[name]().fit(df).predict(6)
    assert list(forecast.index) == list(pd.date_range("2020-01-31", periods=6, freq="ME"))
    assert np.isfinite(forecast).all()


@pytest.mark.parametrize("name", [n for n in MODELS if n != "Seasonal naive"])
def test_models_follow_a_rising_trend(df, name):
    """The test data grows about 2.4% in six months. Each forecast should be close."""
    forecast = MODELS[name]().fit(df).predict(6)
    growth = forecast.iloc[-1] / df["deposits"].iloc[-1] - 1
    assert 0.01 < growth < 0.04


def test_seasonal_naive_repeats_last_year(df):
    forecast = SeasonalNaive().fit(df).predict(3)
    assert list(forecast) == list(df["deposits"].iloc[-12:-9])


def test_growth_baseline_first_step(df):
    values = df["deposits"].to_numpy()
    forecast = SeasonalNaiveGrowth().fit(df).predict(1)
    assert forecast.iloc[0] == pytest.approx(values[-1] * values[-12] / values[-13])


def test_lightgbm_features_do_not_see_the_future(df):
    cut = 100
    full = LightGBMModel.features(df).iloc[:cut]
    pd.testing.assert_frame_equal(full, LightGBMModel.features(df.iloc[:cut]), check_freq=False)


def test_lightgbm_refuses_horizons_it_was_not_trained_for(df):
    with pytest.raises(ValueError):
        LightGBMModel(max_horizon=3).fit(df).predict(4)
