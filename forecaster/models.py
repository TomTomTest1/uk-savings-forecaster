"""Forecasting models with one shared interface: fit(history), then predict(steps).

Each model sees only the history it is given, and any model that needs future Bank Rate
assumes it stays at the last known value. That is what a forecaster would have known at
the time, so the back-test cannot leak future information.
"""

import logging
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


def future_index(df: pd.DataFrame, steps: int) -> pd.DatetimeIndex:
    """The month ends that follow the last row of df."""
    return pd.date_range(df.index[-1], periods=steps + 1, freq="ME", name="date")[1:]


class SeasonalNaive:
    """Repeat the value from the same month last year."""

    def fit(self, df: pd.DataFrame) -> "SeasonalNaive":
        self.df = df
        return self

    def predict(self, steps: int) -> pd.Series:
        values = self.df["deposits"].to_numpy()
        return pd.Series(
            [values[-12 + (h % 12)] for h in range(steps)], index=future_index(self.df, steps)
        )


class SeasonalNaiveGrowth:
    """Start from the latest balance and repeat last year's monthly growth.

    Deposits trend upwards, so the plain seasonal naive is always about a year behind.
    This is the tougher baseline, and the one worth beating.
    """

    def fit(self, df: pd.DataFrame) -> "SeasonalNaiveGrowth":
        self.df = df
        return self

    def predict(self, steps: int) -> pd.Series:
        growth = np.log(self.df["deposits"]).diff().to_numpy()
        path = np.cumsum([growth[-12 + (h % 12)] for h in range(steps)])
        return pd.Series(
            self.df["deposits"].iloc[-1] * np.exp(path), index=future_index(self.df, steps)
        )


class Sarimax:
    """Seasonal ARIMA on log deposits, with Bank Rate as a regressor."""

    def fit(self, df: pd.DataFrame) -> "Sarimax":
        self.df = df
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
            self.result = SARIMAX(
                np.log(df["deposits"]),
                exog=df[["bank_rate"]],
                order=(1, 1, 1),
                seasonal_order=(0, 1, 1, 12),
            ).fit(disp=False, maxiter=200)
        return self

    def bank_rate_p_value(self) -> float:
        """How easily the estimated Bank Rate effect could be chance. Above 0.05 is weak."""
        return float(self.result.pvalues["bank_rate"])

    def predict(self, steps: int, rate_change: float = 0.0) -> pd.Series:
        """Forecast with Bank Rate held flat, or moved by rate_change points at once."""
        rate = self.df["bank_rate"].iloc[-1] + rate_change
        forecast = self.result.forecast(steps, exog=np.full((steps, 1), rate))
        return pd.Series(np.exp(forecast.to_numpy()), index=future_index(self.df, steps))


class ProphetModel:
    """Prophet on log deposits, with Bank Rate as a regressor."""

    def fit(self, df: pd.DataFrame) -> "ProphetModel":
        self.df = df
        train = pd.DataFrame(
            {
                "ds": df.index,
                "y": np.log(df["deposits"]).to_numpy(),
                "bank_rate": df["bank_rate"].to_numpy(),
            }
        )
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=0,  # Intervals come from back-test errors instead.
        )
        self.model.add_regressor("bank_rate")
        self.model.fit(train)
        return self

    def predict(self, steps: int) -> pd.Series:
        index = future_index(self.df, steps)
        future = pd.DataFrame({"ds": index, "bank_rate": self.df["bank_rate"].iloc[-1]})
        return pd.Series(np.exp(self.model.predict(future)["yhat"].to_numpy()), index=index)


class LightGBMModel:
    """One LightGBM model per horizon, each predicting growth from today to that month.

    Tree models cannot predict above the largest value they were trained on, so they cannot
    follow a rising balance. Predicting growth avoids that. Predicting each horizon directly
    also avoids feeding the model its own forecasts.
    """

    def __init__(self, max_horizon: int = 6):
        self.max_horizon = max_horizon

    @staticmethod
    def features(df: pd.DataFrame) -> pd.DataFrame:
        log_deposits = np.log(df["deposits"])
        growth = log_deposits.diff()
        out = pd.DataFrame(index=df.index)
        for lag in range(12):
            out[f"growth_lag_{lag}"] = growth.shift(lag)
        out["growth_3m"] = log_deposits.diff(3)
        out["growth_12m"] = log_deposits.diff(12)
        out["bank_rate"] = df["bank_rate"]
        out["rate_change_3m"] = df["bank_rate"].diff(3)
        out["rate_change_12m"] = df["bank_rate"].diff(12)
        out["month"] = df.index.month
        return out

    def fit(self, df: pd.DataFrame) -> "LightGBMModel":
        self.df = df
        features = self.features(df)
        log_deposits = np.log(df["deposits"])
        self.models = {}
        for horizon in range(1, self.max_horizon + 1):
            target = log_deposits.shift(-horizon) - log_deposits
            usable = features.notna().all(axis=1) & target.notna()
            self.models[horizon] = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=7,
                min_child_samples=10,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            ).fit(features[usable], target[usable])
        return self

    def predict(self, steps: int) -> pd.Series:
        if steps > self.max_horizon:
            raise ValueError(f"This model was built for up to {self.max_horizon} months ahead")
        latest = self.features(self.df).iloc[[-1]]
        growth = [self.models[h].predict(latest)[0] for h in range(1, steps + 1)]
        return pd.Series(
            self.df["deposits"].iloc[-1] * np.exp(growth), index=future_index(self.df, steps)
        )


MODELS = {
    "Seasonal naive": SeasonalNaive,
    "Seasonal naive + growth": SeasonalNaiveGrowth,
    "SARIMAX": Sarimax,
    "Prophet": ProphetModel,
    "LightGBM": LightGBMModel,
}
BASELINE = "Seasonal naive + growth"

# Fixed by a person, not re-picked by each weekly run. LightGBM had the lowest error in the
# selection period (to October 2023) but did worse than the baseline in the holdout, so it
# was rejected in favour of the runner-up. The README explains what that means for the results.
CHOSEN_MODEL = "SARIMAX"
