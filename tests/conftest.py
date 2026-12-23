"""Test data. These numbers are made up and are only ever used by the tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def df():
    dates = pd.date_range("2010-01-31", periods=120, freq="ME", name="date")
    months = np.arange(120)
    rng = np.random.default_rng(0)
    log_level = np.log(1000) + 0.004 * months + 0.003 * np.sin(2 * np.pi * months / 12)
    deposits = np.exp(log_level + rng.normal(0, 0.0005, 120))
    bank_rate = np.where(months < 60, 0.5, 1.5)
    return pd.DataFrame({"deposits": deposits, "bank_rate": bank_rate}, index=dates)
