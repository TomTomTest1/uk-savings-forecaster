from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from forecaster import fetch_data as fd

GOOD_CSV = "DATE,LPMVVIJ\r\n31 Jan 2024,1800000\r\n29 Feb 2024,1805000\r\n"


def test_parse_keeps_every_row_and_date():
    series = fd.parse_boe_csv(GOOD_CSV, "LPMVVIJ")
    assert list(series) == [1800000, 1805000]
    assert series.index[0] == pd.Timestamp("2024-01-31")


def test_html_error_page_is_rejected():
    with pytest.raises(fd.DataError, match="No CSV data"):
        fd.parse_boe_csv("<html>Invalid series code value supplied</html>", "LPQUDLJ")


def test_failed_download_raises_instead_of_inventing_data():
    with patch.object(fd.requests, "get", side_effect=requests.ConnectionError("offline")):
        with pytest.raises(fd.DataError, match="Could not download"):
            fd.fetch_boe_series("LPMVVIJ")


def test_request_asks_for_the_right_series():
    with patch.object(fd.requests, "get", return_value=Mock(text=GOOD_CSV)) as get:
        fd.fetch_boe_series("LPMVVIJ")
    assert get.call_args.kwargs["params"]["SeriesCodes"] == "LPMVVIJ"


def test_combine_handles_month_ends_that_fall_on_weekends(df):
    working_days = pd.bdate_range("2010-01-01", "2020-01-15")
    combined = fd.combine_monthly(df["deposits"] * 1000, pd.Series(0.5, index=working_days))
    assert len(combined) == len(df)
    assert np.allclose(combined["deposits"], df["deposits"])


@pytest.mark.parametrize("problem", ["gap", "units", "jump"])
def test_bad_data_is_rejected(df, problem):
    if problem == "gap":
        df = df.drop(df.index[50])
    elif problem == "units":
        df["deposits"] *= 1000
    else:
        df.loc[df.index[60] :, "deposits"] *= 1.2
    with pytest.raises(fd.DataError):
        fd.validate(df)


def test_saved_snapshot_is_valid():
    assert len(fd.get_historical_data(offline=True)) >= 100
