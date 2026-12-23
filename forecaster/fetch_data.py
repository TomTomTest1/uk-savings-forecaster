"""Download household deposits and Bank Rate from the Bank of England database.

If a download fails, this module raises an error. It never substitutes made-up data,
because the scheduled job would then publish invented numbers as a real forecast.
"""

import io
from pathlib import Path

import pandas as pd
import requests

BOE_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"

# Monthly amounts outstanding of M4 liabilities to the household sector,
# sterling millions, not seasonally adjusted.
DEPOSITS_CODE = "LPMVVIJ"
# Official Bank Rate, daily, per cent.
BANK_RATE_CODE = "IUDBEDR"

START_DATE = "01/Jan/2010"
SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "boe_monthly.csv"


class DataError(RuntimeError):
    """The Bank of England data is missing, malformed or implausible."""


def parse_boe_csv(text: str, series_code: str) -> pd.Series:
    """Turn the Bank's CSV response into a series indexed by date."""
    header = text.lstrip().splitlines()[0].strip() if text.strip() else ""
    if header.replace(" ", "") != f"DATE,{series_code}":
        # An unknown code comes back as an HTML error page with status 200,
        # so checking the HTTP status is not enough.
        raise DataError(f"No CSV data for {series_code}. Response began: {header[:80]!r}")
    frame = pd.read_csv(io.StringIO(text.lstrip()), skipinitialspace=True)
    frame.columns = ["date", series_code]
    frame["date"] = pd.to_datetime(frame["date"], format="%d %b %Y")
    return pd.to_numeric(frame.set_index("date")[series_code]).dropna()


def fetch_boe_series(series_code: str, start_date: str = START_DATE) -> pd.Series:
    """Fetch one series, from start_date to the latest available observation."""
    params = {
        "csv.x": "yes",
        "Datefrom": start_date,
        "Dateto": "now",
        "SeriesCodes": series_code,
        "CSVF": "TN",
        "UsingCodes": "Y",
        "VPD": "Y",
        "VFD": "N",
    }
    headers = {"User-Agent": "Mozilla/5.0 (compatible; uk-savings-forecaster)"}
    try:
        response = requests.get(BOE_URL, params=params, headers=headers, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        raise DataError(f"Could not download {series_code}: {error}") from error
    return parse_boe_csv(response.text, series_code)


def combine_monthly(deposits_mn: pd.Series, bank_rate_daily: pd.Series) -> pd.DataFrame:
    """Join the two series at month end. Deposits are converted to £ billions."""
    deposits = (deposits_mn / 1000).resample("ME").last()
    # Bank Rate is only published on working days, so take the last value in each month.
    bank_rate = bank_rate_daily.resample("ME").last()
    df = pd.concat({"deposits": deposits, "bank_rate": bank_rate}, axis=1)
    df = df.loc[deposits.first_valid_index() : deposits.last_valid_index()]
    df.index.name = "date"
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Stop the run if the data has gaps or values that cannot be right."""
    if len(df) < 100:
        raise DataError(f"Expected at least 100 months of data, got {len(df)}")
    expected = pd.date_range(df.index[0], df.index[-1], freq="ME")
    if not df.index.equals(expected) or df.isna().any().any():
        raise DataError("The monthly data has gaps")
    if not df["deposits"].between(500, 10_000).all():
        raise DataError("Deposits are outside £500bn to £10,000bn. Check the units")
    if not df["bank_rate"].between(-1, 20).all():
        raise DataError("Bank Rate is outside -1% to 20%")
    if df["deposits"].pct_change().abs().max() > 0.05:
        raise DataError("Deposits moved more than 5% in a month. Check for a series break")


def get_historical_data(offline: bool = False) -> pd.DataFrame:
    """Return monthly deposits and Bank Rate, live or from the saved snapshot."""
    if offline:
        df = pd.read_csv(SNAPSHOT, parse_dates=["date"], index_col="date")
        df.index.freq = "ME"
        validate(df)
        return df
    df = combine_monthly(fetch_boe_series(DEPOSITS_CODE), fetch_boe_series(BANK_RATE_CODE))
    df.round(3).to_csv(SNAPSHOT)
    return df
