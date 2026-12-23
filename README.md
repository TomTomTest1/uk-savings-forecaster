# UK household savings forecaster

[![Tests](https://github.com/TomTomTest1/uk-savings-forecaster/actions/workflows/tests.yml/badge.svg)](https://github.com/TomTomTest1/uk-savings-forecaster/actions/workflows/tests.yml)

**How much will UK households hold in bank and building society deposits over the next six months, and how sure can we be?**

**[Open the interactive version](https://tomtomtest1.github.io/uk-savings-forecaster/)** to switch models, replay any past forecast and test Bank Rate changes.

![Six-month forecast](outputs/forecast.png)

## Summary

- With data to October 2026, deposits stood at £2,082bn. The forecast for April 2027 is **£2,132bn**, with an 80% interval of £2,090bn to £2,173bn.
- Over the last three years of back-testing, the chosen model's average error was **0.42%**, against 0.71% for the simple baseline.
- LightGBM looked best at first, then did worse than the simple baseline on later data. It was rejected.
- Bank Rate added little. Its estimated effect cannot be told apart from zero.

These figures come from the saved October 2026 data. The [`forecast` branch](https://github.com/TomTomTest1/uk-savings-forecaster/tree/forecast) holds the latest run.

## Data

Both series come from the [Bank of England database](https://www.bankofengland.co.uk/boeapps/database/).

| Series | What it is | Treatment |
|---|---|---|
| `LPMVVIJ` | Monthly sterling M4 liabilities to households, £m, not seasonally adjusted | Converted to £bn |
| `IUDBEDR` | Official Bank Rate, daily | Last value in each month |

The data starts in January 2010, because the Bank changed how it reports building societies in January 2008 and made further presentation changes in January 2010.

The download is checked for gaps, wrong units and sudden jumps. If anything fails, the run stops. It never falls back to made-up data.

## Method

Five models forecast one to six months ahead:

| Model | Idea |
|---|---|
| Seasonal naive | Repeat the balance from the same month last year |
| Seasonal naive + growth | Start from today's balance and repeat last year's monthly growth. This is the baseline to beat |
| SARIMAX **(chosen)** | Seasonal ARIMA (1,1,1)(0,1,1,12) on log balances, with Bank Rate |
| Prophet | Trend and yearly seasonality on log balances, with Bank Rate |
| LightGBM | Predicts growth, using past growth, Bank Rate and the month. One model per horizon |

LightGBM predicts growth because tree models cannot predict above the highest balance they have seen, and deposits keep rising.

## Validation

**Back-test.** Starting with six years of data, every model is refitted at every month end and forecasts the next six months. It sees only earlier data, and Bank Rate is assumed to stay where it was. Tests confirm that changing the future does not change a past forecast.

**Two periods.** January 2016 to October 2023 was used for the first choice of model. November 2023 to October 2026 was held back to check it.

| Model | Selection RMSE, £bn | Holdout RMSE, £bn | Holdout MAPE |
|---|---|---|---|
| **SARIMAX** | 19.1 | **10.0** | **0.42%** |
| Prophet | 31.6 | 16.1 | 0.66% |
| Seasonal naive + growth | 21.0 | 17.3 | 0.71% |
| LightGBM | **18.2** | 23.2 | 0.94% |
| Seasonal naive | 84.5 | 82.1 | 4.06% |

Each figure averages the six horizons equally.

![Error by horizon](outputs/accuracy.png)

**Model decision.** LightGBM won the selection period by a small margin, but its holdout error was larger than the baseline's. SARIMAX, the runner-up, replaced it. That switch was made after seeing the holdout, so SARIMAX's holdout score is no longer a fully independent test. Forecasts for months after October 2026 will be.

**Is it better than the baseline?** Probably, but the evidence is limited. In the holdout, a Diebold-Mariano test gives p-values of 0.15, 0.05 and 0.17 at one, three and six months ahead.

**Prediction intervals.** Interval widths come from the size of past back-test errors at each horizon (a conformal method), using only errors known at the time. In the holdout, SARIMAX's 80% interval contained the outcome 97.5% of the time, and its 95% interval 100%. Both are too wide, because they still reflect the large errors of 2020 and 2021.

## Assumptions and limitations

- **Bank Rate is held flat.** The scenarios on the interactive page show association in past data, not cause and effect. The effect is not statistically significant (p = 0.50).
- **Revised data.** The back-test uses today's version of the figures. A forecaster at the time would have seen earlier, unrevised numbers.
- **Shocks.** Nothing here could have predicted the jump in saving during the 2020 lockdowns.
- **Overlapping forecasts.** Errors from neighbouring months are related, so there is less independent evidence than the number of forecasts suggests.
- **SARIMAX fit.** The non-seasonal AR and MA terms nearly cancel out, so a simpler version may do as well. The optimiser also stopped before fully converging in about one in six back-test fits checked.
- **Whole market only.** This covers all households together. It says nothing about any one bank or product.

**When to review the model:** if its error is worse than the baseline's over 12 new months, or if fewer than 70% of outcomes fall inside the 80% interval.

## Run it

Needs Python 3.13.

```bash
pip install -r requirements-dev.txt
python main.py              # download the latest data, then run (about a minute)
python main.py --offline    # use the saved data
pytest
```

Results are written to `outputs/`. Open `outputs/index.html` in a browser for the interactive page.

## Automation

- **Tests** run on every push to `main`.
- **Refresh** runs every Wednesday. When the Bank has published new data, it re-runs everything and updates the `forecast` branch, which also serves the interactive page. If a download or test fails, the previous forecast stays in place.

## Layout

```
main.py                   runs the whole pipeline
forecaster/fetch_data.py  download and data checks
forecaster/models.py      the five models
forecaster/backtest.py    back-test, accuracy and intervals
forecaster/plots.py       charts for this page
forecaster/site.py        builds the interactive page from web/template.html
tests/                    automated tests
```
