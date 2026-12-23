# Latest results

Data to **October 2026**: deposits £2,081.8bn, Bank Rate 3.75%.
Source: Bank of England series LPMVVIJ and IUDBEDR.
This file is written by `main.py`.

## Forecast, £bn (SARIMAX)

| Month | Forecast | 80% low | 80% high | 95% low | 95% high |
|---|---|---|---|---|---|
| Nov 2026 | 2,092 | 2,080 | 2,104 | 2,073 | 2,111 |
| Dec 2026 | 2,103 | 2,088 | 2,118 | 2,071 | 2,135 |
| Jan 2027 | 2,092 | 2,070 | 2,114 | 2,047 | 2,137 |
| Feb 2027 | 2,104 | 2,074 | 2,133 | 2,036 | 2,171 |
| Mar 2027 | 2,119 | 2,084 | 2,154 | 2,045 | 2,193 |
| Apr 2027 | 2,132 | 2,090 | 2,173 | 2,054 | 2,209 |

![Forecast](forecast.png)

## Accuracy in the selection period

Months forecast: Jan 2016 to Oct 2023. Used for the first choice of model.

| Model | MAPE, % | RMSE, £bn | RMSE 1m | RMSE 3m | RMSE 6m |
|---|---|---|---|---|---|
| LightGBM | 0.82 | 18.24 | 6.29 | 15.58 | 30.65 |
| SARIMAX | 0.88 | 19.09 | 7.76 | 16.94 | 29.62 |
| Seasonal naive + growth | 0.98 | 21.02 | 8.46 | 19.09 | 32.29 |
| Prophet | 1.53 | 31.62 | 19.43 | 29.04 | 44.17 |
| Seasonal naive | 4.68 | 84.52 | 83.97 | 84.49 | 84.94 |

## Accuracy in the holdout

Months forecast: Nov 2023 to Oct 2026. Used to check that choice.

| Model | MAPE, % | RMSE, £bn | RMSE 1m | RMSE 3m | RMSE 6m |
|---|---|---|---|---|---|
| SARIMAX | 0.42 | 10.02 | 6.65 | 8.20 | 13.32 |
| Prophet | 0.66 | 16.13 | 12.56 | 15.43 | 19.76 |
| Seasonal naive + growth | 0.71 | 17.28 | 8.06 | 14.75 | 26.77 |
| LightGBM | 0.94 | 23.20 | 7.20 | 19.62 | 39.16 |
| Seasonal naive | 4.06 | 82.11 | 79.44 | 81.64 | 84.59 |

![Accuracy](accuracy.png)

Diebold-Mariano p-values, SARIMAX against Seasonal naive + growth, holdout: 1 month(s): 0.15, 3 month(s): 0.05, 6 month(s): 0.17.

## Interval coverage in the holdout

| Model | 80%: % inside | 80%: width, £bn | 95%: % inside | 95%: width, £bn |
|---|---|---|---|---|
| LightGBM | 73.1 | 51.9 | 99.0 | 105.0 |
| Prophet | 99.5 | 94.0 | 100.0 | 149.1 |
| SARIMAX | 97.5 | 52.4 | 100.0 | 101.2 |
| Seasonal naive | 100.0 | 260.8 | 100.0 | 397.9 |
| Seasonal naive + growth | 87.1 | 60.5 | 100.0 | 107.3 |

## Bank Rate scenarios

SARIMAX forecast for April 2027 if Bank Rate moves now and stays there. These show association in past data, not cause and effect. The p-value of the Bank Rate effect is 0.50.

- -0.5 points: £2,134bn
- +0.0 points: £2,132bn
- +0.5 points: £2,129bn
