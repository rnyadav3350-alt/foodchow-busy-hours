# Restaurant busy-hour forecast

Predicts busy hours for the next 7 days from past order times.

## Run
Needs Python 3.8+. No packages, keys or internet.

    python forecast.py

It uses `orders.csv` (creates it with a fixed random seed if missing) and writes `results.txt`.

In Google Colab: upload `forecast.py` and `orders.csv`, then run `!python forecast.py`.
To use real orders, replace `orders.csv`; it needs an `ordered_at` column like `2026-12-27 20:15:00`,
with opening hours 10:00-22:59 (change `OPEN_HOURS` otherwise).

## Data
8 weeks of **synthetic** orders (2 Nov to 27 Dec 2026, 5,980 orders): lunch and dinner peaks,
busier weekends, random day-to-day noise.

## Method
Forecast = recency-weighted average of the same weekday and hour (each older week counts 80% as much).
"Busy" = at or above the 75th percentile of past hourly counts.

## Test
Each of the last 3 weeks is forecast using only the days before it.

| Model | MAE (orders/hour) | WAPE | Busy precision | Busy recall |
|---|---|---|---|---|
| Weekday + hour | 2.31 | 27.6% | 75.0% | 70.8% |
| Baseline (hour only) | 2.78 | 33.2% | 67.9% | 79.2% |

So the forecast is off by about 2 orders an hour. 3 in 4 hours it calls busy really are busy,
and it catches 7 in 10 busy hours. The simple baseline catches more busy hours but raises more false alarms.

## Limits
- Synthetic data has a clean weekly pattern, so real accuracy will probably be worse.
- Holidays (including New Year's Eve and Day), weather and offers are not modelled.
- Hours with zero orders on a whole day are treated as real zeros, not closures.

## AI use
The code, sample data generator and this README were written with Claude (AI).
