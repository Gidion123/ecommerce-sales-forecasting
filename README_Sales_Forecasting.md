# Research notes · Daily order forecasting

[Dashboard and setup](README.md) · [Reproduction notebook](sales_forecasting.ipynb) · [Evaluation results](model/evaluation.csv)

## From transaction lines to daily demand

The source consists of 12 monthly e-commerce exports. Each row represents an item in an order. The target is the number of distinct order IDs on each calendar day. An order for a phone and a cable contributes one order to the forecast.

The source contained 186,850 rows, including blank rows, duplicate lines and repeated headers. Of those, 185,916 rows had valid dates in 2019. Removing duplicate lines left 185,652 rows. Counting unique order IDs per day yielded **178,406 orders across 365 consecutive dates**. The app reads the [daily aggregate](data/daily_orders_2019.csv). It requires no customer identifiers.

To check the aggregate locally with the original exports, place the 12 monthly files in `ecommerce_time_series_analysis/`. Keep any combined file outside that directory. Run this code from the repository root.

```python
from pathlib import Path

import pandas as pd

from lib.history import read_history
from lib.paths import HISTORY

files = sorted(Path("ecommerce_time_series_analysis").glob("sales_data_*.csv"))
assert len(files) == 12
lines = pd.concat(
    [pd.read_csv(path, usecols=["Order Date", "Order ID"], dtype=str) for path in files],
    ignore_index=True,
)
derived = read_history(lines).loc["2019"]
published = read_history(pd.read_csv(HISTORY))
pd.testing.assert_series_equal(derived, published, check_freq=False)
```

## Chronological evaluation

| Stage | Dates in 2019 | History available at the forecast origin | Purpose |
| --- | --- | --- | --- |
| Training | Jan 1 – Nov 14 | 318 days | Fit candidates using 290 supervised rows after warm-up |
| Validation | Nov 15 – Dec 7 | Through Nov 14 | Select settings and rank models across 23 days |
| Test | Dec 8 – 31 | Through Dec 7 | Evaluate the fixed choices across 24 days |
| Final fit | Jan 1 – Dec 31 | 365 days | Fit 337 supervised rows for January forecasting |

The original study compared a last-value baseline, a weekly seasonal baseline, three moving averages (7, 14 and 28 days), Holt-Winters, SARIMA and Random Forest. Each model forecast the entire evaluation window from a fixed starting point. The [score table](model/evaluation.csv) preserves the two original rankings to six decimal places.

| Random Forest evaluation | MAPE | MAE in orders | RMSE in orders |
| --- | ---: | ---: | ---: |
| Validation | 10.3112% | 72.2411 | 105.2162 |
| Test | 3.1615% | 25.1766 | 32.0001 |

Random Forest won validation by 0.0997 percentage points over Holt-Winters. Test demand was higher and more stable than demand during the transition into December. The difference between the two errors reflects different forecast windows and different amounts of training history.

## Reproducing the Random Forest

The search combined 100, 200 or 300 trees, maximum depths of 5, 10 or unlimited, and minimum leaf sizes of 1, 2 or 5. The selected model uses **300 trees, a maximum depth of 5, a minimum leaf size of 2 and random seed 42**.

The [feature functions](lib/forecasting.py) implement the original 18 inputs.

| Group | Definition |
| --- | --- |
| Order history | Counts 1, 7, 14 and 28 days before the target |
| Rolling statistics | Trailing means over 7, 14 and 28 days and a 7-day sample standard deviation |
| Calendar | Day of week, day of month, month, ISO week number and weekend flag |
| Cycles | Sine and cosine pairs for month and day of week |
| Trend | Zero-based position in the supplied history, with an offset for truncated app inputs |

Every rolling statistic ends on the day before the forecast. For reproducibility, validation uses the original post-warm-up target history, starting the recursive index at 290. The test and January runs use the full observed history available at each origin, starting at 341 and 365 respectively. The [companion notebook](sales_forecasting.ipynb) preserves these conventions.

The [saved bundle](model/sales_forecasting_rf_final.joblib) contains the fitted forest, ordered feature names, training dates, model name, evaluation summaries and the last 28 observed days. The app uses this final forest to calculate feature importance. Model importance indicates how the trees partitioned training examples and cannot establish a causal effect.

## Forecasting from the saved model

```python
import joblib
import pandas as pd

from lib import paths
from lib.forecasting import recursive_forecast
from lib.history import read_history

bundle = joblib.load(paths.MODEL)
history = read_history(pd.read_csv(paths.HISTORY))
forecast = recursive_forecast(bundle["model"], history, 31, bundle["feature_cols"])
print(f"{forecast.sum():,.0f} orders across {len(forecast)} days")
```

The forecast loop retains full precision when appending estimates. For the 28-day December sample, the app adds a 337-day offset to continue the original calendar index. This reproduces the full-history prediction even when the daily file is unavailable. The app rounds individual CSV predictions to two decimal places and calculates the summary from unrounded values.

## Interpretation and limits

December averaged about 774 orders per day. The January forecast averaged 637.4, roughly 18% below that peak. A single year offers limited evidence about recurring holiday effects. The model has no inputs for promotions, stock availability or delivery constraints.

As the horizon grows, predicted orders gradually replace actual observations in the lag and rolling features. This produces an increasingly smooth forecast. For operational use, compare multiple rolling forecast origins, check peak-day errors separately and refresh the model as new data arrives.
