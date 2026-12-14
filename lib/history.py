"""Read daily targets or derive them from transaction lines."""

import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 14, 28)
MIN_HISTORY = max(*LAGS, *WINDOWS)


def read_history(frame: pd.DataFrame) -> pd.Series:
    """Accept a daily CSV or transaction lines with optional order identifiers."""
    frame = frame.dropna(how="all").copy()
    frame.columns = frame.columns.str.strip().str.lower().str.replace("_", " ")
    if not frame.columns.is_unique:
        raise ValueError("Use distinct column names.")
    if "order date" in frame:
        # The monthly exports occasionally repeat their header within the data.
        frame = frame[frame["order date"].astype(str).str.strip().str.lower().ne("order date")]
        dates = parse_dates(frame["order date"])
        if "order id" in frame:
            ids = frame["order id"].astype("string").str.strip()
            if ids.isna().any() or ids.eq("").any():
                raise ValueError("Provide an Order ID for each transaction line.")
            counts = ids.groupby(dates).nunique()
        else:
            counts = dates.value_counts().sort_index()
        # A transaction log has no rows on days with zero orders.
        history = counts.asfreq("D", fill_value=0)
    else:
        if not {"date", "orders"} <= set(frame):
            raise ValueError("Use date and orders columns or provide an Order Date column.")
        dates = parse_dates(frame["date"])
        values = pd.to_numeric(frame["orders"], errors="coerce")
        history = pd.Series(values.to_numpy(), index=dates)
    return validate_history(history).rename_axis("date").rename("orders")


def parse_dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values.astype(str), format="mixed", errors="coerce")
    if dates.empty or dates.isna().any() or not pd.api.types.is_datetime64_dtype(dates):
        raise ValueError("Provide valid local dates without time zones, preferably YYYY-MM-DD.")
    return dates.dt.normalize()


def validate_history(hist: pd.Series | pd.DataFrame) -> pd.Series:
    """Return a chronological series with a complete 28-day lookback."""
    if isinstance(hist, pd.DataFrame):
        if "y" in hist.columns:
            hist = hist["y"]
        elif hist.shape[1] == 1:
            hist = hist.iloc[:, 0]
        else:
            raise ValueError("Use a single series or a table with a 'y' column.")

    hist = pd.to_numeric(pd.Series(hist), errors="coerce").astype("float64")
    # The saved history uses microseconds while CSV dates use nanoseconds.
    hist.index = pd.to_datetime(hist.index).as_unit("ns").normalize()
    hist = hist.sort_index()

    if hist.index.hasnans or not hist.index.is_unique:
        raise ValueError("Provide one valid date per day and remove duplicate dates.")
    if not np.isfinite(hist).all() or (hist < 0).any():
        raise ValueError("Enter a finite, nonnegative order count for every date.")
    if len(hist) < MIN_HISTORY:
        raise ValueError(
            f"Provide at least {MIN_HISTORY} days of history to calculate the longest lag."
        )
    if not hist.index.equals(pd.date_range(hist.index[0], periods=len(hist), freq="D")):
        raise ValueError("Include every date in the period. Enter zero for days with no orders.")
    return hist
