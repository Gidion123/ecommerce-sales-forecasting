"""Read daily targets or derive them from transaction lines."""

import pandas as pd

from lib.forecasting import validate_history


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
        if len(frame.columns) < 2:
            raise ValueError("Use date and orders columns or provide an Order Date column.")
        if {"date", "orders"} <= set(frame):
            frame = frame[["date", "orders"]]
        dates = parse_dates(frame.iloc[:, 0])
        values = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
        history = pd.Series(values.to_numpy(), index=dates)
    return validate_history(history).rename_axis("date").rename("orders")


def parse_dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values.astype(str), format="mixed", errors="coerce")
    if dates.empty or dates.isna().any() or not pd.api.types.is_datetime64_dtype(dates):
        raise ValueError("Provide valid local dates without time zones, preferably YYYY-MM-DD.")
    return dates.dt.normalize()
