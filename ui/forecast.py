"""Collect forecast inputs and invalidate stale session results."""

from io import BytesIO
from typing import NamedTuple

import pandas as pd
import streamlit as st

from lib.history import read_history, validate_history
from lib.model import forecast_orders
from ui.results import show_results


class ForecastRun(NamedTuple):
    source: str
    history: pd.Series
    predictions: pd.Series

    def matches(self, source: str, history: pd.Series, horizon: int) -> bool:
        return (
            self.source == source
            and self.history.equals(history)
            and len(self.predictions) == horizon
        )


def upload_history(bundle):
    st.write(
        "Upload at least 28 consecutive days. Use **date** and **orders** for daily totals or **Order Date** and **Order ID** for transaction lines."
    )
    st.caption(
        "Transaction dates with no rows count as zero. Without Order ID, each row counts as one order. Only upload data you are authorized to use."
    )
    template = bundle["history_28d"].rename_axis("date").to_csv(header=["orders"])
    st.download_button(
        "Download sample CSV", template, "daily_orders_sample.csv", "text/csv", on_click="ignore"
    )
    file = st.file_uploader("Order history", type="csv")
    if file is None:
        return None
    try:
        return read_history(pd.read_csv(BytesIO(file.getvalue()), dtype=str))
    except (ValueError, OverflowError, TypeError) as error:
        st.error(f"Could not read the CSV. {error}")
        return None


def forecast_panel(bundle, history) -> None:
    if not bundle:
        st.warning("Restore the saved Random Forest model in the model folder to run forecasts.")
        return
    with st.container(border=True, key="controls"):
        st.subheader("Plan daily demand")
        a, b, c = st.columns([2.5, 1, 1], vertical_alignment="bottom")
        source = a.radio("Order history", ["2019 orders", "Upload CSV"], horizontal=True)
        horizon = b.number_input("Forecast days", 1, 90, 31)
        if source == "Upload CSV":
            history = upload_history(bundle)
        elif history is None:
            history = validate_history(bundle["history_28d"])
            st.info(
                "Using the last 28 days saved with the model. Restore the daily CSV to see the full year."
            )
        run = c.button("Run forecast", type="primary", width="stretch", disabled=history is None)
        if history is None:
            st.session_state.pop("forecast", None)
            return
        end = history.index[-1]
        try:
            first = end + pd.Timedelta(days=1)
            last = end + pd.Timedelta(days=horizon)
        except pd.errors.OutOfBoundsDatetime:
            st.session_state.pop("forecast", None)
            st.error(
                "Choose earlier dates so the forecast stays within the supported calendar range."
            )
            return
        st.caption(
            f"{len(history):,} days of history through {end:%b %d, %Y}   ·   Forecast period from {first:%b %d} to {last:%b %d, %Y}"
        )
    previous = st.session_state.get("forecast")
    if previous and not previous.matches(source, history, horizon):
        st.session_state.pop("forecast")
    if run:
        with st.spinner("Forecasting daily orders…"):
            try:
                predictions = forecast_orders(bundle, history, horizon)
            except ValueError as error:
                st.session_state.pop("forecast", None)
                st.error(f"Unable to forecast orders. {error}")
                return
        st.session_state.forecast = ForecastRun(source, history, predictions)
    if "forecast" in st.session_state:
        show_results(history, st.session_state.forecast.predictions)
    else:
        st.caption(
            "The model was fitted on 2019 orders. Uploading a CSV changes the recent history used for prediction and leaves the fitted model unchanged."
        )
