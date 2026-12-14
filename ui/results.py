"""Display and download a completed daily forecast."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib.model import forecast_table
from ui import theme
from ui.components import line, metrics


def show_results(history, predictions) -> None:
    first, last = predictions.index[[0, -1]]
    primary, accent, _ = theme.palette()["series"]
    with st.container(key="results"):
        st.subheader(f"Order forecast · {first:%b %d, %Y} – {last:%b %d, %Y}")
        metrics(
            [
                ("Total orders", f"{predictions.sum():,.0f}"),
                ("Daily average", f"{predictions.mean():,.1f}"),
                ("Lowest day", f"{predictions.min():,.1f}"),
                ("Highest day", f"{predictions.max():,.1f}"),
            ],
            "forecast_metrics",
        )
        recent = history.tail(84)
        fig = go.Figure(
            [line(recent, "Observed", primary), line(predictions, "Forecast", accent, 2.6, True)]
        )
        fig.add_vrect(
            x0=first - pd.Timedelta(hours=12),
            x1=last + pd.Timedelta(hours=12),
            fillcolor=accent,
            opacity=0.07,
            line_width=0,
            layer="below",
        )
        fig.add_vline(
            x=first - pd.Timedelta(hours=12), line_dash="dot", line_width=1, line_color=accent
        )
        fig.update_layout(
            yaxis_title="Orders per day", xaxis_tickformat="%b %d", xaxis_showgrid=False
        )
        theme.chart(fig, 335)
        st.caption(
            f"The chart shows the last {len(recent)} observed days. Each forecast feeds into the next day’s estimate, so errors can accumulate over longer periods."
        )

    output = forecast_table(predictions)
    st.download_button(
        "Download forecast CSV",
        output.to_csv(index=False),
        "sales_forecast.csv",
        "text/csv",
        on_click="ignore",
    )
    with st.expander("Daily forecast and data table"):
        detail = go.Figure(line(predictions, "Forecast", accent, 2.4, True))
        detail.update_layout(
            yaxis_title="Predicted orders", xaxis_tickformat="%b %d", xaxis_showgrid=False
        )
        theme.chart(detail, 280)
        st.dataframe(
            output.rename(
                columns={
                    "date": "Date",
                    "predicted_orders": "Predicted orders",
                    "weekday": "Weekday",
                }
            ),
            hide_index=True,
            width="stretch",
        )
