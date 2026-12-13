"""Explore daily order forecasts and the results of the 2019 model comparison."""

from io import BytesIO

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import paths, theme
from lib.forecasting import recursive_forecast, validate_history
from lib.history import read_history


@st.cache_resource(show_spinner=False)
def load_bundle():
    bundle = joblib.load(paths.MODEL)
    # Serial inference avoids scheduling hundreds of tasks for a single row.
    bundle["model"].set_params(n_jobs=1)
    return bundle


def metrics(items, key):
    with st.container(key=key):
        for column, (label, value) in zip(st.columns(len(items)), items):
            column.metric(label, value)


def line(series, name, color, width=2, markers=False):
    return go.Scatter(
        x=series.index,
        y=series.to_numpy(),
        name=name,
        mode="lines+markers" if markers else "lines",
        line={"color": color, "width": width},
        marker={"size": 5},
        hovertemplate="%{x|%b %d, %Y}<br>%{y:,.1f} orders<extra>%{fullData.name}</extra>",
    )


def show_results(history, predictions):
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

    output = predictions.round(2).rename_axis("date").reset_index()
    output["weekday"] = output["date"].dt.day_name()
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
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


def forecast_panel(bundle, history):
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
            st.error(
                "Choose earlier dates so the forecast stays within the supported calendar range."
            )
            return
        st.caption(
            f"{len(history):,} days of history through {end:%b %d, %Y}   ·   Forecast period from {first:%b %d} to {last:%b %d, %Y}"
        )
    previous = st.session_state.get("forecast")
    if previous and (
        previous[0] != source or not previous[1].equals(history) or len(previous[2]) != horizon
    ):
        st.session_state.pop("forecast")
    if run:
        # Keep the original calendar index when the sample contains only December.
        offset = max(
            0, (history.index[0].date() - pd.Timestamp(bundle["training_start"]).date()).days
        )
        with st.spinner("Forecasting daily orders…"):
            predictions = recursive_forecast(
                bundle["model"], history, horizon, bundle["feature_cols"], offset
            )
        st.session_state.forecast = (source, history, predictions)
    if "forecast" in st.session_state:
        show_results(history, st.session_state.forecast[2])
    else:
        st.caption(
            "The model was fitted on 2019 orders. Uploading a CSV changes the recent history used for prediction and leaves the fitted model unchanged."
        )


def comparison_panel(scores, bundle):
    primary, accent, _ = theme.palette()["series"]
    with st.container(key="ranking"):
        st.subheader("Which model had the lowest error?")
        period = st.radio(
            "Evaluation period",
            ["Validation", "Test"],
            horizontal=True,
            label_visibility="collapsed",
        )
        ranking = scores[scores.period == period].sort_values("mape_percent", ascending=False)
        if period == "Validation":
            st.write(
                "**Nov 15 – Dec 7, 2019** · Random Forest led by 0.10 percentage points over Holt-Winters. This window determined model selection."
            )
        else:
            st.write(
                "**Dec 8 – 31, 2019** · Holt-Winters had the lowest test error. Random Forest remained the model selected during validation."
            )
        labels = ranking.model.str.replace(" (baseline)", "", regex=False)
        fig = go.Figure(
            go.Bar(
                x=ranking.mape_percent,
                y=labels,
                orientation="h",
                texttemplate="%{x:.2f}%",
                textposition="outside",
                cliponaxis=False,
                marker_color=[accent if name == labels.iloc[-1] else primary for name in labels],
                hovertemplate="%{y}<br>MAPE %{x:.4f}%<extra></extra>",
            )
        )
        fig.update_layout(
            bargap=0.34,
            margin_t=5,
            yaxis_showgrid=False,
            xaxis_ticksuffix="%",
            xaxis_range=[0, ranking.mape_percent.max() * 1.32],
        )
        theme.chart(fig, 355)
        st.caption(
            "Mean absolute percentage error (MAPE) measures the average size of a daily error relative to actual orders. Lower is better."
        )
    with st.expander("View all evaluation metrics"):
        st.dataframe(
            ranking.iloc[::-1, 1:].rename(
                columns={"model": "Model", "mape_percent": "MAPE (%)", "mae": "MAE", "rmse": "RMSE"}
            ),
            hide_index=True,
            width="stretch",
        )
    if bundle:
        st.subheader("What influenced the final Random Forest?")
        weights = (
            pd.Series(bundle["model"].feature_importances_, index=bundle["feature_cols"])
            .nlargest(10)
            .sort_values()
        )
        fig = go.Figure(
            go.Bar(
                x=weights.values,
                y=weights.index,
                orientation="h",
                marker_color=primary,
                texttemplate="%{x:.1%}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y} · %{x:.2%}<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis_tickformat=".0%",
            xaxis_range=[0, weights.max() * 1.24],
            yaxis_showgrid=False,
            margin_t=5,
        )
        theme.chart(fig, 365)
        st.caption(
            "These ten features contributed the most to impurity reduction in the model fitted on all of 2019. Importance measures how the trees split the data. It does not establish causation."
        )


def patterns_panel(history):
    if history is None:
        st.info("Restore data/daily_orders_2019.csv to explore historical demand.")
        return
    primary, accent, _ = theme.palette()["series"]
    st.subheader("Daily orders in 2019")
    fig = go.Figure(
        [
            line(history, "Observed", primary, 1),
            line(history.rolling(7).mean(), "7-day average", accent, 2.5),
        ]
    )
    for start, stop, color in [
        ("2019-11-15", "2019-12-08", primary),
        ("2019-12-08", "2020-01-01", accent),
    ]:
        fig.add_vrect(x0=start, x1=stop, fillcolor=color, opacity=0.13, line_width=0, layer="below")
    fig.update_layout(yaxis_title="Orders", xaxis_tickformat="%b", xaxis_showgrid=False)
    theme.chart(fig, 335)
    st.caption(
        "The first 318 days formed the training period. The shaded windows mark validation (Nov 15 – Dec 7) and testing (Dec 8 – 31), in that order."
    )
    monthly = history.resample("MS").sum()
    weekdays = history.groupby(history.index.dayofweek).mean()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Monthly volume")
        fig = go.Figure(
            go.Bar(
                x=monthly.index.strftime("%b"),
                y=monthly,
                marker_color=primary,
                hovertemplate="%{x} · %{y:,.0f} orders<extra></extra>",
            )
        )
        fig.update_layout(margin_t=8, xaxis_showgrid=False, yaxis_title="Orders")
        theme.chart(fig, 275)
        st.write(
            "December recorded **24,004 orders**, about 2.6 times January’s total. One year of observations cannot establish whether that peak repeats."
        )
    with right:
        st.subheader("Average orders by weekday")
        fig = go.Figure(
            go.Bar(
                x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                y=weekdays,
                marker_color=accent,
                hovertemplate="%{x} · %{y:.1f} orders<extra></extra>",
            )
        )
        fig.update_layout(margin_t=8, xaxis_showgrid=False, yaxis_title="Orders per day")
        theme.chart(fig, 275)
        st.write(
            "Daily averages ranged from **484.9 on Fridays** to **491.8 on Tuesdays**. The gap was just 1.4%, with no clear weekend surge."
        )
    with st.expander("Shopping patterns from the transaction analysis"):
        st.markdown("""
- **Product pairs.** Customers bought iPhones with Lightning cables in 1,010 orders and Google phones with USB-C cables in 997. These pairs are candidates for bundle tests.
- **Order timing.** Demand peaked around midday and in the evening. The busiest hour was 7–8 p.m., with 12,377 orders across the year.
- **Geography.** San Francisco led with 42,887 orders. Average order values in the five largest cities were close to $194–$196.
        """)


def main():
    st.set_page_config(
        page_title="Sales forecasting · Gidion Depari",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    bundle = load_bundle() if paths.MODEL.is_file() else None
    history = read_history(pd.read_csv(paths.HISTORY)) if paths.HISTORY.is_file() else None
    if history is not None:
        theme.setup(history)
    else:
        theme.set_chart_defaults()
        st.title("Sales forecasting")
    scores = pd.read_csv(paths.EVALUATION)
    selected = scores[scores.model == "Random Forest (tuned)"].set_index("period")
    st.markdown("**Random Forest**  ·  Historical evaluation on 2019 orders")
    metrics(
        [
            ("Validation MAPE", f"{selected.loc['Validation', 'mape_percent']:.2f}%"),
            ("Test MAPE", f"{selected.loc['Test', 'mape_percent']:.2f}%"),
            ("Test MAE · orders", f"{selected.loc['Test', 'mae']:.2f}"),
            ("Test RMSE · orders", f"{selected.loc['Test', 'rmse']:.2f}"),
        ],
        "summary",
    )
    forecast, models, patterns = st.tabs(["Forecast", "Model comparison", "Demand patterns"])
    with forecast:
        forecast_panel(bundle, history)
    with models:
        comparison_panel(scores, bundle)
    with patterns:
        patterns_panel(history)
    with st.sidebar:
        st.subheader("Research files")
        if paths.NOTEBOOK.is_file():
            st.download_button(
                "Download research notebook",
                paths.NOTEBOOK.read_bytes(),
                paths.NOTEBOOK.name,
                "application/x-ipynb+json",
            )
        if history is not None:
            st.download_button(
                "Download 2019 daily orders",
                paths.HISTORY.read_bytes(),
                paths.HISTORY.name,
                "text/csv",
            )
        st.markdown(
            "**Gidion Depari**  \n[LinkedIn](https://www.linkedin.com/in/gidion2) · [GitHub](https://github.com/Gidion123)"
        )


if __name__ == "__main__":
    main()
