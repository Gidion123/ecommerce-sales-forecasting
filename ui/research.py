"""Display historical evaluation and observed demand patterns."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import theme
from ui.components import line, metrics


def model_summary(scores) -> None:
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


def comparison_panel(scores, bundle) -> None:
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
        feature_importance(bundle)


def feature_importance(bundle) -> None:
    primary = theme.palette()["series"][0]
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


def patterns_panel(history) -> None:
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
