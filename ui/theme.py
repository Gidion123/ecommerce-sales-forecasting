"""Streamlit layout and Plotly styles."""

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

LIGHT = {
    "series": ["#5146be", "#007f77", "#bf662b"],
    "text": "#344469",
    "title": "#0b0b0b",
    "muted": "#53617c",
    "grid": "#dee4f1",
    "axis": "#bbc5db",
}
DARK = {
    "series": ["#b3a8ff", "#55d4bc", "#199e70"],
    "text": "#bbc5db",
    "title": "#ffffff",
    "muted": "#acada8",
    "grid": "#2c2c2a",
    "axis": "#383835",
}


def palette() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def set_chart_defaults() -> None:
    colors = palette()
    axis = {
        "showgrid": True,
        "gridcolor": colors["grid"],
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": colors["axis"],
        "ticks": "outside",
        "tickcolor": colors["axis"],
        "ticklen": 4,
        "tickfont": {"color": colors["muted"], "size": 12},
        "title_font": {"color": colors["text"], "size": 13},
        "automargin": True,
    }
    pio.templates["dashboard"] = go.layout.Template(
        layout=go.Layout(
            colorway=colors["series"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={
                "family": 'system-ui, -apple-system, "Segoe UI", sans-serif',
                "color": colors["text"],
                "size": 13,
            },
            title={
                "font": {"color": colors["title"], "size": 17},
                "x": 0,
                "xanchor": "left",
                "pad": {"b": 12},
            },
            xaxis=axis,
            yaxis=axis,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": colors["text"]},
            },
            margin={"l": 8, "r": 8, "t": 40, "b": 8},
            hoverlabel={"font": {"family": "system-ui, -apple-system, sans-serif", "size": 13}},
        )
    )
    pio.templates.default = "dashboard"


def chart(fig: go.Figure, height: int | None = None, **kw) -> None:

    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False}, **kw)


def setup(history) -> None:
    """Render monthly order counts on a shared zero baseline."""
    set_chart_defaults()
    st.html(Path(__file__).with_name("styles.css"))
    monthly = history.resample("MS").sum()
    bars = []
    for month, count in monthly.items():
        label = month.strftime("%b")
        height = 100 * count / monthly.max()
        bars.append(
            f'<div class="month" title="{label} · {count:,.0f} orders">'
            f'<div><i style="height:{height:.2f}%"></i></div>{label}</div>'
        )
    peak = monthly.idxmax()
    st.html(f"""
        <section class="project-cover">
          <div><p class="credit">E-commerce analytics · Gidion Depari</p>
            <h1>Sales forecasting</h1>
            <p class="summary">Forecast daily orders, compare eight models and explore how demand changed throughout 2019.</p>
          </div>
          <div class="monthly">
            <div class="chart-label"><strong>Monthly orders · 2019</strong>
              <span>Peak · {peak:%b} {monthly.max():,.0f}</span></div>
            <div class="bars" role="img" aria-label="Monthly order counts in 2019. {peak:%B} peaked at {monthly.max():,.0f} orders.">
            {"".join(bars)}
            </div>
          </div>
        </section>
    """)
