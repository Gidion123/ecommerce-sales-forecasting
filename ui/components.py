"""Shared metrics and time-series chart traces."""

import plotly.graph_objects as go
import streamlit as st

from lib import paths


def metrics(items, key) -> None:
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


def research_files(history) -> None:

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
