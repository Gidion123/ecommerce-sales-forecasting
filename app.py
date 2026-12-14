"""Explore daily order forecasts and the results of the 2019 model comparison."""

import pandas as pd
import streamlit as st

from lib import paths
from lib.history import read_history
from lib.model import load_bundle
from ui import theme
from ui.components import research_files
from ui.forecast import forecast_panel
from ui.research import comparison_panel, model_summary, patterns_panel

cached_bundle = st.cache_resource(show_spinner=False)(load_bundle)


def main() -> None:
    st.set_page_config(
        page_title="Sales forecasting · Gidion Depari",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    bundle = cached_bundle(paths.MODEL) if paths.MODEL.is_file() else None
    history = read_history(pd.read_csv(paths.HISTORY)) if paths.HISTORY.is_file() else None
    if history is not None:
        theme.setup(history)
    else:
        theme.set_chart_defaults()
        st.title("Sales forecasting")
    scores = pd.read_csv(paths.EVALUATION) if paths.EVALUATION.is_file() else None
    if scores is not None:
        model_summary(scores)
    forecast, models, patterns = st.tabs(["Forecast", "Model comparison", "Demand patterns"])
    with forecast:
        forecast_panel(bundle, history)
    with models:
        if scores is None:
            st.info("Restore model/evaluation.csv to compare the forecasting methods.")
        else:
            comparison_panel(scores, bundle)
    with patterns:
        patterns_panel(history)
    research_files(history)


if __name__ == "__main__":
    main()
