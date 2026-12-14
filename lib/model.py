"""Use the fitted Random Forest with the original training calendar."""

from pathlib import Path

import joblib
import pandas as pd

from lib.forecasting import recursive_forecast


def load_bundle(path: Path) -> dict:
    bundle = joblib.load(path)
    # Serial inference avoids scheduling hundreds of tasks for a single row.
    bundle["model"].set_params(n_jobs=1)
    return bundle


def forecast_orders(bundle: dict, history: pd.Series, horizon: int) -> pd.Series:
    """Align a partial history with the training time index before recursive inference."""
    start = pd.Timestamp(bundle["training_start"])
    offset = max(0, (pd.Timestamp(history.index.min()).date() - start.date()).days)
    return recursive_forecast(bundle["model"], history, horizon, bundle["feature_cols"], offset)


def forecast_table(predictions: pd.Series) -> pd.DataFrame:
    """Round only for display and export, preserving the raw recursive estimates."""
    output = predictions.round(2).rename_axis("date").reset_index()
    output["weekday"] = output["date"].dt.day_name()
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
    return output
