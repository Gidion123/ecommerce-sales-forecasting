"""Feature engineering and recursive inference from the 2019 sales experiment."""

import numpy as np
import pandas as pd

from lib.history import LAGS, WINDOWS, validate_history


def _calendar_features(dates: pd.DatetimeIndex | pd.Timestamp) -> dict:
    """Use identical calendar encodings for training rows and one-step predictions."""
    week = dates.isocalendar().week
    weekend = dates.dayofweek >= 5
    return {
        "dayofweek": dates.dayofweek,
        "day": dates.day,
        "month": dates.month,
        "weekofyear": week.astype(int) if isinstance(dates, pd.DatetimeIndex) else int(week),
        "is_weekend": weekend.astype(int) if isinstance(dates, pd.DatetimeIndex) else int(weekend),
        "month_sin": np.sin(2 * np.pi * dates.month / 12),
        "month_cos": np.cos(2 * np.pi * dates.month / 12),
        "dow_sin": np.sin(2 * np.pi * dates.dayofweek / 7),
        "dow_cos": np.cos(2 * np.pi * dates.dayofweek / 7),
    }


def build_forecasting_features(ts_input: pd.Series) -> pd.DataFrame:
    """Build training rows using only observations before each target date."""
    df_feat = ts_input.to_frame(name="y").copy()

    # Lagged order counts
    for lag in LAGS:
        df_feat[f"lag_{lag}"] = df_feat["y"].shift(lag)

    # Shift before rolling to keep the target out of its own features.
    for window in WINDOWS:
        df_feat[f"roll_mean_{window}"] = df_feat["y"].shift(1).rolling(window).mean()
    df_feat["roll_std_7"] = df_feat["y"].shift(1).rolling(7).std()

    for name, values in _calendar_features(df_feat.index).items():
        df_feat[name] = values
    df_feat["time_index"] = np.arange(len(df_feat))

    return df_feat.dropna()


def make_rf_features_from_history(hist, target_date, feature_cols, time_offset=0):
    """Build one row in the feature order stored by the fitted model."""
    target_date = pd.Timestamp(target_date)

    features = {
        **{f"lag_{lag}": float(hist.iloc[-lag]) for lag in LAGS},
        **{f"roll_mean_{window}": float(hist.iloc[-window:].mean()) for window in WINDOWS},
        "roll_std_7": float(hist.iloc[-7:].std(ddof=1)),
        **_calendar_features(target_date),
        "time_index": int(len(hist) + time_offset),
    }

    missing = [c for c in feature_cols if c not in features]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    return pd.DataFrame(
        [[features[c] for c in feature_cols]], columns=feature_cols, index=[target_date]
    )


def recursive_forecast(model, ts_hist, n_days, feature_cols, time_offset=0):
    """Feed each unrounded prediction into the next day's lag and rolling features."""
    if not isinstance(n_days, (int, np.integer)) or n_days < 1:
        raise ValueError("Forecast days must be a positive integer.")
    hist = validate_history(ts_hist)
    predictions = []
    dates = pd.date_range(hist.index[-1] + pd.Timedelta(days=1), periods=n_days, freq="D")

    for target_date in dates:
        row = make_rf_features_from_history(hist, target_date, feature_cols, time_offset)
        y_pred = float(np.asarray(model.predict(row)).reshape(-1)[0])
        if not np.isfinite(y_pred):
            raise ValueError("The model returned a non-finite forecast.")
        predictions.append(y_pred)
        hist.loc[target_date] = y_pred

    return pd.Series(predictions, index=dates, name="predicted_orders")
