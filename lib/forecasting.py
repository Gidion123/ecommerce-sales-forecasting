"""Feature engineering and recursive inference from the 2019 sales experiment."""

import numpy as np
import pandas as pd


def build_forecasting_features(ts_input):
    """Build training rows using only observations before each target date."""
    df_feat = ts_input.to_frame(name="y").copy()

    # Lagged order counts
    for lag in [1, 7, 14, 28]:
        df_feat[f"lag_{lag}"] = df_feat["y"].shift(lag)

    # Shift before rolling to keep the target out of its own features.
    for window in [7, 14, 28]:
        df_feat[f"roll_mean_{window}"] = df_feat["y"].shift(1).rolling(window).mean()
    df_feat["roll_std_7"] = df_feat["y"].shift(1).rolling(7).std()

    # Calendar features
    df_feat["dayofweek"] = df_feat.index.dayofweek
    df_feat["day"] = df_feat.index.day
    df_feat["month"] = df_feat.index.month
    df_feat["weekofyear"] = df_feat.index.isocalendar().week.astype(int)
    df_feat["is_weekend"] = (df_feat.index.dayofweek >= 5).astype(int)

    # Cyclical encodings preserve proximity across calendar boundaries.
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat.index.month / 12)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat.index.month / 12)
    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat.index.dayofweek / 7)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat.index.dayofweek / 7)

    df_feat["time_index"] = np.arange(len(df_feat))

    return df_feat.dropna()


def validate_history(hist):
    """Return a chronological series with a complete 28-day lookback."""
    if isinstance(hist, pd.DataFrame):
        if "y" in hist.columns:
            hist = hist["y"]
        elif hist.shape[1] == 1:
            hist = hist.iloc[:, 0]
        else:
            raise ValueError("Use a single series or a table with a 'y' column.")

    hist = pd.to_numeric(pd.Series(hist), errors="coerce").astype("float64")
    # The saved history uses microseconds while CSV dates use nanoseconds.
    hist.index = pd.to_datetime(hist.index).as_unit("ns").normalize()
    hist = hist.sort_index()

    if hist.index.hasnans or not hist.index.is_unique:
        raise ValueError("Provide one valid date per day and remove duplicate dates.")
    if not np.isfinite(hist).all() or (hist < 0).any():
        raise ValueError("Enter a finite, nonnegative order count for every date.")
    if len(hist) < 28:
        raise ValueError("Provide at least 28 days of history to calculate the longest lag.")
    if not hist.index.equals(pd.date_range(hist.index[0], periods=len(hist), freq="D")):
        raise ValueError("Include every date in the period. Enter zero for days with no orders.")
    return hist


def make_rf_features_from_history(hist, target_date, feature_cols, time_offset=0):
    """Build one row in the feature order stored by the fitted model."""
    target_date = pd.Timestamp(target_date)

    features = {
        "lag_1": float(hist.iloc[-1]),
        "lag_7": float(hist.iloc[-7]),
        "lag_14": float(hist.iloc[-14]),
        "lag_28": float(hist.iloc[-28]),
        "roll_mean_7": float(hist.iloc[-7:].mean()),
        "roll_mean_14": float(hist.iloc[-14:].mean()),
        "roll_mean_28": float(hist.iloc[-28:].mean()),
        "roll_std_7": float(hist.iloc[-7:].std(ddof=1)),
        "dayofweek": int(target_date.dayofweek),
        "day": int(target_date.day),
        "month": int(target_date.month),
        "weekofyear": int(target_date.isocalendar().week),
        "is_weekend": int(target_date.dayofweek >= 5),
        "month_sin": float(np.sin(2 * np.pi * target_date.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * target_date.month / 12)),
        "dow_sin": float(np.sin(2 * np.pi * target_date.dayofweek / 7)),
        "dow_cos": float(np.cos(2 * np.pi * target_date.dayofweek / 7)),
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
    hist = validate_history(ts_hist)
    predictions = []
    dates = pd.date_range(hist.index[-1] + pd.Timedelta(days=1), periods=n_days, freq="D")

    for target_date in dates:
        row = make_rf_features_from_history(hist, target_date, feature_cols, time_offset)
        y_pred = float(np.asarray(model.predict(row)).reshape(-1)[0])
        predictions.append(y_pred)
        hist.loc[target_date] = y_pred

    return pd.Series(predictions, index=dates, name="predicted_orders")
