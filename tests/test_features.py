"""Check feature parity, calendar alignment and forecast export precision."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from lib import paths
from lib.forecasting import (
    build_forecasting_features,
    make_rf_features_from_history,
    recursive_forecast,
)
from lib.history import read_history
from lib.model import forecast_orders, forecast_table, load_bundle


class FeatureTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily = pd.read_csv(paths.HISTORY)
        cls.history = read_history(cls.daily)
        cls.bundle = load_bundle(paths.MODEL)

    def test_training_and_inference_features_agree(self):
        training = build_forecasting_features(self.history)
        columns = self.bundle["feature_cols"]
        for day in [28, 120, 364]:
            target = self.history.index[day]
            predicted = make_rf_features_from_history(self.history.iloc[:day], target, columns)
            with self.subTest(target=target):
                np.testing.assert_allclose(training.loc[[target], columns], predicted, atol=1e-10)

    def test_sample_alignment_and_export(self):
        predicted = forecast_orders(self.bundle, self.bundle["history_28d"], 31)
        full = forecast_orders(self.bundle, self.history, 31)
        pd.testing.assert_series_equal(full, predicted)
        output = forecast_table(predicted)
        self.assertEqual(output.columns.tolist(), ["date", "predicted_orders", "weekday"])
        self.assertEqual(output.iloc[0].date, "2020-01-01")
        self.assertEqual(output.iloc[0].weekday, "Wednesday")
        self.assertEqual(output.iloc[0].predicted_orders, round(full.iloc[0], 2))
        self.assertEqual(round(predicted.sum()), 19759)

    def test_unrounded_recursion_leaves_history_unchanged(self):
        model = Mock()
        model.predict.side_effect = [[1.23456], [2.34567]]
        original = self.history.copy()
        result = recursive_forecast(model, self.history, 2, ["lag_1"])
        self.assertEqual(model.predict.call_args.args[0].iloc[0, 0], 1.23456)
        self.assertEqual(result.tolist(), [1.23456, 2.34567])
        pd.testing.assert_series_equal(self.history, original)

    def test_unrecognized_schema_and_missing_order_ids(self):
        for frame in [
            self.daily.rename(columns={"orders": "revenue"}),
            self.daily.assign(orders_copy=0).rename(columns={"orders_copy": " Orders "}),
            pd.DataFrame({"Order Date": self.daily.date, "Order ID": ""}),
        ]:
            with self.assertRaises(ValueError):
                read_history(frame)

    def test_invalid_horizon_features_and_predictions(self):
        model = Mock()
        model.predict.return_value = [np.nan]
        for horizon, columns in [
            (0, ["lag_1"]),
            (1.5, ["lag_1"]),
            (1, ["unknown"]),
            (1, ["lag_1"]),
        ]:
            with self.assertRaises(ValueError):
                recursive_forecast(model, self.history, horizon, columns)

    def test_dashboard_without_optional_files(self):
        with (
            patch.object(paths, "HISTORY", paths.ROOT / "missing.csv"),
            patch.object(paths, "EVALUATION", paths.ROOT / "missing.csv"),
        ):
            app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=45).run()
            self.assertFalse(app.exception)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "19,759")

    def test_changed_upload_clears_previous_forecast(self):
        app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=45).run()
        sample = self.daily.tail(28)
        upload = BytesIO(sample.to_csv(index=False).encode())
        with patch("streamlit.file_uploader", return_value=upload):
            app.radio[0].set_value("Upload CSV").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[4].value, "19,759")
        changed = BytesIO(sample.assign(orders=100).to_csv(index=False).encode())
        with patch("streamlit.file_uploader", return_value=changed):
            app.run()
        self.assertFalse(app.exception)
        self.assertNotIn("forecast", app.session_state)
