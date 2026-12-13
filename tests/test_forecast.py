"""Regression tests for order aggregation, inference and dashboard state."""

import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from lib import paths
from lib.forecasting import recursive_forecast
from lib.history import read_history


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily = pd.read_csv(paths.HISTORY)
        cls.bundle = joblib.load(paths.MODEL)
        cls.bundle["model"].set_params(n_jobs=1)

    def test_transaction_lines(self):
        rows = pd.DataFrame(
            {
                "Order Date": ["Order Date", "2019-01-01 12:00", "2019-01-01 12:00", "2019-01-28"],
                "Order ID": ["Order ID", "001", "001", "002"],
            }
        )
        history = read_history(rows)
        self.assertEqual(len(history), 28)
        self.assertEqual(history.sum(), 2)
        self.assertEqual(history.iloc[1], 0)
        self.assertEqual(read_history(rows[["Order Date"]]).sum(), 3)

    def test_invalid_daily_inputs(self):
        for frame in [
            self.daily.head(27),
            self.daily.drop(index=12),
            pd.concat([self.daily, self.daily.head(1)]),
            self.daily.assign(orders=-1),
            self.daily.assign(orders=np.inf),
            self.daily.assign(date="invalid"),
        ]:
            with self.subTest(length=len(frame)), self.assertRaises(ValueError):
                read_history(frame)

    def test_january_forecast(self):
        history = read_history(self.daily)
        bundle = self.bundle
        self.assertEqual(history.sum(), 178406)
        self.assertEqual(len(history), 365)
        sample = bundle["history_28d"]
        np.testing.assert_array_equal(history.tail(28), sample)
        forecast = recursive_forecast(bundle["model"], history, 31, bundle["feature_cols"])
        offset = (sample.index[0] - pd.Timestamp(bundle["training_start"])).days
        fallback = recursive_forecast(bundle["model"], sample, 31, bundle["feature_cols"], offset)
        np.testing.assert_allclose(fallback, forecast)
        self.assertEqual(round(forecast.sum()), 19759)
        self.assertEqual(round(forecast.mean(), 1), 637.4)
        self.assertEqual(forecast.index[0], pd.Timestamp("2020-01-01"))
        self.assertEqual(forecast.index[-1], pd.Timestamp("2020-01-31"))

    def test_dashboard_inputs_clear_old_predictions(self):
        app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertEqual(app.metric[4].value, "19,759")
        app.radio[1].set_value("Test").run()
        self.assertEqual(len(app.metric), 8)
        app.number_input[0].set_value(1).run()
        self.assertEqual(len(app.metric), 4)
        app.button[0].click().run()
        self.assertEqual(app.metric[4].value, "647")
        app.radio[0].set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        self.assertTrue(app.button[0].disabled)


if __name__ == "__main__":
    unittest.main()
