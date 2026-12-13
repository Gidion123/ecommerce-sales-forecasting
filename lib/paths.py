"""Resolve project resources independently of the launch directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model" / "sales_forecasting_rf_final.joblib"
EVALUATION = ROOT / "model" / "evaluation.csv"
HISTORY = ROOT / "data" / "daily_orders_2019.csv"
NOTEBOOK = ROOT / "sales_forecasting.ipynb"
