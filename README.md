# E-commerce Sales Forecasting

**Gidion Depari** · [LinkedIn](https://www.linkedin.com/in/gidion2) · [GitHub](https://github.com/Gidion123)

How many orders should a fulfillment team plan for after the December rush? This project compares eight forecasting methods on **178,406 orders** from 2019. The selected Random Forest projected **19,759 orders for January 2020**, or about 637 per day.

![Streamlit dashboard with monthly order volume, Random Forest evaluation metrics and a 31-day forecast control](docs/images/overview.png)

## Run the dashboard

From the project directory, create a dedicated Python 3.11 environment. The requirements pin scikit-learn to the version used to save the model.

```bash
conda create -n portfolio-sales python=3.11 pip -y
conda activate portfolio-sales
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

1. In **Forecast**, keep **2019 orders**, set **Forecast days** to **31** and select **Run forecast**.
2. Review the daily estimates or choose **Download forecast CSV** to export the date, predicted orders and weekday.
3. Open **Model comparison** to switch between validation and test results. **Demand patterns** shows the daily trend, monthly volume and weekday averages.

![January 2020 forecast with 84 days of observed demand and 31 days of predicted orders](docs/images/forecast.png)

The estimated daily volume ranges from 628.6 to 647.3 orders. Each estimate feeds the next prediction, which smooths the forecast over time. The model provides point estimates only. January actuals were unavailable for a full-month evaluation.

## Why Random Forest was selected

The experiment used the first 318 days for training, the next 23 for model selection and the final 24 for testing. **Random Forest had the lowest validation error.** Holt-Winters performed best on the December test window. The model choice stayed fixed after validation.

| Method | Validation MAPE · Nov 15 – Dec 7 | Test MAPE · Dec 8 – 31 |
| --- | ---: | ---: |
| Random Forest | **10.311%** | 3.162% |
| Holt-Winters | 10.411% | **3.003%** |
| SARIMA | 10.519% | 3.156% |
| 7-day moving average | 11.183% | 3.237% |

Mean absolute percentage error (MAPE) measures daily error relative to observed demand. On the test window, Random Forest missed by **25.18 orders per day** on average in absolute terms. Its root mean squared error was **32.00 orders**. These scores describe the December holdout. They do not measure January forecast accuracy or performance on uploaded data.

![All eight models ranked by validation MAPE, with Random Forest narrowly ahead of Holt-Winters](docs/images/comparison.png)

## Try another order history

Choose **Upload CSV** and use **Download sample CSV** for a working 28-day example. The app supports horizons of 1–90 days and requires at least 28 consecutive calendar days.

| Input | Columns | Interpretation |
| --- | --- | --- |
| Daily totals | `date`, `orders` | Use both named columns and one row per date in YYYY-MM-DD format. Include zero-order days. |
| Transactions | `Order Date`, `Order ID` | Count each order ID once per day. Days with no rows count as zero. If IDs are absent, each row counts as an order. |

Use daily totals when possible. There is no need to upload names, addresses or payment details. Uploads supply recent observations to a model fitted on 2019 demand. Validate the model on your own history before using its estimates for staffing or inventory.

## Reproduce the experiment

The [English research notebook](sales_forecasting.ipynb) reproduces the original 27-configuration Random Forest search, evaluates the selected model and checks all 31 January forecasts against the saved model. The [evaluation table](model/evaluation.csv) contains the original validation and test results for all eight methods. The other seven methods are reported from that experiment.

```bash
python -m pip install -r requirements-research.txt
python -m jupyterlab sales_forecasting.ipynb
```

The [daily series](data/daily_orders_2019.csv) contains only dates and order counts. Raw transactions and the original working notebook, which includes address samples, stay outside the public repository. See the [research notes](README_Sales_Forecasting.md) for data preparation, modeling decisions and limitations.

## Code organization and tests

[`app.py`](app.py) configures the page and connects the tabs. The [`ui/`](ui/) package owns Streamlit widgets, session state and charts. The [`lib/`](lib/) package can run without a Streamlit session.

- [Order history](lib/history.py) converts daily totals or transaction lines to a complete daily series.
- [Forecasting](lib/forecasting.py) builds training features and generates recursive predictions using the same lag windows and calendar encodings.
- [Model and export functions](lib/model.py) align shorter histories with the training calendar and round predictions only for the table and CSV.

Run the [test suite](tests/) from the project directory with the app environment active.

```bash
python -m unittest discover -s tests -v
```

The tests compare training and inference features, check transaction counts and reproduce the January forecast with both the full history and the 28-day sample. Streamlit tests check that changing an upload or forecast horizon clears outdated results.
