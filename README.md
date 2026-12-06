# 📦 StockSense — Demand Forecasting for Small E-commerce Sellers

StockSense forecasts SKU-level demand and turns it into a concrete reorder
recommendation, so small Shopify/WooCommerce sellers can stop guessing how
much stock to order. Built and backtested on **real transaction data** —
not synthetic data — from a UK online retailer (541,909 source transactions, UCI
Machine Learning Repository).

**[▶ Live demo](#running-the-demo)** · Upload your own sales CSV or let the app
download the public UCI demo dataset on first launch.

## Why this exists

Most demand-forecasting tools are priced for mid-size operations: established
platforms in this space start at $299–$1,200/month, assuming a dedicated ops
team and multi-channel scale. Meanwhile, most small sellers manage inventory
by gut feeling or a "last month's average" spreadsheet — and it shows: retail
inventory accuracy below 80% is common industry-wide. There's a real gap
between "free guesswork" and "enterprise software," and that gap is where
StockSense sits.

## Does it actually help? (Real backtest results)

I didn't just build a model and assume it works — I backtested it against
the approach most sellers already use, on real held-out historical data,
across **10 real products and 3 independent time windows each** (30
SKU-window backtests total, so results aren't a fluke of one lucky period).

| | Naive baseline<br>(last-month average) | StockSense<br>(Prophet + calibrated safety stock) |
|---|---|---|
| **Forecast error (WAPE)** | 82.8% | 74.8% *(9.9% better, 9/10 SKUs improved)* |
| **Lost sales from stockouts** | £7,972 | £4,899 *(**38.5% reduction**)* |
| **Cash tied up in excess stock** | £10,047 | £11,914 *(18.6% more)* |

![Forecast vs actual demand](assets/forecast_vs_actual.png)
![Business impact comparison](assets/business_impact.png)

**Read the trade-off honestly:** StockSense meaningfully reduces lost sales
from stockouts, at the cost of holding somewhat more safety stock — because
it's calibrated for a 95% service level by default, versus the naive
approach's arbitrary flat buffer. That trade-off is the point: **service
level is a business decision, and StockSense makes it a tunable setting**
(see the app's sidebar) instead of a fixed guess baked into a spreadsheet
formula. A seller who'd rather hold less stock and accept more stockout risk
can dial the service level down; one selling high-margin, hard-to-restock
items can dial it up.

One SKU (`47566`, party bunting — a highly seasonal, low-volume item) got
*worse* forecast accuracy under StockSense. That's included here, not hidden,
because a portfolio project that only shows wins isn't a credible one. Low-
volume, spiky products are a known hard case for any forecasting model with
one year of history, and it's flagged as a real limitation below.

## How it works

1. **`src/data_prep.py`** — cleans raw transaction data (cancellations,
   negative quantities, missing values are real problems in this dataset,
   same as any real order export) into a complete daily demand series per SKU.
2. **`src/forecasting_engine.py`** — `DemandForecaster` wraps Facebook
   Prophet for weekly/yearly seasonality, and converts the forecast into a
   reorder recommendation using proper inventory theory: safety stock =
   `z × daily_σ × √(lead_time)`, where `daily_σ` is estimated from the
   model's own forecast uncertainty — not an arbitrary multiplier.
3. **`src/evaluate_impact.py`** — the backtest harness: naive baseline,
   WAPE accuracy comparison, and a single-cycle inventory simulation that
   translates forecast error into real stockout/excess-cash numbers.
4. **`app.py`** — Streamlit dashboard: upload a CSV, see the forecast, get
   a reorder recommendation, and see the same StockSense-vs-naive comparison
   live on your own data.

## Running the demo

```bash
git clone <this-repo>
cd stocksense
pip install -r requirements.txt
streamlit run app.py
```

On first launch, the app downloads the public UCI Online Retail dataset and
caches a local CSV copy in `data/`. An internet connection is required for
that first download. The raw dataset is not committed to this repository.
After the first download, the demo can use the cached copy. To use your own
data instead, upload a CSV with columns for SKU/product, date, and quantity
sold (column names are matched loosely, so a compatible Shopify/WooCommerce
export can be used without reformatting).

To rerun the backtest after the dataset has been downloaded (or after placing
the UCI CSV at `data/online_retail.csv`):

```bash
cd src
python3 -c "
from data_prep import load_raw_transactions, clean_transactions, get_top_skus
from evaluate_impact import run_portfolio_backtest

df = clean_transactions(load_raw_transactions('../data/online_retail.csv'))
top_skus = get_top_skus(df, n=10)
results = run_portfolio_backtest(df, top_skus['StockCode'].tolist())
print(results)
"
```

## Data source

[Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail),
UCI Machine Learning Repository (Chen, D., 2015, CC BY 4.0). 541,909 real
transactions from a UK-based online gift retailer, Dec 2010–Dec 2011. The
app retrieves the dataset through the `ucimlrepo` package at first launch;
users should retain the UCI attribution when adapting or redistributing it.

## Limitations (honestly stated)

- **One year of history limits yearly-seasonality learning.** The model
  can't reliably distinguish "this SKU always spikes before Christmas" from
  "this SKU happened to spike once" with only one December in the training
  data. A real deployment would improve substantially with 2+ years of history.
- **Low-volume, spiky SKUs are a genuine hard case** (see the `47566`
  result above) — this is a known limitation of most forecasting approaches,
  not specific to this implementation, but worth stating plainly.
- **The inventory simulation is single-cycle**, not a full multi-period
  simulation with rolling reorders. It's a fair, simple way to compare
  ordering policies but a production system would model continuous review.
- **Prices are in GBP** (source dataset currency) — cash figures above are
  illustrative of scale, not literal £ savings for any specific seller.

## Tech stack

Python · pandas · Prophet · scikit-learn · Streamlit · Plotly — no paid
APIs, runs end-to-end from the public dataset with one command.
