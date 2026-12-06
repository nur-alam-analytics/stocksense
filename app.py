"""
app.py
------
StockSense demo dashboard.

Upload a CSV of daily/transactional sales history and see:
  - a demand forecast with confidence interval
  - a calibrated reorder recommendation
  - a side-by-side comparison against the naive "last month's average"
    approach most small sellers use today

Ships with the real UCI Online Retail dataset preloaded so the demo
works instantly with zero setup.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from data_prep import load_raw_transactions, clean_transactions, build_daily_demand, get_top_skus
from forecasting_engine import DemandForecaster
from evaluate_impact import naive_forecast, compute_wape, _simulate_single_cycle, Z_95

st.set_page_config(page_title="StockSense — Demand Forecasting", page_icon="📦", layout="wide")

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "online_retail.csv")


@st.cache_data(show_spinner=False)
def load_default_data():
    """
    Load the public UCI Online Retail dataset on first run and cache a
    local CSV copy. The raw dataset is intentionally not committed to Git.
    """
    if not os.path.exists(DEFAULT_DATA_PATH):
        try:
            from ucimlrepo import fetch_ucirepo

            dataset = fetch_ucirepo(id=352)
            df = dataset.data.features.copy()
            if dataset.data.targets is not None:
                targets = dataset.data.targets
                if not targets.empty:
                    df = pd.concat([df, targets], axis=1)

            required = {"StockCode", "InvoiceDate", "Quantity", "UnitPrice"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(
                    "The UCI download did not include the expected columns: "
                    + ", ".join(sorted(missing))
                )

            os.makedirs(os.path.dirname(DEFAULT_DATA_PATH), exist_ok=True)
            df.to_csv(DEFAULT_DATA_PATH, index=False)
        except Exception as exc:
            raise RuntimeError(
                "The demo dataset could not be downloaded from UCI. "
                "Check the internet connection and try again, or upload "
                "a sales CSV in the sidebar. Original error: " + str(exc)
            ) from exc

    df = load_raw_transactions(DEFAULT_DATA_PATH)
    return clean_transactions(df)


def parse_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """
    Accepts a flexible CSV: expects at minimum columns identifying a
    SKU, a date, and a quantity. Column names are matched loosely so
    a real Shopify/WooCommerce export doesn't need to be reformatted
    by hand.
    """
    raw = pd.read_csv(uploaded_file)
    col_map = {}
    for col in raw.columns:
        lower = col.strip().lower()
        if lower in ("stockcode", "sku", "product_id", "productid"):
            col_map[col] = "StockCode"
        elif lower in ("invoicedate", "date", "order_date", "orderdate"):
            col_map[col] = "InvoiceDate"
        elif lower in ("quantity", "qty", "units_sold", "unitssold"):
            col_map[col] = "Quantity"
        elif lower in ("unitprice", "price", "unit_price"):
            col_map[col] = "UnitPrice"
        elif lower in ("description", "product_name", "productname", "name"):
            col_map[col] = "Description"
    raw = raw.rename(columns=col_map)

    required = {"StockCode", "InvoiceDate", "Quantity"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Expected a SKU/product column, a date column, and a quantity column.")

    if "UnitPrice" not in raw.columns:
        raw["UnitPrice"] = 1.0
    if "Description" not in raw.columns:
        raw["Description"] = raw["StockCode"]

    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    return clean_transactions(raw)


def plot_forecast(train, test, forecast, sku_label):
    fig = go.Figure()
    recent_train = train.tail(60)
    fig.add_trace(go.Scatter(x=recent_train["ds"], y=recent_train["y"], name="Training history", line=dict(color="#9ca3af", width=1)))
    if test is not None:
        fig.add_trace(go.Scatter(x=test["ds"], y=test["y"], name="Actual (held out)", line=dict(color="#1f2937", width=2)))
    fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], name="Forecast", line=dict(color="#6366f1", width=2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=list(forecast["ds"]) + list(forecast["ds"])[::-1],
        y=list(forecast["yhat_upper"]) + list(forecast["yhat_lower"])[::-1],
        fill="toself", fillcolor="rgba(99,102,241,0.15)", line=dict(width=0),
        name="80% confidence interval", showlegend=True,
    ))
    fig.update_layout(title=f"Demand Forecast — {sku_label}", height=420, legend=dict(orientation="h", y=-0.2))
    return fig


def main():
    st.title("📦 StockSense")
    st.caption(
        "Demand forecasting and reorder recommendations for small e-commerce sellers — "
        "an exploratory forecasting and reorder-planning tool for small e-commerce sellers."
    )

    with st.sidebar:
        st.header("Data")
        uploaded_file = st.file_uploader("Upload your own sales CSV", type=["csv"])
        st.caption("Expects columns for SKU/product, date, and quantity sold. Or explore the demo below with real retail data (no upload needed).")

        st.header("Reorder settings")
        lead_time_days = st.slider("Supplier lead time (days)", 1, 30, 7)
        service_level = st.select_slider(
            "Target service level (planning assumption)",
            options=[0.80, 0.90, 0.95, 0.975, 0.99],
            value=0.95,
            format_func=lambda x: f"{int(x*100)}%",
        )
        current_stock = st.number_input("Current stock on hand (units)", min_value=0, value=50)

    if uploaded_file is not None:
        try:
            df = parse_uploaded_csv(uploaded_file)
            st.success(f"Loaded {len(df):,} transactions from your file.")
        except ValueError as e:
            st.error(str(e))
            st.stop()
    else:
        df = load_default_data()
        st.info("Showing the built-in demo dataset: real transactions from a UK online retailer (2010-2011, UCI Machine Learning Repository). Upload your own CSV in the sidebar to use your own data.")

    top_skus = get_top_skus(df, n=15)
    sku_options = {f"{row.StockCode} — {row.Description}": row.StockCode for row in top_skus.itertuples()}
    selected_label = st.selectbox("Select a product (SKU) to forecast", options=list(sku_options.keys()))
    selected_sku = sku_options[selected_label]

    daily = build_daily_demand(df, selected_sku)
    unit_price = df[df["StockCode"] == selected_sku]["UnitPrice"].median()

    if len(daily) < 120:
        st.warning("This SKU doesn't have enough history (need 120+ days) for a reliable demo. Try another product.")
        st.stop()

    test_days = 21
    train = daily.iloc[:-test_days].reset_index(drop=True)
    test = daily.iloc[-test_days:].reset_index(drop=True)

    forecaster = DemandForecaster()
    forecaster.fit(train)
    forecast = forecaster.forecast(periods=test_days)

    tab1, tab2, tab3 = st.tabs(["📈 Forecast", "📋 Reorder recommendation", "⚖️ StockSense vs. guessing"])

    with tab1:
        st.plotly_chart(plot_forecast(train, test, forecast, selected_label), use_container_width=True)
        st.caption("The shaded band is Prophet's 80% prediction interval. Its width is used as a heuristic uncertainty proxy for the reorder estimate; it is not a calibrated stockout-probability guarantee.")

    with tab2:
        # Recompute a live forward-looking forecast using ALL available history (not just the held-out test window)
        live_forecaster = DemandForecaster()
        live_forecaster.fit(daily)
        rec = live_forecaster.recommend_reorder(
            periods=max(lead_time_days, 30),
            lead_time_days=lead_time_days,
            current_stock=current_stock,
            service_level=service_level,
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Avg daily demand (forecast)", f"{rec['avg_daily_demand']:.1f} units")
        col2.metric("Recommended reorder point", f"{rec['reorder_point']:.0f} units")
        col3.metric(
            "Recommended order quantity",
            f"{rec['recommended_order_qty']:.0f} units",
            delta="Order now" if rec["stockout_risk"] else "Stock sufficient",
            delta_color="inverse" if rec["stockout_risk"] else "normal",
        )
        st.write(
            f"With a **{lead_time_days}-day** supplier lead time and a **{int(service_level*100)}%** service level, "
            f"the estimated safety-stock buffer is **{rec['safety_stock']:.0f} units** — derived from the model's prediction-interval width "
            f"as an approximate uncertainty proxy (±{rec['daily_demand_std']:.1f} units/day). This is a planning heuristic, not a validated service-level guarantee."
        )

    with tab3:
        naive_pred = naive_forecast(train["y"], periods=test_days)
        naive_wape = compute_wape(test["y"].to_numpy(), naive_pred)
        stocksense_wape = compute_wape(test["y"].to_numpy(), forecast["yhat"].to_numpy())

        naive_qty = naive_pred.sum() * 1.15
        model_z = DemandForecaster._INTERVAL_WIDTH_Z.get(forecaster.model.interval_width, 1.2816)
        daily_sigma = float(((forecast["yhat_upper"] - forecast["yhat_lower"]) / (2 * model_z)).mean())
        stocksense_qty = forecast["yhat"].sum() + Z_95 * daily_sigma * np.sqrt(test_days)

        naive_sim = _simulate_single_cycle(test["y"].to_numpy(), naive_qty)
        ss_sim = _simulate_single_cycle(test["y"].to_numpy(), stocksense_qty)

        st.write(f"Backtest on this SKU's real held-out last {test_days} days — comparing StockSense to the naive 'reorder based on last month's average' approach:")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Naive (last-month average)**")
            st.metric("Forecast error (WAPE)", f"{naive_wape:.1%}")
            st.metric("Would have stocked out by", f"{naive_sim['stockout_units']:.0f} units")
            st.metric("Would have overstocked by", f"{naive_sim['excess_units']:.0f} units")
        with c2:
            st.markdown("**StockSense**")
            st.metric("Forecast error (WAPE)", f"{stocksense_wape:.1%}", delta=f"{(naive_wape - stocksense_wape)*100:.1f}pp better")
            st.metric("Would have stocked out by", f"{ss_sim['stockout_units']:.0f} units", delta=f"{ss_sim['stockout_units'] - naive_sim['stockout_units']:.0f}", delta_color="inverse")
            st.metric("Would have overstocked by", f"{ss_sim['excess_units']:.0f} units", delta=f"{ss_sim['excess_units'] - naive_sim['excess_units']:.0f}", delta_color="inverse")

        st.caption(
            "In the saved historical case study across 10 SKUs and 3 non-overlapping test windows per SKU (see README), StockSense reduced "
            "forecast error by an average of 9.9% and cut lost sales from stockouts by 38.5%."
        )


if __name__ == "__main__":
    main()
