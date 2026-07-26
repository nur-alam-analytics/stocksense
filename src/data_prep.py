"""
data_prep.py
------------
Turns raw UCI Online Retail transaction-level data into clean,
SKU-level daily demand series suitable for forecasting.

This mirrors what a small Shopify/WooCommerce seller's order export
looks like once aggregated: one row per SKU per day, with a Quantity
sold column (0 on days with no sales, not missing).
"""

import pandas as pd


def load_raw_transactions(csv_path: str) -> pd.DataFrame:
    """Load the raw UCI Online Retail CSV."""
    df = pd.read_csv(csv_path, parse_dates=["InvoiceDate"])
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Real-world retail data is messy: cancellations (negative quantity),
    free/zero-price adjustment rows, and missing descriptions. This
    mirrors the cleaning a seller's raw order export genuinely needs.
    """
    df = df.copy()
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    df = df.dropna(subset=["StockCode", "Description"])
    df["StockCode"] = df["StockCode"].astype(str)
    df["Date"] = df["InvoiceDate"].dt.normalize()
    return df


def build_daily_demand(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    """
    Builds a complete daily demand series for one SKU, filling in zero
    for days with no recorded sales (critical for time-series models —
    gaps must be explicit zeros, not missing rows).
    """
    sku_df = df[df["StockCode"] == stock_code]
    daily = sku_df.groupby("Date")["Quantity"].sum().reset_index()
    daily = daily.rename(columns={"Date": "ds", "Quantity": "y"})

    full_range = pd.date_range(daily["ds"].min(), daily["ds"].max(), freq="D")
    daily = daily.set_index("ds").reindex(full_range, fill_value=0)
    daily.index.name = "ds"
    daily = daily.reset_index()
    return daily


def get_top_skus(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Returns the top N SKUs by number of distinct selling days, along
    with their description — these are the most forecast-friendly
    products (enough history to learn a real pattern from).
    """
    daily_counts = (
        df.groupby(["StockCode", "Date"])["Quantity"]
        .sum()
        .reset_index()
        .groupby("StockCode")["Date"]
        .nunique()
        .sort_values(ascending=False)
    )
    top_codes = daily_counts.head(n).index.tolist()

    descriptions = df.drop_duplicates("StockCode").set_index("StockCode")["Description"]
    result = pd.DataFrame({
        "StockCode": top_codes,
        "Description": [descriptions.get(code, "") for code in top_codes],
        "SellingDays": [daily_counts[code] for code in top_codes],
    })
    return result
