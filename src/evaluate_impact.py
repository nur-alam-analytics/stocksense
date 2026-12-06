"""
evaluate_impact.py
-------------------
Backtests StockSense against a naive baseline (the "gut feeling" /
last-month's-average approach most small sellers actually use) on
real historical data, and translates the difference into plain
business terms: forecast accuracy, stockouts avoided, and excess
inventory (cash) avoided.

Two ordering policies are compared, both on equal footing:
  - naive: flat average of the last 28 days, +15% buffer
  - stocksense: Prophet's mean forecast + a properly calibrated
    safety stock (z * daily_sigma * sqrt(lead_time)), using the
    model's own forecast uncertainty rather than a guessed buffer

This file is what proves the tool is worth building, not just that
a model runs — the results are reported honestly, including where
the improvement is modest, not cherry-picked.
"""

import numpy as np
import pandas as pd

from forecasting_engine import DemandForecaster

Z_95 = 1.6449  # z-score for a 95% service level


def naive_forecast(train_y: pd.Series, periods: int, window: int = 28) -> np.ndarray:
    """
    The baseline every small seller actually uses without a tool:
    'reorder based on the recent average.' A flat forecast equal to
    the mean of the last `window` days of known demand.
    """
    recent_avg = train_y.tail(window).mean()
    return np.full(periods, max(recent_avg, 0.0))


def compute_wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Weighted Absolute Percentage Error — more stable than MAPE for
    intermittent/low-volume demand (avoids divide-by-zero on
    zero-demand days), and easier to explain to a non-technical
    audience than RMSE.
    """
    denom = np.sum(np.abs(actual))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(actual - predicted)) / denom)


def _simulate_single_cycle(actual_demand: np.ndarray, order_qty: float) -> dict:
    """
    Simulates one ordering cycle: start with `order_qty` units, deplete
    against real daily demand, track units lost to stockouts and units
    left over (excess/tied-up capital) at the end of the cycle.
    """
    stock = order_qty
    stockout_units = 0.0
    for day_demand in actual_demand:
        if stock >= day_demand:
            stock -= day_demand
        else:
            stockout_units += day_demand - stock
            stock = 0.0
    excess_units = stock
    return {"stockout_units": round(float(stockout_units), 1), "excess_units": round(float(excess_units), 1)}


def backtest_sku(daily_demand: pd.DataFrame, test_days: int = 21, unit_price: float = 1.0) -> dict:
    """
    Splits one SKU's real daily demand into train/test, forecasts the
    test period with both StockSense and the naive baseline, and
    reports accuracy plus a single-cycle inventory simulation for each.
    """
    if len(daily_demand) < test_days + 90:
        raise ValueError("Not enough history for a meaningful backtest (need 90+ train days).")

    train = daily_demand.iloc[:-test_days].reset_index(drop=True)
    test = daily_demand.iloc[-test_days:].reset_index(drop=True)
    actual = test["y"].to_numpy()

    # --- Naive baseline ---
    naive_pred = naive_forecast(train["y"], periods=test_days)
    naive_wape = compute_wape(actual, naive_pred)
    naive_order_qty = naive_pred.sum() * 1.15

    # --- StockSense (Prophet + calibrated safety stock) ---
    forecaster = DemandForecaster()
    forecaster.fit(train)
    fc = forecaster.forecast(periods=test_days)
    mean_pred = fc["yhat"].to_numpy()
    prophet_wape = compute_wape(actual, mean_pred)

    model_z = DemandForecaster._INTERVAL_WIDTH_Z.get(forecaster.model.interval_width, 1.2816)
    daily_sigma = float(((fc["yhat_upper"] - fc["yhat_lower"]) / (2 * model_z)).mean())
    safety_stock = Z_95 * daily_sigma * np.sqrt(test_days)
    stocksense_order_qty = mean_pred.sum() + safety_stock

    naive_sim = _simulate_single_cycle(actual, naive_order_qty)
    stocksense_sim = _simulate_single_cycle(actual, stocksense_order_qty)

    return {
        "test_days": test_days,
        "actual_total_demand": float(actual.sum()),
        "naive_wape": naive_wape,
        "stocksense_wape": prophet_wape,
        "wape_improvement_pct": (
            round((naive_wape - prophet_wape) / naive_wape * 100, 1)
            if np.isfinite(naive_wape) and naive_wape > 0 else float("nan")
        ),
        "naive_order_qty": round(float(naive_order_qty), 1),
        "stocksense_order_qty": round(float(stocksense_order_qty), 1),
        "naive_stockout_units": naive_sim["stockout_units"],
        "stocksense_stockout_units": stocksense_sim["stockout_units"],
        "naive_excess_units": naive_sim["excess_units"],
        "stocksense_excess_units": stocksense_sim["excess_units"],
        "naive_excess_cash": round(naive_sim["excess_units"] * unit_price, 2),
        "stocksense_excess_cash": round(stocksense_sim["excess_units"] * unit_price, 2),
        "naive_lost_sales_cash": round(naive_sim["stockout_units"] * unit_price, 2),
        "stocksense_lost_sales_cash": round(stocksense_sim["stockout_units"] * unit_price, 2),
    }


def backtest_sku_multi_window(
    daily_demand: pd.DataFrame,
    test_days: int = 21,
    n_windows: int = 3,
    unit_price: float = 1.0,
) -> pd.DataFrame:
    """
    Runs backtest_sku across several non-overlapping historical windows
    for one SKU instead of a single cutoff. A single window can land on
    an unusually volatile period (e.g. the pre-Christmas demand spike)
    and give a misleading read on either method — averaging across
    several independent windows is the fair comparison.
    """
    total_days = len(daily_demand)
    min_train = 90
    usable_days = total_days - min_train

    if usable_days < test_days:
        raise ValueError("Not enough history for multi-window backtest.")

    n_windows = min(n_windows, max(1, usable_days // test_days))

    rows = []
    for w in range(n_windows):
        cutoff_from_end = (n_windows - w) * test_days
        window_df = daily_demand.iloc[: total_days - cutoff_from_end + test_days].reset_index(drop=True)
        if len(window_df) < min_train + test_days:
            continue
        try:
            result = backtest_sku(window_df, test_days=test_days, unit_price=unit_price)
            result["window"] = w + 1
            rows.append(result)
        except ValueError:
            continue

    return pd.DataFrame(rows)


def run_portfolio_backtest(
    df: pd.DataFrame,
    stock_codes: list,
    test_days: int = 21,
    n_windows: int = 3,
) -> pd.DataFrame:
    """
    Runs the multi-window backtest across several real SKUs and returns
    one summary row per SKU (averaged across windows) — this is what
    powers the README results table and the dashboard's aggregate
    impact view.
    """
    from data_prep import build_daily_demand

    rows = []
    for code in stock_codes:
        try:
            daily = build_daily_demand(df, code)
            unit_price = df[df["StockCode"] == code]["UnitPrice"].median()
            window_results = backtest_sku_multi_window(
                daily, test_days=test_days, n_windows=n_windows, unit_price=unit_price
            )
            if window_results.empty:
                continue
            numeric_cols = window_results.select_dtypes(include="number").columns.drop("window", errors="ignore")
            avg_result = window_results[numeric_cols].mean().to_dict()
            avg_result["StockCode"] = code
            avg_result["n_windows"] = len(window_results)
            rows.append(avg_result)
        except ValueError:
            continue

    return pd.DataFrame(rows)
