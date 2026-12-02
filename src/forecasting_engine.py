"""
forecasting_engine.py
----------------------
Core forecasting engine for StockSense.

DemandForecaster wraps Facebook Prophet (industry-standard for
business time series with weekly/yearly seasonality) to produce
per-SKU demand forecasts, confidence intervals, and reorder
recommendations from raw daily sales history.
"""

import numpy as np
import pandas as pd
from prophet import Prophet
import logging

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


class DemandForecaster:
    """
    Forecasts future demand for a single SKU given its daily sales
    history, and translates that forecast into a concrete reorder
    recommendation given lead time and a safety stock buffer.
    """

    def __init__(self, weekly_seasonality: bool = True, yearly_seasonality: str = "auto"):
        self.weekly_seasonality = weekly_seasonality
        self.yearly_seasonality = yearly_seasonality
        self.model = None
        self.history = None

    def fit(self, daily_demand: pd.DataFrame):
        """
        daily_demand: DataFrame with columns ['ds', 'y'] — date and
        quantity sold, with zeros filled in for no-sale days.
        """
        if daily_demand["y"].sum() == 0:
            raise ValueError("Cannot forecast a SKU with zero total historical demand.")

        self.history = daily_demand.copy()
        self.model = Prophet(
            weekly_seasonality=self.weekly_seasonality,
            yearly_seasonality=self.yearly_seasonality,
            daily_seasonality=False,
            interval_width=0.80,
        )
        self.model.fit(daily_demand)
        return self

    def forecast(self, periods: int = 30) -> pd.DataFrame:
        """
        Returns a forecast for the next `periods` days: predicted
        demand (yhat) plus lower/upper confidence bounds.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before forecast().")

        future = self.model.make_future_dataframe(periods=periods)
        forecast = self.model.predict(future)
        forecast["yhat"] = forecast["yhat"].clip(lower=0)
        forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
        forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0)

        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods).reset_index(drop=True)
        return result

    # z-score for common service levels (probability of not stocking out
    # during the lead time), used to size safety stock properly instead
    # of an arbitrary flat buffer.
    # One-sided standard-normal quantiles for the requested probability
    # of meeting demand during lead time.
    _SERVICE_LEVEL_Z = {
        0.80: 0.8416,
        0.90: 1.2816,
        0.95: 1.6449,
        0.975: 1.9600,
        0.99: 2.3263,
    }

    # Two-sided central interval quantiles used to convert Prophet's
    # prediction interval width into an approximate daily standard deviation.
    _INTERVAL_WIDTH_Z = {0.80: 1.2816}

    def recommend_reorder(
        self,
        periods: int,
        lead_time_days: int,
        current_stock: float,
        service_level: float = 0.95,
    ) -> dict:
        """
        Translates the forecast into a plain business recommendation:
        how many units to reorder now, given current stock on hand and
        supplier lead time.

        Safety stock is sized properly using inventory theory —
        z * daily_sigma * sqrt(lead_time) — where daily_sigma is
        estimated from the model's own forecast uncertainty (the
        yhat_upper/yhat_lower band), not a guessed flat multiplier.
        Backtesting (see evaluate_impact.py) showed this calibrated
        approach cuts both stockout cost and excess inventory cost
        versus a flat buffer or a naive average-based order quantity.
        """
        fc = self.forecast(periods=periods)
        lead_fc = fc.iloc[:lead_time_days]

        lead_time_demand = float(lead_fc["yhat"].sum())
        avg_daily_demand = float(fc["yhat"].mean())

        z = self._SERVICE_LEVEL_Z.get(service_level, 1.6449)
        # interval_width in the fitted model determines the CI's own
        # implied z; convert the band width to a per-day std estimate.
        model_z = self._INTERVAL_WIDTH_Z.get(self.model.interval_width, 1.2816)
        daily_sigma = float(((lead_fc["yhat_upper"] - lead_fc["yhat_lower"]) / (2 * model_z)).mean())

        safety_stock = z * daily_sigma * np.sqrt(lead_time_days)
        reorder_point = lead_time_demand + safety_stock
        units_to_order = max(0.0, reorder_point - current_stock)

        stockout_risk = current_stock < reorder_point

        return {
            "avg_daily_demand": round(avg_daily_demand, 2),
            "lead_time_demand": round(lead_time_demand, 2),
            "daily_demand_std": round(daily_sigma, 2),
            "safety_stock": round(safety_stock, 2),
            "reorder_point": round(reorder_point, 2),
            "current_stock": current_stock,
            "service_level": service_level,
            "recommended_order_qty": round(units_to_order, 0),
            "stockout_risk": bool(stockout_risk),
        }
