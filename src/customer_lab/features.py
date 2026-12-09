"""One row per customer: what is known before the cutoff, and what happens after it."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Transactions

SEGMENT_FEATURES = ["recency", "frequency", "monetary", "products", "return_share", "tenure"]
LOG_FEATURES = ["recency", "frequency", "monetary", "products", "tenure"]
MODEL_FEATURES = SEGMENT_FEATURES + [
    "basket_value",
    "items_per_basket",
    "purchase_rate",
    "uk",
    "q4_share",
]
LABELS = {
    "recency": "Days since last purchase",
    "frequency": "Number of orders",
    "monetary": "Total spend",
    "products": "Distinct products",
    "return_share": "Share returned",
    "tenure": "Days since first purchase",
    "basket_value": "Average order value",
    "items_per_basket": "Items per order",
    "purchase_rate": "Orders per month",
    "uk": "United Kingdom",
    "q4_share": "Share of spend in Oct–Dec",
}


def build_features(tx: Transactions, cutoff: str, holdout_days: int) -> pd.DataFrame:
    """Customers with at least one purchase before `cutoff`; outcomes from the following days."""
    cut = pd.Timestamp(cutoff)
    end = cut + pd.Timedelta(days=holdout_days)
    sales, returns = tx.sales, tx.returns
    past, future = sales[sales["date"] < cut], sales[(sales["date"] >= cut) & (sales["date"] < end)]
    orders = past.groupby(["customer", "invoice"]).agg(
        date=("date", "min"), value=("revenue", "sum"), items=("quantity", "sum")
    )
    g = orders.groupby("customer")
    f = pd.DataFrame(
        {
            "first": g["date"].min(),
            "last": g["date"].max(),
            "frequency": g.size(),
            "monetary": g["value"].sum(),
            "basket_value": g["value"].mean(),
            "items_per_basket": g["items"].mean(),
        }
    )
    f["recency"] = (cut - f["last"]).dt.total_seconds() / 86400
    f["tenure"] = (cut - f["first"]).dt.total_seconds() / 86400
    f["products"] = past.groupby("customer")["stock"].nunique()
    f["purchase_rate"] = f["frequency"] / np.maximum(f["tenure"], 30.0) * 30.4
    spent = past.groupby("customer")["revenue"].sum()
    q4 = past[past["date"].dt.month >= 10].groupby("customer")["revenue"].sum()
    f["q4_share"] = (q4.reindex(f.index).fillna(0) / spent.reindex(f.index)).clip(0, 1)
    credited = returns[returns["date"] < cut].groupby("customer")["revenue"].sum()
    f["return_share"] = (credited.reindex(f.index).fillna(0) / f["monetary"]).clip(0, 1)
    uk = past.groupby("customer")["country"].agg(lambda s: s.iloc[-1] == "United Kingdom")
    f["uk"] = uk.reindex(f.index).astype(float)

    # Purchase days (what the lifetime-value model counts): several invoices on a day are one visit.
    days = past.assign(day=past["date"].dt.normalize()).groupby("customer")["day"]
    f["visits"] = days.nunique()
    f["visit_span_weeks"] = (days.max() - days.min()).dt.days / 7
    f["age_weeks"] = (cut - days.min()).dt.days / 7 + 1 / 7
    f["visit_value"] = (
        past.assign(day=past["date"].dt.normalize())
        .groupby(["customer", "day"])["revenue"]
        .sum()
        .groupby("customer")
        .mean()
    )

    fut_visits = (
        future.assign(day=future["date"].dt.normalize()).groupby("customer")["day"].nunique()
    )
    f["future_visits"] = fut_visits.reindex(f.index).fillna(0).astype(int)
    f["future_revenue"] = future.groupby("customer")["revenue"].sum().reindex(f.index).fillna(0.0)
    f["future_active"] = (f["future_visits"] > 0).astype(int)
    return f.drop(columns=["first", "last"])


def log_matrix(f: pd.DataFrame, columns=SEGMENT_FEATURES) -> np.ndarray:
    """log1p of the right-skewed columns, then standardised: the space where clusters are sought."""
    X = f[columns].copy()
    for c in LOG_FEATURES:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    return ((X - X.mean()) / X.std().replace(0, 1.0)).to_numpy()
