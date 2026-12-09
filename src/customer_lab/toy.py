"""Invented transactions with the real schema, for the smoke run and the tests only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Transactions, clean


def toy_transactions(n_customers: int = 600, seed: int = 0) -> Transactions:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09")
    span = (end - start).days
    rows = []
    for c in range(n_customers):
        join = int(rng.integers(0, span - 30))
        rate = rng.gamma(0.8, 0.04)  # orders per day
        lifetime = rng.exponential(250)
        scale = rng.lognormal(3.2, 0.7)
        day = join
        n = 0
        while day < min(span, join + lifetime) or n == 0:
            for _ in range(int(rng.integers(1, 6))):
                rows.append(
                    (
                        f"{c}-{n}",
                        f"{10000 + int(rng.integers(0, 300))}",
                        int(rng.integers(1, 12)),
                        start + pd.Timedelta(days=int(day), hours=int(rng.integers(8, 17))),
                        round(float(scale * rng.uniform(0.3, 1.5)) / 5, 2) + 0.1,
                        12000 + c,
                        "United Kingdom" if c % 6 else "France",
                    )
                )
            n += 1
            day += rng.exponential(1 / max(rate, 1e-3)) + 1
            if day >= span:
                break
    raw = pd.DataFrame(
        rows,
        columns=[
            "Invoice",
            "StockCode",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country",
        ],
    )
    returns = raw.sample(frac=0.02, random_state=seed).copy()
    returns["Invoice"] = "C" + returns["Invoice"]
    returns["Quantity"] = -returns["Quantity"]
    return clean(pd.concat([raw, returns], ignore_index=True))
