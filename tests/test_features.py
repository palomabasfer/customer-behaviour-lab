import numpy as np
import pandas as pd

from customer_lab.data import clean
from customer_lab.features import build_features, log_matrix


def small():
    rows = []

    def add(inv, day, cust, qty, price, stock="85048"):
        rows.append((inv, stock, qty, pd.Timestamp(day), price, float(cust), "United Kingdom"))

    add("1", "2011-01-01 10:00", 1, 2, 10.0)  # 20
    add("2", "2011-02-01 10:00", 1, 1, 30.0, "21730")  # 30
    add("3", "2011-02-01 15:00", 1, 1, 5.0, "21730")  # same day: one visit
    add("4", "2011-07-01 10:00", 1, 4, 10.0)  # holdout, 40
    add("5", "2011-03-01 10:00", 2, 1, 7.0)  # only one old purchase
    add("6", "2011-07-05 10:00", 3, 1, 9.0)  # customer first seen in holdout: excluded
    add("C7", "2011-03-05 10:00", 1, -1, 10.0)
    cols = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    return clean(pd.DataFrame(rows, columns=cols))


def test_features_use_only_the_past_and_outcomes_only_the_future():
    f = build_features(small(), "2011-06-10", 183)
    assert list(f.index) == [1, 2]  # customer 3 is not known at the cutoff
    c = f.loc[1]
    assert c["frequency"] == 3 and c["visits"] == 2 and c["monetary"] == 55
    assert np.isclose(
        c["recency"],
        (pd.Timestamp("2011-06-10") - pd.Timestamp("2011-02-01 15:00")).total_seconds() / 86400,
    )
    assert np.isclose(c["return_share"], 10 / 55) and c["products"] == 2
    assert c["future_revenue"] == 40 and c["future_visits"] == 1 and c["future_active"] == 1
    assert f.loc[2, "future_revenue"] == 0 and f.loc[2, "future_active"] == 0


def test_holdout_window_is_half_open():
    f = build_features(small(), "2011-07-01", 4)
    assert f.loc[1, "future_revenue"] == 40  # the order on the cutoff day counts as future
    assert build_features(small(), "2011-06-10", 10).loc[1, "future_revenue"] == 0


def test_log_matrix_is_standardised(features):
    Z = log_matrix(features)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0, ddof=1), 1)
