import pandas as pd

from customer_lab.cohorts import cohort_retention, retention_summary
from customer_lab.data import clean


def test_retention_on_a_hand_made_history():
    cols = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    rows = []
    for i, (cust, month) in enumerate(
        [
            (1, "2010-01"),
            (1, "2010-02"),
            (2, "2010-01"),
            (3, "2010-02"),
            (3, "2010-03"),
            (1, "2010-03"),
        ]
    ):
        rows.append(
            (str(i), "85048", 1, pd.Timestamp(month + "-10"), 1.0, float(cust), "United Kingdom")
        )
    tx = clean(pd.DataFrame(rows, columns=cols))
    out = cohort_retention(tx, last_full_month="2010-03")
    c = {r["cohort"]: r for r in out["cohorts"]}["2010Q1"]
    assert c["size"] == 3 and c["retention"][0] == 1.0
    # customers 1 (joined Jan) and 3 (joined Feb) are not all observable at month 2 -> blank
    assert c["retention"][1] == 2 / 3 and c["retention"][2] is None


def test_summary_is_customer_weighted():
    co = {"cohorts": [{"size": 10, "retention": [1, 0.5]}, {"size": 30, "retention": [1, 0.1]}]}
    assert abs(retention_summary(co, months=(1,))["1"] - 0.2) < 1e-12
