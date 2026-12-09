from pathlib import Path

import pandas as pd
import pytest

from customer_lab.data import clean, load_transactions
from customer_lab.data.download import XLSX_SHA256, download_retail


def raw(rows):
    return pd.DataFrame(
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


def test_cleaning_separates_sales_returns_and_junk():
    t = pd.Timestamp("2010-01-05 10:00")
    d = raw(
        [
            ("1", "85048", 2, t, 3.0, 1.0, "United Kingdom"),
            ("1", "85048", 2, t, 3.0, 1.0, "United Kingdom"),  # exact duplicate
            ("2", "POST", 1, t, 18.0, 1.0, "United Kingdom"),  # not a product
            ("3", "21730", 1, t, 5.0, None, "France"),  # no customer
            ("C4", "85048", -1, t, 3.0, 1.0, "United Kingdom"),  # return
            ("5", "21730", 3, t, 0.0, 2.0, "France"),  # free item
        ]
    )
    out = clean(d)
    assert len(out.sales) == 1 and out.sales["revenue"].iloc[0] == 6.0
    assert len(out.returns) == 1 and out.returns["revenue"].iloc[0] == 3.0
    assert out.issues["exact_duplicates_dropped"] == 1 and out.issues["rows_without_customer"] == 1
    assert out.issues["non_product_lines"] == 1 and out.issues["unusable_lines"] == 1


def test_corrupted_download_is_rejected(tmp_path):
    (tmp_path / "online_retail_II.xlsx").write_bytes(b"not the real file")
    with pytest.raises(RuntimeError, match="Checksum"):
        download_retail(tmp_path)
    assert len(XLSX_SHA256) == 64


@pytest.mark.skipif(
    not Path("data/processed/transactions.csv.gz").exists(), reason="run `make data`"
)
def test_real_data():
    tx = load_transactions("data/raw")
    assert 5000 < tx.sales["customer"].nunique() < 6500
    assert tx.sales["date"].min().year == 2009 and tx.sales["date"].max().year == 2011
    assert (tx.sales["revenue"] > 0).all() and (tx.returns["revenue"] > 0).all()
    assert not tx.sales.duplicated(["invoice", "stock", "quantity", "price", "customer"]).all()
