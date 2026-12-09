"""Online Retail II: load, clean and cache the transaction table."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

COLUMNS = ["invoice", "stock", "quantity", "date", "price", "customer", "country"]
PRODUCT_CODE = re.compile(r"^\d{5}")  # real products; POST, M, D, BANK CHARGES... are not


@dataclass
class Transactions:
    sales: pd.DataFrame  # one row per product line sold: + revenue
    returns: pd.DataFrame  # credit notes (invoice starting with "C"), revenue is positive
    issues: dict = field(default_factory=dict)  # what the cleaning removed


def clean(raw: pd.DataFrame) -> Transactions:
    """Rename, drop what cannot be analysed per customer, and split sales from returns."""
    d = raw.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock",
            "Quantity": "quantity",
            "InvoiceDate": "date",
            "Price": "price",
            "Customer ID": "customer",
            "Country": "country",
        }
    )[COLUMNS].copy()
    issues = {"rows": len(d)}
    d = d.drop_duplicates()
    issues["exact_duplicates_dropped"] = issues["rows"] - len(d)
    d["invoice"], d["stock"] = d["invoice"].astype(str), d["stock"].astype(str)
    known = d["customer"].notna()
    issues["rows_without_customer"] = int((~known).sum())
    d = d[known].copy()
    d["customer"] = d["customer"].astype(int)
    product = d["stock"].str.match(PRODUCT_CODE)
    issues["non_product_lines"] = int((~product).sum())
    d = d[product]
    d["date"] = pd.to_datetime(d["date"])
    d["revenue"] = d["quantity"] * d["price"]
    credit = d["invoice"].str.startswith("C")
    sales = d[~credit & (d["quantity"] > 0) & (d["price"] > 0)].copy()
    returns = d[credit & (d["quantity"] < 0) & (d["price"] > 0)].copy()
    returns["revenue"] = -returns["revenue"]
    issues["unusable_lines"] = int(len(d) - len(sales) - len(returns))
    issues["customers"] = int(sales["customer"].nunique())
    return Transactions(sales.reset_index(drop=True), returns.reset_index(drop=True), issues)


def _from_excel(path: Path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None)
    first, second = list(sheets.values())
    # The two sheets overlap by a week: keep the first sheet's version of shared invoices.
    second = second[~second["Invoice"].astype(str).isin(set(first["Invoice"].astype(str)))]
    return pd.concat([first, second], ignore_index=True)


def load_transactions(root: str | Path) -> Transactions:
    """Reads data/raw/online_retail_II.xlsx once (about 2 minutes) and caches the raw rows."""
    root = Path(root)
    cache = root.parent / "processed" / "transactions.csv.gz"
    if cache.exists():
        raw = pd.read_csv(
            cache, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str}
        )
    else:
        raw = _from_excel(root / "online_retail_II.xlsx")
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache, index=False)
    return clean(raw)
