"""Acquisition-cohort retention from the real order history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Transactions


def cohort_retention(tx: Transactions, last_full_month: str = "2011-11") -> dict:
    """Quarterly acquisition cohorts; retention[m] = share of the cohort ordering in month m after joining."""
    s = tx.sales
    month = s["date"].dt.to_period("M")
    s = s.assign(month=month)
    s = s[s["month"] <= pd.Period(last_full_month)]
    first = s.groupby("customer")["month"].min()
    cohort = first.dt.asfreq("Q").astype(str)
    active = s.drop_duplicates(["customer", "month"])[["customer", "month"]]
    active = active.assign(
        age=(active["month"] - active["customer"].map(first)).apply(lambda d: d.n)
    )
    active["cohort"] = active["customer"].map(cohort)
    horizon = int(active["age"].max())
    last = pd.Period(last_full_month)
    rows = []
    for name, ids in cohort.groupby(cohort):
        members = set(ids.index)
        a = active[active["cohort"] == name]
        size = len(members)
        # a month is observed for the whole cohort only if its latest member's month has passed
        newest = first[list(members)].max()
        observable = (last - newest).n
        curve = []
        for m in range(horizon + 1):
            if m > observable:
                curve.append(None)
            else:
                curve.append(float(a.loc[a["age"] == m, "customer"].nunique() / size))
        rows.append({"cohort": name, "size": size, "retention": curve})
    return {"cohorts": rows, "months": horizon + 1, "last_full_month": last_full_month}


def retention_summary(cohorts: dict, months=(1, 3, 6, 12)) -> dict:
    """Customer-weighted retention at fixed ages, over the cohorts old enough to be observed."""
    out = {}
    for m in months:
        rows = [
            (c["size"], c["retention"][m])
            for c in cohorts["cohorts"]
            if m < len(c["retention"]) and c["retention"][m] is not None
        ]
        if rows:
            sizes = np.array([r[0] for r in rows], float)
            out[str(m)] = float(np.average([r[1] for r in rows], weights=sizes))
    return out
