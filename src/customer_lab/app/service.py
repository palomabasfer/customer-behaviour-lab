"""What the app does, independent of HTTP: look up a customer and explain the model's view of them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .. import segmentation as seg
from ..clv import BGNBD, GammaGamma
from ..config import Config
from ..data import load_transactions
from ..features import LABELS, SEGMENT_FEATURES, build_features, log_matrix


class AppError(ValueError):
    """A problem the user can fix: shown as a message, not a crash."""


class AppService:
    def __init__(self, config: Config, root: Path, factory=None):
        self.root = Path(root)
        self.config = replace(
            config,
            results_dir=str(self.root / config.results_dir),
            data_dir=str(self.root / config.data_dir / "raw"),
        )
        self.factory = factory or (lambda c: load_transactions(c.data_dir))
        self._state = None

    def _ready(self):
        if self._state is None:
            try:
                tx = self.factory(self.config)
            except FileNotFoundError as error:
                raise AppError(
                    "Run `make data benchmark` first: the app needs the dataset."
                ) from error
            c = self.config
            f = build_features(tx, c.cutoff, c.holdout_days)
            Z = log_matrix(f)
            labels = seg.fit_labels(
                "kmeans", f, Z, c.k, c.seed, c.min_cluster_size, c.ae_iterations
            )
            profiles = seg.describe_segments(
                f, pd.DataFrame(Z, columns=SEGMENT_FEATURES, index=f.index), labels
            )
            x, tx_w, T = f["visits"] - 1, f["visit_span_weeks"], f["age_weeks"]
            bg = BGNBD.fit(x, tx_w, T)
            gg = GammaGamma.fit(f["visit_value"], f["visits"])
            weeks = c.holdout_days / 7
            visits = bg.expected_purchases(weeks, x, tx_w, T)
            f = f.assign(
                segment=labels,
                p_alive=bg.probability_alive(x, tx_w, T),
                pred_visits=visits,
                pred_revenue=visits * gg.expected_value(f["visit_value"], f["visits"]),
            )
            monthly = tx.sales.assign(month=tx.sales["date"].dt.to_period("M").astype(str))
            monthly = monthly.groupby(["customer", "month"])["revenue"].sum()
            self._state = {
                "tx": tx,
                "f": f,
                "profiles": {p["segment"]: p for p in profiles},
                "monthly": monthly,
                "weeks": weeks,
            }
        return self._state

    def results(self) -> dict:
        path = Path(self.config.results_dir) / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def meta(self) -> dict:
        return {"cutoff": self.config.cutoff, "holdout_days": self.config.holdout_days}

    def examples(self) -> dict:
        f = self._ready()["f"]
        picks = {
            "Highest predicted value": f["pred_revenue"].idxmax(),
            "Big spender who stopped": f[f["frequency"] >= 5]
            .assign(k=lambda d: d["monetary"] * (1 - d["p_alive"]))["k"]
            .idxmax(),
            "One-time buyer": f[f["frequency"] == 1]["monetary"].idxmax(),
            "Typical customer": (f["pred_revenue"] - f["pred_revenue"].median()).abs().idxmin(),
        }
        return {
            "examples": [{"label": k, "id": int(v)} for k, v in picks.items()],
            "n_customers": len(f),
        }

    def customer(self, customer_id) -> dict:
        state = self._ready()
        f = state["f"]
        try:
            cid = int(customer_id)
        except (TypeError, ValueError) as error:
            raise AppError("A customer id is a number, like 12347.") from error
        if cid not in f.index:
            raise AppError("No customer with that id had an order before the cutoff.")
        row = f.loc[cid]
        profile = state["profiles"][int(row["segment"])]
        series = state["monthly"].loc[cid]
        months = pd.period_range("2009-12", "2011-12", freq="M").astype(str)
        history = [
            {
                "month": m,
                "revenue": float(series.get(m, 0.0)),
                "holdout": m >= self.config.cutoff[:7],
            }
            for m in months
        ]
        return {
            "id": cid,
            "segment": {
                "name": profile["name"],
                "traits": profile["traits"],
                "share": profile["share"],
            },
            "facts": {
                k: float(row[k])
                for k in (
                    "recency",
                    "frequency",
                    "monetary",
                    "basket_value",
                    "products",
                    "return_share",
                    "tenure",
                )
            },
            "labels": {k: LABELS[k] for k in SEGMENT_FEATURES + ["basket_value"]},
            "prediction": {
                "p_alive": float(row["p_alive"]),
                "visits": float(row["pred_visits"]),
                "revenue": float(row["pred_revenue"]),
                "revenue_percentile": float((f["pred_revenue"] < row["pred_revenue"]).mean()),
            },
            "actual": {
                "visits": int(row["future_visits"]),
                "revenue": float(row["future_revenue"]),
            },
            "history": history,
            "cutoff": self.config.cutoff,
            "holdout_days": self.config.holdout_days,
            "country": "United Kingdom" if row["uk"] else "Other",
        }
