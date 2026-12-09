"""The three experiments: segmentation, lifetime value and cohorts."""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

from . import segmentation as seg
from .clv import BGNBD, GammaGamma
from .cohorts import cohort_retention, retention_summary
from .config import Config
from .data import Transactions
from .features import MODEL_FEATURES, SEGMENT_FEATURES, log_matrix
from .statistics import benjamini_hochberg, interval_of, resamples, two_sided_p

log = logging.getLogger(__name__)


def weights_from(idx: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(idx, minlength=n).astype(float)


# ------------------------------------------------------------------ segmentation
def run_segmentation(config: Config, f: pd.DataFrame, small: bool = False) -> dict:
    Z = log_matrix(f)
    Zdf = pd.DataFrame(Z, columns=SEGMENT_FEATURES, index=f.index)
    y = np.log1p(f["future_revenue"].to_numpy())
    repeats = 3 if small else config.stability_repeats
    draws = 100 if small else config.n_bootstrap
    boots = [weights_from(i, len(f)) for i in resamples(len(f), draws, config.seed)]
    labels, rows = {}, {}
    for m in seg.METHODS:
        log.info("segmentation: %s", m)
        lab = seg.fit_labels(
            m, f, Z, config.k, config.seed, config.min_cluster_size, config.ae_iterations
        )
        labels[m] = lab
        stab = seg.stability(
            m, f, Z, config.k, repeats, config.seed, config.min_cluster_size, config.ae_iterations
        )
        eta_draws = [seg.eta_squared(y, lab, w) for w in boots]
        rows[m] = {
            "name": seg.NAMES[m],
            "n_segments": int(len(set(lab)) - (1 if -1 in lab else 0)),
            "noise_share": float((lab == -1).mean()),
            "silhouette": seg.silhouette(Z, lab, config.seed),
            "stability_ari": interval_of(stab),
            "eta2": {"point": seg.eta_squared(y, lab), **interval_of(eta_draws)},
            "concentration": seg.value_concentration(f, lab),
            "_draws": eta_draws,
        }
    paired = []
    for m in seg.METHODS:
        if m == "rfm_rule":
            continue
        diff = np.array(rows[m]["_draws"]) - np.array(rows["rfm_rule"]["_draws"])
        paired.append({"a": m, "b": "rfm_rule", **interval_of(diff), "p": two_sided_p(diff)})
    for p, adj in zip(paired, benjamini_hochberg([p["p"] for p in paired])):
        p["p_adjusted"] = adj
    for r in rows.values():
        r.pop("_draws")

    sweep = []
    for k in config.k_range[:3] if small else config.k_range:
        lab = seg.fit_labels(
            "kmeans", f, Z, k, config.seed, config.min_cluster_size, config.ae_iterations
        )
        sweep.append(
            {
                "k": k,
                "silhouette": seg.silhouette(Z, lab, config.seed),
                "eta2": seg.eta_squared(y, lab),
                "stability": float(
                    np.mean(
                        seg.stability(
                            "kmeans",
                            f,
                            Z,
                            k,
                            2 if small else 8,
                            config.seed,
                            config.min_cluster_size,
                            config.ae_iterations,
                        )
                    )
                ),
            }
        )
    chosen = labels["kmeans"]
    return {
        "n_customers": len(f),
        "k": config.k,
        "methods": rows,
        "paired": paired,
        "sweep": sweep,
        "segments": seg.describe_segments(f, Zdf, chosen),
        "holdout_revenue_total": float(f["future_revenue"].sum()),
        "features": SEGMENT_FEATURES,
    }


# --------------------------------------------------------------------------- CLV
def _top_capture(pred, actual, share):
    k = max(1, round(share * len(pred)))
    return float(actual[np.argsort(-pred)[:k]].sum() / max(actual.sum(), 1e-12))


def _spearman_draws(pred, actual, idx):
    rp, ra = rankdata(pred[idx], axis=1), rankdata(actual[idx], axis=1)
    rp, ra = rp - rp.mean(axis=1, keepdims=True), ra - ra.mean(axis=1, keepdims=True)
    return (rp * ra).sum(axis=1) / np.sqrt((rp**2).sum(axis=1) * (ra**2).sum(axis=1))


def _oof_lightgbm(
    config: Config, X: pd.DataFrame, target: np.ndarray, objective: str
) -> np.ndarray:
    pred = np.zeros(len(X))
    params = {
        "objective": objective,
        "n_estimators": config.lgbm_trees,
        "learning_rate": 0.03,
        "num_leaves": 8,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": 1,
        "random_state": config.seed,
        "verbose": -1,
    }
    for train, test in KFold(5, shuffle=True, random_state=config.seed).split(X):
        pred[test] = (
            lgb.LGBMRegressor(**params).fit(X.iloc[train], target[train]).predict(X.iloc[test])
        )
    return pred


def run_clv(config: Config, f: pd.DataFrame, small: bool = False) -> dict:
    weeks = config.holdout_days / 7
    x, tx, T = f["visits"] - 1, f["visit_span_weeks"], f["age_weeks"]
    bg = BGNBD.fit(x, tx, T)
    gg = GammaGamma.fit(f["visit_value"], f["visits"])
    repeat = f["visits"] >= 2
    spend_corr = float(np.corrcoef(f.loc[repeat, "visit_value"], f.loc[repeat, "visits"])[0, 1])
    purchases = {
        "naive": f["visits"].to_numpy() / np.maximum(f["age_weeks"].to_numpy(), 1) * weeks,
        "bgnbd": bg.expected_purchases(weeks, x, tx, T),
    }
    X = f[MODEL_FEATURES + ["visits"]]
    purchases["lightgbm"] = np.maximum(
        _oof_lightgbm(config, X, f["future_visits"].to_numpy(), "poisson"), 0
    )
    value = {
        "naive": f["visit_value"].to_numpy(),
        "bgnbd": gg.expected_value(f["visit_value"], f["visits"]),
    }
    revenue = {
        "naive": purchases["naive"] * value["naive"],
        "bgnbd": purchases["bgnbd"] * value["bgnbd"],
    }
    revenue["lightgbm"] = np.maximum(
        _oof_lightgbm(config, X, f["future_revenue"].to_numpy(), "tweedie"), 0
    )

    actual_v, actual_r = f["future_visits"].to_numpy().astype(float), f["future_revenue"].to_numpy()
    n = len(f)
    draws = 100 if small else config.n_bootstrap
    idx = resamples(n, draws, config.seed)
    names = ["naive", "bgnbd", "lightgbm"]

    def block(pred, actual):
        sp = _spearman_draws(pred, actual, idx)
        mae = np.abs(pred - actual)[idx].mean(axis=1)
        cap = np.array(
            [_top_capture(pred[i], actual[i], config.top_share) for i in idx[: min(draws, 300)]]
        )
        return (
            {
                "spearman": {"point": float(spearmanr(pred, actual)[0]), **interval_of(sp)},
                "mae": {"point": float(np.abs(pred - actual).mean()), **interval_of(mae)},
                "top_capture": {
                    "point": _top_capture(pred, actual, config.top_share),
                    **interval_of(cap),
                },
                "total_ratio": float(pred.sum() / max(actual.sum(), 1e-12)),
            },
            sp,
            mae,
        )

    out, store = {"purchases": {}, "revenue": {}}, {}
    for kind, preds, actual in (("purchases", purchases, actual_v), ("revenue", revenue, actual_r)):
        for m in names:
            out[kind][m], sp, mae = block(preds[m], actual)
            store[(kind, m)] = (sp, mae)
    paired = []
    for kind in ("purchases", "revenue"):
        for a, b in (("bgnbd", "naive"), ("lightgbm", "bgnbd")):
            for metric, pos in (("spearman", 0), ("mae", 1)):
                diff = store[(kind, a)][pos] - store[(kind, b)][pos]
                paired.append(
                    {
                        "kind": kind,
                        "a": a,
                        "b": b,
                        "metric": metric,
                        **interval_of(diff),
                        "p": two_sided_p(diff),
                    }
                )
    for p, adj in zip(paired, benjamini_hochberg([p["p"] for p in paired])):
        p["p_adjusted"] = adj

    def calibration(pred, actual, kind_bins):
        order = np.argsort(pred)
        return [
            {
                "predicted": float(pred[b].mean()),
                "actual": float(actual[b].mean()),
                "n": len(b),
            }
            for b in np.array_split(order, kind_bins)
        ]

    by_history = []
    for lo, hi, label in (
        (0, 1, "1 visit"),
        (1, 3, "2–3 visits"),
        (3, 8, "4–8 visits"),
        (8, 10**6, "9+ visits"),
    ):
        k = ((x >= lo) & (x < hi)).to_numpy()
        by_history.append(
            {
                "group": label,
                "n": int(k.sum()),
                "predicted": float(purchases["bgnbd"][k].mean()),
                "actual": float(actual_v[k].mean()),
                "naive": float(purchases["naive"][k].mean()),
            }
        )
    return {
        "n_customers": int(n),
        "horizon_weeks": weeks,
        "top_share": config.top_share,
        "bgnbd": {"r": bg.r, "alpha": bg.alpha, "a": bg.a, "b": bg.b},
        "gamma_gamma": {
            "p": gg.p,
            "q": gg.q,
            "gamma": gg.gamma,
            "spend_frequency_corr": spend_corr,
        },
        "purchases": out["purchases"],
        "revenue": out["revenue"],
        "paired": paired,
        "calibration_revenue": {
            m: calibration(revenue[m], actual_r, config.deciles) for m in names
        },
        "calibration_purchases": {
            m: calibration(purchases[m], actual_v, config.deciles) for m in names
        },
        "by_history": by_history,
        "holdout_revenue_total": float(actual_r.sum()),
        "holdout_visits_total": float(actual_v.sum()),
    }


# ------------------------------------------------------------------------ cohorts
def run_cohorts(config: Config, tx: Transactions, small: bool = False) -> dict:
    c = cohort_retention(tx)
    c["summary"] = retention_summary(c)
    return c
