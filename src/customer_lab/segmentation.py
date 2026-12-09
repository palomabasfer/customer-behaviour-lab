"""Customer segmentation methods and how to judge them: separation, stability and out-of-time value."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor

METHODS = ["rfm_rule", "kmeans", "pca_gmm", "autoencoder_kmeans", "hdbscan"]
NAMES = {
    "rfm_rule": "RFM score rule",
    "kmeans": "K-means",
    "pca_gmm": "PCA + Gaussian mixture",
    "autoencoder_kmeans": "Autoencoder + K-means",
    "hdbscan": "HDBSCAN",
}


def rfm_rule(f: pd.DataFrame, k: int) -> np.ndarray:
    """The textbook baseline: quintile scores of recency, frequency and spend, summed, cut in k groups."""
    scores = sum(
        pd.qcut(v.rank(method="first"), 5, labels=False)
        for v in (-f["recency"], f["frequency"], f["monetary"])
    )
    return pd.qcut(scores.rank(method="first"), k, labels=False).to_numpy()


def autoencoder_codes(Z: np.ndarray, seed: int, iterations: int, bottleneck: int = 3) -> np.ndarray:
    """Bottleneck activations of a small autoencoder (sklearn MLP trained to reproduce its input)."""
    net = MLPRegressor(
        hidden_layer_sizes=(12, bottleneck, 12),
        activation="tanh",
        max_iter=iterations,
        random_state=seed,
        early_stopping=False,
        tol=1e-5,
    )
    net.fit(Z, Z)
    h = Z
    for weights, bias in list(zip(net.coefs_, net.intercepts_))[:2]:
        h = np.tanh(h @ weights + bias)
    return h


def fit_labels(
    method: str,
    f: pd.DataFrame,
    Z: np.ndarray,
    k: int,
    seed: int,
    min_cluster_size: int,
    iterations: int,
) -> np.ndarray:
    """Segment label for each row (-1 = noise, only HDBSCAN)."""
    if method == "rfm_rule":
        return rfm_rule(f, k)
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    if method == "pca_gmm":
        return GaussianMixture(k, n_init=3, random_state=seed).fit_predict(
            PCA(3, random_state=seed).fit_transform(Z)
        )
    if method == "autoencoder_kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(
            autoencoder_codes(Z, seed, iterations)
        )
    if method == "hdbscan":
        return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(Z)
    raise ValueError(method)


def silhouette(Z: np.ndarray, labels: np.ndarray, seed: int = 0) -> float | None:
    keep = labels >= 0
    if len(np.unique(labels[keep])) < 2:
        return None
    return float(
        silhouette_score(
            Z[keep], labels[keep], sample_size=min(3000, int(keep.sum())), random_state=seed
        )
    )


def stability(
    method: str,
    f: pd.DataFrame,
    Z: np.ndarray,
    k: int,
    repeats: int,
    seed: int,
    min_cluster_size: int,
    iterations: int,
) -> list[float]:
    """Adjusted Rand index between segmentations of two random 80% subsamples, on shared customers."""
    rng = np.random.default_rng(seed)
    n, scores = len(f), []
    for _ in range(repeats):
        a, b = (np.sort(rng.choice(n, int(0.8 * n), replace=False)) for _ in range(2))
        la = fit_labels(method, f.iloc[a], Z[a], k, seed, min_cluster_size, iterations)
        lb = fit_labels(method, f.iloc[b], Z[b], k, seed + 1, min_cluster_size, iterations)
        _, ia, ib = np.intersect1d(a, b, return_indices=True)
        scores.append(float(adjusted_rand_score(la[ia], lb[ib])))
    return scores


def eta_squared(y: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Share of the variance of y explained by the segment (noise points form their own group)."""
    w = np.ones(len(y)) if weights is None else weights
    codes = np.unique(labels, return_inverse=True)[1]
    total = w.sum()
    mean = (w * y).sum() / total
    group_w = np.bincount(codes, weights=w)
    group_mean = np.bincount(codes, weights=w * y) / np.maximum(group_w, 1e-12)
    between = (group_w * (group_mean - mean) ** 2).sum()
    within_total = (w * (y - mean) ** 2).sum()
    return float(between / within_total) if within_total > 0 else 0.0


def value_concentration(f: pd.DataFrame, labels: np.ndarray) -> dict:
    """The segment with the highest mean holdout revenue: its share of customers and of revenue."""
    t = pd.DataFrame(
        {"s": labels, "r": f["future_revenue"].to_numpy(), "a": f["future_active"].to_numpy()}
    )
    g = t.groupby("s").agg(
        n=("r", "size"), revenue=("r", "sum"), mean=("r", "mean"), active=("a", "mean")
    )
    best = g["mean"].idxmax()
    return {
        "customer_share": float(g.loc[best, "n"] / len(t)),
        "revenue_share": float(g.loc[best, "revenue"] / max(t["r"].sum(), 1e-12)),
        "active_rate_spread": float(g["active"].max() - g["active"].min()),
    }


def describe_segments(f: pd.DataFrame, Z_columns: pd.DataFrame, labels: np.ndarray) -> list[dict]:
    """Profile per segment, ordered from most to least valuable (by mean z of F + M - R)."""
    d = f.assign(segment=labels)
    z = Z_columns.assign(segment=labels).groupby("segment").mean()
    order = (
        (z["frequency"] + z["monetary"] - z["recency"]).sort_values(ascending=False).index.tolist()
    )
    out = []
    total_revenue = max(float(f["future_revenue"].sum()), 1e-12)
    for rank, s in enumerate(order, 1):
        g = d[d["segment"] == s]
        zs = z.loc[s]
        traits = []
        if zs["monetary"] > 0.5:
            traits.append("high spend")
        elif zs["monetary"] < -0.5:
            traits.append("low spend")
        if zs["recency"] < -0.5:
            traits.append("bought recently")
        elif zs["recency"] > 0.5:
            traits.append("not seen for a while")
        if zs["frequency"] > 0.5:
            traits.append("frequent")
        elif zs["frequency"] < -0.5:
            traits.append("few orders")
        out.append(
            {
                "segment": int(s),
                "rank": rank,
                "name": f"Tier {rank}",
                "traits": ", ".join(traits) or "average",
                "n": len(g),
                "share": float(len(g) / len(f)),
                "median": {
                    c: float(g[c].median())
                    for c in ("recency", "frequency", "monetary", "basket_value")
                },
                "future_revenue_mean": float(g["future_revenue"].mean()),
                "future_revenue_share": float(g["future_revenue"].sum() / total_revenue),
                "future_active": float(g["future_active"].mean()),
            }
        )
    return out
