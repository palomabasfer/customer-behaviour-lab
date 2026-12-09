import numpy as np
import pandas as pd

from customer_lab import segmentation as seg
from customer_lab.features import SEGMENT_FEATURES, log_matrix


def test_eta_squared_known_values():
    y = np.array([1.0, 1.0, 5.0, 5.0])
    assert seg.eta_squared(y, np.array([0, 0, 1, 1])) == 1.0
    assert seg.eta_squared(y, np.array([0, 1, 0, 1])) == 0.0
    w = np.array([2.0, 0.0, 1.0, 1.0])
    rep = np.repeat(np.arange(4), w.astype(int))
    assert np.isclose(
        seg.eta_squared(y, np.array([0, 0, 1, 1]), w),
        seg.eta_squared(y[rep], np.array([0, 0, 1, 1])[rep]),
    )


def test_every_method_returns_one_label_per_customer(features):
    Z = log_matrix(features)
    for m in seg.METHODS:
        lab = seg.fit_labels(m, features, Z, 4, 0, 15, 40)
        assert len(lab) == len(features)
    assert len(set(seg.fit_labels("kmeans", features, Z, 4, 0, 15, 40))) == 4
    assert len(set(seg.rfm_rule(features, 5))) == 5


def test_stability_is_high_for_well_separated_groups():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 0, 0, 0, 0], [8, 8, 8, 8, 8, 8], [-8, 8, -8, 8, -8, 8]])
    Z = np.vstack([c + rng.normal(size=(150, 6)) for c in centres])
    f = pd.DataFrame(Z, columns=SEGMENT_FEATURES)
    scores = seg.stability("kmeans", f, Z, 3, 4, 0, 15, 40)
    assert min(scores) > 0.95
    assert seg.silhouette(Z, seg.fit_labels("kmeans", f, Z, 3, 0, 15, 40)) > 0.6


def test_describe_orders_segments_by_value(features):
    Z = log_matrix(features)
    lab = seg.fit_labels("kmeans", features, Z, 4, 0, 15, 40)
    prof = seg.describe_segments(
        features, pd.DataFrame(Z, columns=SEGMENT_FEATURES, index=features.index), lab
    )
    assert [p["rank"] for p in prof] == [1, 2, 3, 4] and abs(
        sum(p["share"] for p in prof) - 1
    ) < 1e-9
    assert abs(sum(p["future_revenue_share"] for p in prof) - 1) < 1e-9
    assert prof[0]["median"]["monetary"] >= prof[-1]["median"]["monetary"]
