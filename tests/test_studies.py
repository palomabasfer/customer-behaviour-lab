import json

import numpy as np

from customer_lab.report import build_report
from customer_lab.runner import is_done, run_all
from customer_lab.studies import run_clv, run_cohorts, run_segmentation


def test_segmentation_structure(features, tiny):
    s = run_segmentation(tiny, features, small=True)
    assert set(s["methods"]) == {"rfm_rule", "kmeans", "pca_gmm", "autoencoder_kmeans", "hdbscan"}
    assert all(0 <= m["eta2"]["point"] <= 1 for m in s["methods"].values())
    assert len(s["paired"]) == 4 and all(0 <= p["p_adjusted"] <= 1 for p in s["paired"])
    assert abs(sum(g["future_revenue_share"] for g in s["segments"]) - 1) < 1e-9


def test_clv_structure_and_a_check_against_the_naive_baseline(features, tiny):
    c = run_clv(tiny, features, small=True)
    assert set(c["revenue"]) == {"naive", "bgnbd", "lightgbm"}
    assert c["bgnbd"]["a"] > 1 and 0 < c["revenue"]["bgnbd"]["spearman"]["point"] < 1
    assert 0 <= c["revenue"]["lightgbm"]["top_capture"]["point"] <= 1
    assert len(c["calibration_revenue"]["bgnbd"]) == tiny.deciles
    assert sum(r["n"] for r in c["by_history"]) == c["n_customers"]


def test_cohorts(tx, tiny):
    c = run_cohorts(tiny, tx)
    assert c["cohorts"] and all(r["retention"][0] == 1.0 for r in c["cohorts"])


def test_runner_is_resumable_and_report_fills_the_readme(tx, tiny, tmp_path):
    run_all(tiny, tx, small=True)
    assert all(is_done(tiny, n) for n in ("segmentation", "clv", "cohorts"))
    path = tmp_path / "results" / "clv.json"
    before = path.stat().st_mtime_ns
    run_all(tiny, tx, small=True)
    assert path.stat().st_mtime_ns == before
    readme = tmp_path / "README.md"
    readme.write_text("head\n<!-- RESULTS:START -->\nSTALE\n<!-- RESULTS:END -->\ntail\n")
    summary = build_report(tiny, readme)
    assert {"segmentation", "clv", "cohorts", "findings"} <= set(summary)
    text = readme.read_text()
    assert text.startswith("head") and text.endswith("tail\n") and "STALE" not in text
    assert json.loads((tmp_path / "results" / "summary.json").read_text())
    assert np.isfinite(summary["clv"]["bgnbd"]["r"])
