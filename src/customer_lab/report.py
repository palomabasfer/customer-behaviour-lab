"""Turn results/*.json into tables, figures, generated findings and the README results block."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Config
from .segmentation import NAMES as SEG

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
CLV = {
    "naive": "Naive (past rate × average order)",
    "bgnbd": "BG/NBD + Gamma-Gamma",
    "lightgbm": "LightGBM (5-fold out-of-fold)",
}
COLOUR = {"naive": "#64748b", "bgnbd": "#2563eb", "lightgbm": "#059669"}


def _load(config, name):
    path = Path(config.results_dir) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def ci(v, d=3, key="point"):
    return f"{v[key]:.{d}f} ({v['low']:.{d}f}–{v['high']:.{d}f})"


def sig(p):
    return "significant" if p < 0.05 else "not significant"


def money(x):
    return f"£{x:,.0f}"


# ------------------------------------------------------------------ tables
def segmentation_table(s):
    rows = [
        "| Method | Segments | Noise | Silhouette | Stability (ARI) | Holdout-revenue variance explained, η² (95% CI) | Best segment: customers → revenue |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, r in s["methods"].items():
        sil = f"{r['silhouette']:.2f}" if r["silhouette"] is not None else "–"
        c = r["concentration"]
        rows.append(
            f"| {SEG[m]} | {r['n_segments']} | {pct(r['noise_share'], 0)} | {sil} | {r['stability_ari']['mean']:.2f} | {ci(r['eta2'])} | {pct(c['customer_share'], 0)} → {pct(c['revenue_share'], 0)} |"
        )
    return "\n".join(rows)


def seg_paired_table(s):
    rows = ["| Method − RFM rule | η² difference (95% CI) | p (BH-adjusted) |", "|---|---|---|"]
    for p in s["paired"]:
        rows.append(
            f"| {SEG[p['a']]} | {p['mean']:+.3f} ({p['low']:+.3f}, {p['high']:+.3f}) | {p['p_adjusted']:.3f} ({sig(p['p_adjusted'])}) |"
        )
    return "\n".join(rows)


def sweep_table(s):
    rows = ["| k | Silhouette | Stability (ARI) | η² on holdout revenue |", "|---|---|---|---|"]
    for r in s["sweep"]:
        rows.append(
            f"| {r['k']} | {r['silhouette']:.3f} | {r['stability']:.2f} | {r['eta2']:.3f} |"
        )
    return "\n".join(rows)


def profile_table(s):
    rows = [
        "| Segment (K-means) | Customers | Median recency (days) | Median orders | Median spend | Holdout revenue share | Active in holdout | Traits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in s["segments"]:
        m = g["median"]
        rows.append(
            f"| {g['name']} | {g['n']:,} ({pct(g['share'], 0)}) | {m['recency']:.0f} | {m['frequency']:.0f} | {money(m['monetary'])} | {pct(g['future_revenue_share'], 0)} | {pct(g['future_active'], 0)} | {g['traits']} |"
        )
    return "\n".join(rows)


def clv_table(c, kind):
    unit = "visits" if kind == "purchases" else "£"
    rows = [
        f"| Model | Spearman with actual (95% CI) | MAE ({unit}) | Top {pct(c['top_share'], 0)} captures | Predicted ÷ actual total |",
        "|---|---|---|---|---|",
    ]
    for m, r in c[kind].items():
        mae = f"{r['mae']['point']:.2f}" if kind == "purchases" else f"{r['mae']['point']:,.0f}"
        rows.append(
            f"| {CLV[m]} | {ci(r['spearman'])} | {mae} | {pct(r['top_capture']['point'])} | {r['total_ratio']:.2f} |"
        )
    return "\n".join(rows)


def clv_paired_table(c):
    rows = [
        "| Target | Comparison | Metric | Difference (95% CI) | p (BH-adjusted) |",
        "|---|---|---|---|---|",
    ]
    for p in c["paired"]:
        rows.append(
            f"| {p['kind']} | {CLV[p['a']].split(' (')[0]} − {CLV[p['b']].split(' (')[0]} | {p['metric']} | {p['mean']:+.3f} ({p['low']:+.3f}, {p['high']:+.3f}) | {p['p_adjusted']:.3f} ({sig(p['p_adjusted'])}) |"
        )
    return "\n".join(rows)


def history_table(c):
    rows = [
        "| Customers with | Customers | Actual visits next period | BG/NBD predicts | Naive predicts |",
        "|---|---|---|---|---|",
    ]
    for r in c["by_history"]:
        rows.append(
            f"| {r['group']} before the cutoff | {r['n']:,} | {r['actual']:.2f} | {r['predicted']:.2f} | {r['naive']:.2f} |"
        )
    return "\n".join(rows)


def cohort_table(co):
    rows = ["| Months after joining | Share of customers who order again that month |", "|---|---|"]
    for m, v in co["summary"].items():
        rows.append(f"| {m} | {pct(v)} |")
    return "\n".join(rows)


# ----------------------------------------------------------------- figures
def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_segmentation(s, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    names = list(s["methods"])
    y = np.arange(len(names))
    for i, m in enumerate(names):
        e = s["methods"][m]["eta2"]
        a.errorbar(
            e["point"],
            i,
            xerr=[[max(0, e["point"] - e["low"])], [max(0, e["high"] - e["point"])]],
            fmt="o",
            color="#2563eb",
            capsize=3,
        )
    a.set_yticks(y, [SEG[m] for m in names], fontsize=8)
    a.invert_yaxis()
    a.set(
        xlabel="η² on log holdout revenue (95% CI)",
        title="Do segments say anything about the next six months?",
    )
    style(a)
    ks = [r["k"] for r in s["sweep"]]
    b.plot(
        ks, [r["silhouette"] for r in s["sweep"]], marker="o", color="#2563eb", label="silhouette"
    )
    b.plot(
        ks,
        [r["stability"] for r in s["sweep"]],
        marker="o",
        color="#059669",
        label="stability (ARI)",
    )
    b.plot(
        ks, [r["eta2"] for r in s["sweep"]], marker="o", color="#d97706", label="η² holdout revenue"
    )
    b.set(xlabel="k (K-means)", title="Choosing k", ylim=(0, 1.02))
    b.legend(fontsize=8, frameon=False)
    style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def figure_clv(c, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in ("naive", "bgnbd", "lightgbm"):
        cal = c["calibration_revenue"][m]
        a.plot(
            [r["predicted"] for r in cal],
            [r["actual"] for r in cal],
            marker="o",
            ms=4,
            color=COLOUR[m],
            label=CLV[m],
        )
    top = max(
        max(r["predicted"], r["actual"])
        for m in c["calibration_revenue"]
        for r in c["calibration_revenue"][m]
    )
    a.plot([1, top], [1, top], color="#94a3b8", ls="--", lw=1)
    a.set(
        xscale="log",
        yscale="log",
        xlabel="predicted revenue (decile mean, £)",
        ylabel="actual revenue (£)",
        title="Revenue calibration by predicted decile",
    )
    a.legend(fontsize=8, frameon=False)
    style(a)
    cal = c["calibration_purchases"]
    for m in ("naive", "bgnbd", "lightgbm"):
        b.plot(
            [r["predicted"] for r in cal[m]],
            [r["actual"] for r in cal[m]],
            marker="o",
            ms=4,
            color=COLOUR[m],
            label=CLV[m],
        )
    hi = max(r["predicted"] for m in cal for r in cal[m])
    b.plot([0, hi], [0, hi], color="#94a3b8", ls="--", lw=1)
    b.set(
        xlabel="predicted visits (decile mean)",
        ylabel="actual visits",
        title="Purchase-count calibration",
    )
    style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def figure_cohorts(co, path):
    rows = co["cohorts"]
    grid = np.full((len(rows), co["months"]), np.nan)
    for i, r in enumerate(rows):
        for j, v in enumerate(r["retention"]):
            if v is not None:
                grid[i, j] = v
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(grid[:, 1:], aspect="auto", cmap="Blues", vmin=0, vmax=0.5)
    ax.set_yticks(range(len(rows)), [f"{r['cohort']} (n={r['size']:,})" for r in rows], fontsize=8)
    ax.set(
        xlabel="months after the first order",
        title="Share of each acquisition cohort ordering again",
    )
    ax.set_xticks(
        range(0, co["months"] - 1, 2), [str(m) for m in range(1, co["months"], 2)], fontsize=8
    )
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- findings
def segmentation_findings(s):
    m, p = s["methods"], {x["a"]: x for x in s["paired"]}
    best = max(m, key=lambda k: m[k]["eta2"]["point"])
    km = p["kmeans"]
    if km["p_adjusted"] >= 0.05:
        headline = "K-means does not beat the RFM rule out of time"
    elif km["mean"] > 0:
        headline = "K-means beats the RFM rule out of time"
    else:
        headline = "The simple RFM rule beats K-means out of time"
    out = [
        (
            f"**{headline}**: segments built before the cutoff explain {pct(m['rfm_rule']['eta2']['point'])} of the variance of next-period log revenue for the RFM score rule and {pct(m['kmeans']['eta2']['point'])} for K-means. "
            f"K-means minus RFM: {km['mean']:+.3f} (95% CI {km['low']:+.3f} to {km['high']:+.3f}; {sig(km['p_adjusted'])}). The best method on this measure is {SEG[best]}."
        ),
        f"**Stability**: re-segmenting two random 80% subsamples gives agreement (ARI) of {m['rfm_rule']['stability_ari']['mean']:.2f} for the RFM rule, {m['kmeans']['stability_ari']['mean']:.2f} for K-means, {m['pca_gmm']['stability_ari']['mean']:.2f} for PCA + mixture and {m['autoencoder_kmeans']['stability_ari']['mean']:.2f} for the autoencoder.",
        f"**Cluster geometry is weak**: silhouette is {m['kmeans']['silhouette']:.2f} for K-means, so these customers form a continuum rather than separated groups. HDBSCAN finds {m['hdbscan']['n_segments']} dense group(s) and labels {pct(m['hdbscan']['noise_share'], 0)} of customers as noise.",
    ]
    top = s["segments"][0]
    out.append(
        f"**Where the money is**: the top K-means segment holds {pct(top['share'], 0)} of customers and {pct(top['future_revenue_share'], 0)} of the next period's revenue."
    )
    return out


def clv_findings(c):
    r, v = c["revenue"], c["purchases"]
    paired = {(p["kind"], p["a"], p["metric"]): p for p in c["paired"]}
    pb = paired[("purchases", "bgnbd", "spearman")]
    rb = paired[("revenue", "bgnbd", "spearman")]
    ml = paired[("revenue", "lightgbm", "spearman")]
    bound = " (at its lower bound: the formula needs a > 1)" if c["bgnbd"]["a"] < 1.06 else ""
    out = [
        f"**Purchases**: BG/NBD ranks customers by future visits with Spearman {v['bgnbd']['spearman']['point']:.3f}, against {v['naive']['spearman']['point']:.3f} for the naive rate; difference {pb['mean']:+.3f} (95% CI {pb['low']:+.3f} to {pb['high']:+.3f}; {sig(pb['p_adjusted'])}). Its total prediction is {v['bgnbd']['total_ratio']:.2f}× the actual number of visits.",
        f"**Revenue**: BG/NBD + Gamma-Gamma reaches Spearman {r['bgnbd']['spearman']['point']:.3f} and captures {pct(r['bgnbd']['top_capture']['point'])} of next-period revenue in its top {pct(c['top_share'], 0)} (naive {pct(r['naive']['top_capture']['point'])}); against the naive baseline {rb['mean']:+.3f} ({sig(rb['p_adjusted'])}).",
        f"**A flexible model**: LightGBM on the same information differs from BG/NBD by {ml['mean']:+.3f} in Spearman (95% CI {ml['low']:+.3f} to {ml['high']:+.3f}; {sig(ml['p_adjusted'])}).",
        f"**Calibration of totals**: predicted ÷ actual revenue is {r['naive']['total_ratio']:.2f} (naive), {r['bgnbd']['total_ratio']:.2f} (BG/NBD) and {r['lightgbm']['total_ratio']:.2f} (LightGBM); the holdout contains the Christmas peak and a few very large orders.",
        f"**Fit**: BG/NBD r = {c['bgnbd']['r']:.2f}, α = {c['bgnbd']['alpha']:.1f}, a = {c['bgnbd']['a']:.2f}{bound}, b = {c['bgnbd']['b']:.1f}; the Gamma-Gamma assumption of no link between order value and frequency holds approximately (correlation {c['gamma_gamma']['spend_frequency_corr']:.2f}).",
    ]
    return out


def cohort_findings(co):
    s = co["summary"]
    parts = ", ".join(f"{pct(v)} at month {k}" for k, v in s.items())
    return [
        f"**Retention**: the share of a cohort ordering again in a given month is {parts} (customer-weighted over cohorts old enough to observe). The first cohort (2009 Q4) contains customers who joined before the data starts, so it is not a clean acquisition cohort."
    ]


def build_report(config: Config, readme: str | Path | None = "README.md") -> dict:
    out = Path(config.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    s, c, co = _load(config, "segmentation"), _load(config, "clv"), _load(config, "cohorts")
    parts, summary, findings = [], {}, {}
    if s:
        figure_segmentation(s, out / "segmentation.png")
        findings["segmentation"] = segmentation_findings(s)
        d = s.get("data", {})
        parts += [
            "### Segmentation (Online Retail II, real customers)",
            "",
            *[f"- {x}" for x in findings["segmentation"]],
            "",
            (
                f"{s['n_customers']:,} customers with an order before the cutoff; segments use only information before it, and are judged on the {config.holdout_days} days after. "
                f"Cleaning removed {d.get('rows_without_customer', 0):,} lines without a customer id, {d.get('non_product_lines', 0):,} non-product lines and {d.get('exact_duplicates_dropped', 0):,} exact duplicates."
            ),
            "",
            segmentation_table(s),
            "",
            "Paired bootstrap against the RFM rule, Benjamini–Hochberg correction:",
            "",
            seg_paired_table(s),
            "",
            "![segmentation](results/segmentation.png)",
            "",
            sweep_table(s),
            "",
            profile_table(s),
            "",
        ]
        summary["segmentation"] = s
    if c:
        figure_clv(c, out / "clv.png")
        findings["clv"] = clv_findings(c)
        parts += [
            "### Lifetime value (BG/NBD + Gamma-Gamma)",
            "",
            *[f"- {x}" for x in findings["clv"]],
            "",
            f"Fitted on purchases before the cutoff, scored on the next {c['horizon_weeks']:.0f} weeks. Intervals resample customers.",
            "",
            "Visits in the holdout:",
            "",
            clv_table(c, "purchases"),
            "",
            "Revenue in the holdout:",
            "",
            clv_table(c, "revenue"),
            "",
            "Paired differences, Benjamini–Hochberg correction:",
            "",
            clv_paired_table(c),
            "",
            history_table(c),
            "",
            "![lifetime value](results/clv.png)",
            "",
        ]
        summary["clv"] = c
    if co:
        figure_cohorts(co, out / "cohorts.png")
        findings["cohorts"] = cohort_findings(co)
        parts += [
            "### Cohorts",
            "",
            *[f"- {x}" for x in findings["cohorts"]],
            "",
            cohort_table(co),
            "",
            "![cohorts](results/cohorts.png)",
            "",
        ]
        summary["cohorts"] = co
    if summary:
        summary["findings"] = findings
    block = "\n".join(parts)
    (out / "tables.md").write_text(block)
    (out / "summary.json").write_text(json.dumps(summary))
    if readme and Path(readme).exists():
        text = Path(readme).read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            Path(readme).write_text(f"{head}{START}\n{block}\n{END}{tail}")
    return summary
