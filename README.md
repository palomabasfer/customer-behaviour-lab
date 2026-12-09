# CustomerLens: segments, cohorts and lifetime value, tested on the future

[![ci](https://github.com/palomabasfer/customer-behaviour-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/palomabasfer/customer-behaviour-lab/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.9%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Three questions about the customers of a real online shop (UCI Online Retail II, 2009–2011), each answered against what happened *after* the models were built:

1. **Do customer segments mean anything?** An RFM score rule, K-means, PCA + Gaussian mixture, an autoencoder + K-means and HDBSCAN, compared on separation, stability and how much of the next six months' revenue the segments explain.
2. **How well can lifetime value be forecast?** BG/NBD + Gamma-Gamma (implemented here from the papers) against a naive rate and a LightGBM model, with calibration and paired tests.
3. **How well do customers stay?** Retention by acquisition cohort.

An app shows the results, the segments and a customer lookup: the forecast for one customer next to what they actually did.

> **About version 1.** The first version never touched data: its "silhouette 0.685" and the rest of its benchmark table were drawn with `np.random.uniform`. It has been replaced; every number below is computed from the dataset by `make benchmark report`.

## Quick start

```bash
pip install -e ".[app,dev]"
make data        # download (about 45 MB, checksum-verified) and cache; the xlsx takes ~2 min to read once
make benchmark   # three experiments; about 10 minutes on a laptop CPU, resumable
make report      # tables, figures and the results block below
make app         # http://127.0.0.1:8000
make test        # tests
make smoke       # whole pipeline on invented toy transactions: no download, seconds
```

## The app

| Page | What it does |
|---|---|
| **Results** | Segmentation methods judged out of time, and the lifetime-value comparison with calibration. |
| **Segments** | Profile of each segment, share of customers and of future revenue, and the choice of k. |
| **Cohorts** | Retention heatmap by acquisition quarter. |
| **Customer** | Look up an id: segment, probability of still being active, forecast revenue vs actual. |
| **Method** | What was done and what it cannot say. |

## Results

Generated from `results/*.json`; do not edit by hand.

<!-- RESULTS:START -->
### Segmentation (Online Retail II, real customers)

- **The simple RFM rule beats K-means out of time**: segments built before the cutoff explain 33.9% of the variance of next-period log revenue for the RFM score rule and 29.7% for K-means. K-means minus RFM: -0.041 (95% CI -0.054 to -0.026; significant). The best method on this measure is RFM score rule.
- **Stability**: re-segmenting two random 80% subsamples gives agreement (ARI) of 0.94 for the RFM rule, 0.94 for K-means, 0.65 for PCA + mixture and 0.61 for the autoencoder.
- **Cluster geometry is weak**: silhouette is 0.28 for K-means, so these customers form a continuum rather than separated groups. HDBSCAN finds 2 dense group(s) and labels 72% of customers as noise.
- **Where the money is**: the top K-means segment holds 20% of customers and 70% of the next period's revenue.

4,944 customers with an order before the cutoff; segments use only information before it, and are judged on the 183 days after. Cleaning removed 235,151 lines without a customer id, 3,662 non-product lines and 11,814 exact duplicates.

| Method | Segments | Noise | Silhouette | Stability (ARI) | Holdout-revenue variance explained, η² (95% CI) | Best segment: customers → revenue |
|---|---|---|---|---|---|---|
| RFM score rule | 5 | 0% | 0.08 | 0.94 | 0.339 (0.316–0.361) | 20% → 70% |
| K-means | 5 | 0% | 0.28 | 0.94 | 0.297 (0.276–0.319) | 20% → 70% |
| PCA + Gaussian mixture | 5 | 0% | 0.17 | 0.65 | 0.184 (0.165–0.205) | 12% → 37% |
| Autoencoder + K-means | 5 | 0% | 0.24 | 0.61 | 0.253 (0.232–0.277) | 24% → 70% |
| HDBSCAN | 2 | 72% | 0.40 | 0.92 | 0.087 (0.074–0.100) | 72% → 95% |

Paired bootstrap against the RFM rule, Benjamini–Hochberg correction:

| Method − RFM rule | η² difference (95% CI) | p (BH-adjusted) |
|---|---|---|
| K-means | -0.041 (-0.054, -0.026) | 0.001 (significant) |
| PCA + Gaussian mixture | -0.154 (-0.172, -0.136) | 0.001 (significant) |
| Autoencoder + K-means | -0.085 (-0.101, -0.069) | 0.001 (significant) |
| HDBSCAN | -0.251 (-0.272, -0.231) | 0.001 (significant) |

![segmentation](results/segmentation.png)

| k | Silhouette | Stability (ARI) | η² on holdout revenue |
|---|---|---|---|
| 2 | 0.341 | 0.97 | 0.230 |
| 3 | 0.334 | 0.86 | 0.255 |
| 4 | 0.347 | 0.98 | 0.254 |
| 5 | 0.277 | 0.95 | 0.297 |
| 6 | 0.227 | 0.84 | 0.313 |
| 7 | 0.230 | 0.82 | 0.306 |
| 8 | 0.233 | 0.79 | 0.310 |
| 9 | 0.239 | 0.78 | 0.312 |
| 10 | 0.222 | 0.88 | 0.323 |

| Segment (K-means) | Customers | Median recency (days) | Median orders | Median spend | Holdout revenue share | Active in holdout | Traits |
|---|---|---|---|---|---|---|---|
| Tier 1 | 1,007 (20%) | 21 | 11 | £4,038 | 70% | 90% | high spend, bought recently, frequent |
| Tier 2 | 1,732 (35%) | 176 | 4 | £1,125 | 17% | 55% | average |
| Tier 3 | 525 (11%) | 42 | 1 | £328 | 9% | 55% | low spend, bought recently, few orders |
| Tier 4 | 64 (1%) | 230 | 2 | £381 | 0% | 30% | not seen for a while |
| Tier 5 | 1,616 (33%) | 262 | 1 | £273 | 4% | 25% | low spend, not seen for a while, few orders |

### Lifetime value (BG/NBD + Gamma-Gamma)

- **Purchases**: BG/NBD ranks customers by future visits with Spearman 0.625, against 0.565 for the naive rate; difference +0.060 (95% CI +0.050 to +0.069; significant). Its total prediction is 0.96× the actual number of visits.
- **Revenue**: BG/NBD + Gamma-Gamma reaches Spearman 0.633 and captures 61.1% of next-period revenue in its top 10% (naive 57.8%); against the naive baseline +0.056 (significant).
- **A flexible model**: LightGBM on the same information differs from BG/NBD by -0.012 in Spearman (95% CI -0.019 to -0.004; significant).
- **Calibration of totals**: predicted ÷ actual revenue is 1.31 (naive), 0.80 (BG/NBD) and 0.88 (LightGBM); the holdout contains the Christmas peak and a few very large orders.
- **Fit**: BG/NBD r = 0.68, α = 9.6, a = 1.05 (at its lower bound: the formula needs a > 1), b = 46.8; the Gamma-Gamma assumption of no link between order value and frequency holds approximately (correlation 0.09).

Fitted on purchases before the cutoff, scored on the next 26 weeks. Intervals resample customers.

Visits in the holdout:

| Model | Spearman with actual (95% CI) | MAE (visits) | Top 10% captures | Predicted ÷ actual total |
|---|---|---|---|---|
| Naive (past rate × average order) | 0.565 (0.544–0.585) | 1.65 | 38.9% | 1.67 |
| BG/NBD + Gamma-Gamma | 0.625 (0.606–0.643) | 1.06 | 43.1% | 0.96 |
| LightGBM (5-fold out-of-fold) | 0.625 (0.606–0.643) | 1.07 | 43.4% | 1.00 |

Revenue in the holdout:

| Model | Spearman with actual (95% CI) | MAE (£) | Top 10% captures | Predicted ÷ actual total |
|---|---|---|---|---|
| Naive (past rate × average order) | 0.577 (0.556–0.597) | 815 | 57.8% | 1.31 |
| BG/NBD + Gamma-Gamma | 0.633 (0.614–0.651) | 614 | 61.1% | 0.80 |
| LightGBM (5-fold out-of-fold) | 0.621 (0.600–0.639) | 627 | 61.0% | 0.88 |

Paired differences, Benjamini–Hochberg correction:

| Target | Comparison | Metric | Difference (95% CI) | p (BH-adjusted) |
|---|---|---|---|---|
| purchases | BG/NBD + Gamma-Gamma − Naive | spearman | +0.060 (+0.050, +0.069) | 0.002 (significant) |
| purchases | BG/NBD + Gamma-Gamma − Naive | mae | -0.597 (-0.661, -0.537) | 0.002 (significant) |
| purchases | LightGBM − BG/NBD + Gamma-Gamma | spearman | +0.001 (-0.006, +0.008) | 0.794 (not significant) |
| purchases | LightGBM − BG/NBD + Gamma-Gamma | mae | +0.012 (-0.006, +0.030) | 0.253 (not significant) |
| revenue | BG/NBD + Gamma-Gamma − Naive | spearman | +0.056 (+0.047, +0.065) | 0.002 (significant) |
| revenue | BG/NBD + Gamma-Gamma − Naive | mae | -201.722 (-246.560, -158.198) | 0.002 (significant) |
| revenue | LightGBM − BG/NBD + Gamma-Gamma | spearman | -0.012 (-0.019, -0.004) | 0.003 (significant) |
| revenue | LightGBM − BG/NBD + Gamma-Gamma | mae | +12.997 (-17.578, +45.376) | 0.482 (not significant) |

| Customers with | Customers | Actual visits next period | BG/NBD predicts | Naive predicts |
|---|---|---|---|---|
| 1 visit before the cutoff | 1,608 | 0.45 | 0.50 | 1.83 |
| 2–3 visits before the cutoff | 1,446 | 0.88 | 0.94 | 1.72 |
| 4–8 visits before the cutoff | 1,223 | 1.66 | 1.71 | 2.57 |
| 9+ visits before the cutoff | 667 | 5.58 | 4.81 | 6.52 |

![lifetime value](results/clv.png)

### Cohorts

- **Retention**: the share of a cohort ordering again in a given month is 23.0% at month 1, 24.9% at month 3, 22.2% at month 6, 22.9% at month 12 (customer-weighted over cohorts old enough to observe). The first cohort (2009 Q4) contains customers who joined before the data starts, so it is not a clean acquisition cohort.

| Months after joining | Share of customers who order again that month |
|---|---|
| 1 | 23.0% |
| 3 | 24.9% |
| 6 | 22.2% |
| 12 | 22.9% |

![cohorts](results/cohorts.png)

<!-- RESULTS:END -->

## Limits

- One shop, with many wholesale-style buyers; results need not transfer to other retailers.
- 23% of invoice lines carry no customer id and are excluded, so revenue is understated.
- A single holdout window (June–December 2011) that contains the Christmas peak.
- The data start in December 2009, so the first cohort mixes new and existing customers.
- The autoencoder is a small scikit-learn MLP, not a deep model; the point is to test whether a non-linear embedding helps, not to showcase one.

## Layout

```
src/customer_lab/   data, features, segmentation, BG/NBD + Gamma-Gamma, cohorts, studies, runner, report, app
configs/            benchmark.yaml (full run), smoke.yaml (seconds, toy data)
docs/methodology.md design decisions and statistics
tests/              tests (cleaning, no-leakage features, BG/NBD parameter recovery, η², cohorts, runner, API)
```

See [docs/methodology.md](docs/methodology.md) and [data/README.md](data/README.md).
