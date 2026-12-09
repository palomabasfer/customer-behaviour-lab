# Methodology

## Data and split
- 1,044,848 invoice lines. Removed: lines without a customer id, exact duplicates, non-product stock codes (postage, fees, adjustments), zero-price or zero-quantity lines. The two source sheets overlap by a week; shared invoices are kept once. Credit notes (invoices starting with `C`) are returns.
- **Out-of-time split**: orders before the cutoff (2011-06-10) are the past; the next 183 days are the holdout. Customers are those with an order before the cutoff. Features, segments and model parameters only use the past.

## Segmentation
- Features: recency, number of orders, total spend, distinct products, share returned, tenure; `log1p` on the skewed ones, then standardised.
- Methods use 5 segments where the method allows it (HDBSCAN chooses its own). The RFM rule scores recency, frequency and spend in quintiles, adds them and cuts the total into k groups.
- Metrics: silhouette (noise excluded); stability = adjusted Rand index between segmentations of two random 80% subsamples on shared customers; η² = between-segment share of the variance of `log1p(holdout revenue)` (noise is its own group). Intervals resample customers; each method's η² difference against the RFM rule uses the same resamples, with Benjamini–Hochberg correction.

## Lifetime value
- BG/NBD counts purchase *days* (several invoices on a day are one visit), in weeks. The finite-horizon expectation requires a > 1, so a is bounded below by 1.05; when the likelihood wants less, the bound binds and the report says so.
- Gamma-Gamma models average order value for customers with at least two visits; revenue forecast = expected visits × expected order value.
- Baselines: past visit rate × horizon × average order value, and LightGBM (Poisson for visits, Tweedie for revenue) with 5-fold out-of-fold predictions.
- Metrics: Spearman rank correlation with holdout values, MAE, share of holdout revenue in the top 10% by prediction, ratio of predicted to actual totals, calibration by decile. Intervals and paired differences resample customers.

## Cohorts
Quarterly acquisition cohorts by first order month; retention at month m is the share of the cohort ordering that month, shown only where every member can have reached month m.
