# Data

Not committed (see `.gitignore`). `make data` downloads, verifies and caches it:

| File | Source | License |
|---|---|---|
| `raw/online_retail_II.xlsx` | [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository (Chen, 2012): invoice lines of a UK online gift shop, 2009-12-01 to 2011-12-09 | CC BY 4.0 |
| `processed/transactions.csv.gz` | the two sheets of the workbook merged (shared invoices kept once), cached because reading the xlsx takes about two minutes | derived |

SHA-256 checksums of the archive and the workbook are pinned in `src/customer_lab/data/download.py`.
