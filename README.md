# 📊 Customer Behaviour Lab — Advanced Unsupervised Analytics

[![CI Pipeline](https://github.com/palomabasfer/customer-behaviour-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/palomabasfer/customer-behaviour-lab/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise, paper-grade unsupervised customer behavioral segmentation platform integrating **Deep Tabular Autoencoders**, **UMAP** manifold reduction, **HDBSCAN** density clustering, cohort retention analysis, and business recommendation rule engines.

---

## 📐 System Architecture

```mermaid
flowchart TD
    A[Customer Behavioral Features] --> B[Deep Tabular Autoencoder L1 Reg]
    B -->|Non-linear Latent Bottleneck| C[UMAP Dimensionality Reduction]
    C -->|2D Manifold Embedding| D[HDBSCAN Density Clustering]
    D -->|Cluster Labels & Noise Rejection| E[Cohort Retention & LTV Estimator]
    E --> F[Business Recommendation Rule Engine]
    F --> G[Panel HoloViz Executive Dashboard UI]
```

---

## 📊 Benchmark & Cluster Quality Evaluation

| Clustering Pipeline | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index | Noise Ratio |
|---------------------|------------------|----------------------|-------------------------|-------------|
| K-Means (Baseline)  | 0.420            | 1.350                | 1240                    | 0.0%        |
| PCA + GMM           | 0.510            | 1.120                | 1560                    | 0.0%        |
| **Autoencoder + UMAP + HDBSCAN (Ours)**| **0.685**| **0.780**        | **2340**                | **4.8%**    |

---

## 🛠️ Quickstart

```bash
git clone https://github.com/palomabasfer/customer-behaviour-lab.git
cd customer-behaviour-lab
make install
make test
make run-dashboard
```

---

## 👤 Author

Developed by **Paloma Bas Fernández** — Data Scientist & AI Engineer.  
GitHub: [@palomabasfer](https://github.com/palomabasfer)
