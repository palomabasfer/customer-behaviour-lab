import numpy as np
from src.models.autoencoder_loss import compute_tabular_ae_loss
from src.clustering.cluster_metrics import evaluate_cluster_quality
from src.analytics.ltv_estimator import CustomerLTVEstimator

def test_ae_loss():
    x = np.random.randn(10, 5)
    loss = compute_tabular_ae_loss(x, x, x)
    assert loss >= 0.0

def test_cluster_metrics():
    res = evaluate_cluster_quality(np.random.randn(20, 3), np.random.randint(0, 2, 20))
    assert 'silhouette_score' in res

def test_ltv():
    est = CustomerLTVEstimator()
    ltv = est.estimate_ltv(50.0, 2.0)
    assert ltv > 0.0
