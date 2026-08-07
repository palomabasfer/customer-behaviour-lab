import numpy as np
from src.clustering.hdbscan_pipeline import UMAPHDBSCANPipeline

def test_hdbscan_pipeline():
    pipe = UMAPHDBSCANPipeline()
    res = pipe.fit_predict(np.random.randn(50, 4))
    assert 'umap_2d' in res
    assert 'labels' in res
    assert len(res['labels']) == 50
