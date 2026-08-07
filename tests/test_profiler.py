import pandas as pd
from src.analytics.segment_profiler import profile_segments

def test_profiler():
    df = pd.DataFrame({'cluster': [0, 1], 'val': [10, 20]})
    res = profile_segments(df, 'cluster')
    assert len(res) == 2
