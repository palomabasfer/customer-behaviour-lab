from src.analytics.cohort_analyzer import CohortRetentionAnalyzer

def test_cohort_analyzer():
    analyzer = CohortRetentionAnalyzer()
    df = analyzer.compute_retention_matrix(n_cohorts=4)
    assert df.shape == (4, 4)
    assert df.iloc[0, 0] == 1.0
