from src.analytics.recommendations import BusinessRecommendationEngine

def test_recommendation_engine():
    engine = BusinessRecommendationEngine()
    rec = engine.generate_recommendations(0)
    assert 'persona' in rec
    assert 'strategy' in rec
