from typing import Dict, Any

class BusinessRecommendationEngine:
    def generate_recommendations(self, cluster_id: int) -> Dict[str, Any]:
        rules = {
            0: {
                'persona': 'High-Value VIP Loyalists',
                'strategy': 'VIP Loyalty Perks & Early Access Products',
                'discount_sensitivity': 'Low'
            },
            1: {
                'persona': 'Price-Sensitive Occasional Shoppers',
                'strategy': 'Flash Sale Coupons & Bundle Discounts',
                'discount_sensitivity': 'High'
            },
            2: {
                'persona': 'At-Risk Churn Prospects',
                'strategy': 'Re-engagement Discount Campaign & Feedback Survey',
                'discount_sensitivity': 'Medium'
            }
        }
        return rules.get(cluster_id, rules[0])
