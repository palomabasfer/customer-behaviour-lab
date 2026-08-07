import numpy as np

class CustomerLTVEstimator:
    def estimate_ltv(self, avg_order_val: float, purchase_freq: float, margin: float = 0.3, churn_rate: float = 0.15) -> float:
        annual_revenue = avg_order_val * purchase_freq * 12.0
        ltv = (annual_revenue * margin) / churn_rate
        return float(round(ltv, 2))
