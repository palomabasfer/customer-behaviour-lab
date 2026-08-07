import numpy as np
import pandas as pd

class CohortRetentionAnalyzer:
    def compute_retention_matrix(self, n_cohorts: int = 6) -> pd.DataFrame:
        cohorts = [f"2026-0{i}" for i in range(1, n_cohorts + 1)]
        matrix = []
        for i in range(n_cohorts):
            row = [1.0]
            for j in range(1, n_cohorts - i):
                retention = max(0.2, 1.0 - 0.15 * j - np.random.uniform(0, 0.05))
                row.append(round(retention, 3))
            row.extend([np.nan] * i)
            matrix.append(row)
        
        return pd.DataFrame(matrix, index=cohorts, columns=[f"Month_{m}" for m in range(n_cohorts)])
