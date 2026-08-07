import numpy as np

def compute_tabular_ae_loss(X_true: np.ndarray, X_pred: np.ndarray, latent: np.ndarray, l1_coef: float = 1e-4) -> float:
    mse = float(np.mean((X_true - X_pred) ** 2))
    l1_reg = float(l1_coef * np.sum(np.abs(latent)))
    return float(round(mse + l1_reg, 4))
