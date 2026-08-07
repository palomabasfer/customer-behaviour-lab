import numpy as np
from src.models.autoencoder import TabularAutoencoder

def test_autoencoder():
    ae = TabularAutoencoder(input_dim=10, latent_dim=3)
    X = np.random.randn(20, 10)
    latent = ae.fit_transform(X)
    assert latent.shape == (20, 3)
