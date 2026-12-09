import pytest

from customer_lab.config import Config
from customer_lab.features import build_features
from customer_lab.toy import toy_transactions


@pytest.fixture(scope="session")
def tx():
    return toy_transactions(700, seed=1)


@pytest.fixture(scope="session")
def features(tx):
    return build_features(tx, "2011-06-10", 183)


@pytest.fixture()
def tiny(tmp_path):
    return Config(
        results_dir=str(tmp_path / "results"),
        data_dir=str(tmp_path / "data"),
        stability_repeats=2,
        n_bootstrap=50,
        min_cluster_size=15,
        k_range=(2, 3),
        ae_iterations=40,
        lgbm_trees=20,
    )
