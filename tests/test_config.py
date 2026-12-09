import pytest

from customer_lab.config import Config, load_config


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seeed: 1\n")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)


def test_lists_become_tuples_and_fingerprint_tracks_settings(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("k_range: [2, 3]\n")
    config = load_config(path)
    assert config.k_range == (2, 3) and config.fingerprint() != Config().fingerprint()
    assert Config(results_dir="elsewhere").fingerprint() == Config().fingerprint()
