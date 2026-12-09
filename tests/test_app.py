import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from dataclasses import replace

from fastapi.testclient import TestClient

from customer_lab.app.server import create_app
from customer_lab.report import build_report
from customer_lab.runner import run_all


@pytest.fixture()
def client(tmp_path, tx, tiny):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "benchmark.yaml").write_text("k: 4\nae_iterations: 40\n")
    config = replace(tiny, results_dir=str(tmp_path / "results"))
    run_all(config, tx, small=True)
    build_report(config, readme=None)
    return TestClient(create_app(tmp_path, factory=lambda _: tx))


def test_results_and_page(client):
    assert {"segmentation", "clv", "cohorts", "findings"} <= set(client.get("/api/results").json())
    assert client.get("/").status_code == 200


def test_customer_lookup(client):
    ex = client.get("/api/examples").json()
    assert len(ex["examples"]) == 4
    r = client.get(f"/api/customer/{ex['examples'][0]['id']}").json()
    assert 0 <= r["prediction"]["p_alive"] <= 1 and r["prediction"]["revenue"] >= 0
    assert r["segment"]["name"].startswith("Tier") and r["actual"]["revenue"] >= 0
    assert any(h["holdout"] for h in r["history"]) and len(r["history"]) == 25


def test_bad_ids_are_400s_with_a_message(client):
    assert client.get("/api/customer/abc").status_code == 400
    r = client.get("/api/customer/1")
    assert r.status_code == 400 and "No customer" in r.json()["detail"]
