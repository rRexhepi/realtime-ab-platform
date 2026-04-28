"""API tests via FastAPI's TestClient. The DB layer (assign_variant,
compute_result) is monkeypatched so the suite runs without Postgres.
Covers routing, status codes, request/response schemas, and Prometheus
metric emission.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.schema import ExperimentResult, VariantSummary


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_main, "get_pool", lambda: None)
    monkeypatch.setattr(api_main, "close_pool", lambda: None)
    with TestClient(api_main.app) as c:
        yield c


def _make_result(experiment_id: str = "exp1", srm: bool = False) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=experiment_id,
        variants=[
            VariantSummary(variant_id="control", exposures=5_000, conversions=600, mean=0.12, variance=0.1056),
            VariantSummary(variant_id="treatment", exposures=5_000, conversions=680, mean=0.136, variance=0.1175),
        ],
        delta_hat=0.016,
        msprt_log_lr=4.2,
        msprt_p_value=0.015,
        delta_ci_lower=0.004,
        delta_ci_upper=0.028,
        reject_h0=True,
        srm_p_value=0.5 if not srm else 1e-5,
        srm_alarm=srm,
        as_of=datetime.now(tz=timezone.utc),
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_assign_returns_variant(client, monkeypatch):
    monkeypatch.setattr(api_main, "assign_variant", lambda pool, exp, user: "treatment")
    r = client.post("/assign", json={"experiment_id": "exp1", "user_id": "u1"})
    assert r.status_code == 200
    body = r.json()
    assert body == {"experiment_id": "exp1", "user_id": "u1", "variant_id": "treatment"}


def test_assign_unknown_experiment_returns_404(client, monkeypatch):
    def _missing(*_args, **_kwargs):
        raise KeyError("Unknown experiment: nope")

    monkeypatch.setattr(api_main, "assign_variant", _missing)
    r = client.post("/assign", json={"experiment_id": "nope", "user_id": "u1"})
    assert r.status_code == 404


def test_assign_validates_input(client):
    r = client.post("/assign", json={"experiment_id": "", "user_id": "u1"})
    assert r.status_code == 422


def test_results_returns_full_payload(client, monkeypatch):
    monkeypatch.setattr(api_main, "compute_result", lambda pool, exp: _make_result(exp))
    r = client.get("/results/exp1")
    assert r.status_code == 200
    body = r.json()
    assert body["experiment_id"] == "exp1"
    assert body["reject_h0"] is True
    assert body["delta_ci_lower"] < 0.016 < body["delta_ci_upper"]
    assert body["delta_ci_lower"] > 0.0  # interval excludes zero ⇒ stop


def test_results_unknown_experiment_returns_404(client, monkeypatch):
    def _missing(*_args, **_kwargs):
        raise KeyError("Unknown experiment: nope")

    monkeypatch.setattr(api_main, "compute_result", _missing)
    r = client.get("/results/nope")
    assert r.status_code == 404


def test_results_emits_prometheus_metrics(client, monkeypatch):
    monkeypatch.setattr(api_main, "compute_result", lambda pool, exp: _make_result(exp, srm=True))
    client.get("/results/exp1")
    metrics = client.get("/metrics").text
    assert 'ab_lift{experiment_id="exp1"} 0.016' in metrics
    assert 'ab_msprt_pvalue{experiment_id="exp1"} 0.015' in metrics
    assert 'ab_srm_alarm{experiment_id="exp1"} 1' in metrics
    assert 'ab_delta_ci_lower{experiment_id="exp1"}' in metrics
    assert 'ab_delta_ci_upper{experiment_id="exp1"}' in metrics


def test_power_bernoulli(client):
    r = client.post(
        "/power",
        json={"family": "bernoulli", "baseline": 0.10, "mde_absolute": 0.01},
    )
    assert r.status_code == 200
    body = r.json()
    assert 14_500 <= body["n_per_arm"] <= 15_000
    assert body["n_total"] == 2 * body["n_per_arm"]
    assert body["mde_absolute"] == 0.01


def test_power_with_cuped(client):
    base = client.post(
        "/power",
        json={"family": "gaussian", "sigma2": 1.0, "mde_absolute": 0.1},
    ).json()
    cuped = client.post(
        "/power",
        json={"family": "gaussian", "sigma2": 1.0, "mde_absolute": 0.1, "cuped_reduction": 0.5},
    ).json()
    # 50% variance reduction ⇒ ~50% sample size.
    assert cuped["n_per_arm"] < base["n_per_arm"]
    assert abs(cuped["n_per_arm"] / base["n_per_arm"] - 0.5) < 0.01


def test_power_invalid_args_returns_422(client):
    r = client.post("/power", json={"family": "bernoulli", "baseline": 0.1})  # no MDE
    assert r.status_code == 422
