"""HTTP contract: status codes, error bodies, batch scoring, degraded mode."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import to_payload


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["fallback_rule_loaded"]


def test_predict_returns_contract(client, payload):
    r = client.post("/predict", json=payload, headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == payload["transaction_id"]
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"REVIEW", "APPROVE"}
    assert body["flagged"] == (body["fraud_probability"] >= body["threshold"])
    assert body["scoring_path"] == "model"
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-Ms"]) > 0


def test_malformed_json_is_400(client):
    r = client.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MALFORMED_JSON"


def test_schema_violation_is_422_with_details(client, payload):
    payload["amount"] = -3
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "VALIDATION_ERROR"
    assert any("amount" in d["loc"] for d in err["details"])
    assert r.json()["request_id"]


def test_missing_values_are_scored_with_warning(client, payload):
    payload["v4"] = None
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["warnings"] == ["imputed_missing:V4"]


def test_batch_preserves_order_and_ids(client, golden):
    txns = [to_payload(row, f"t{i}") for i, row in enumerate(golden["inputs"])]
    r = client.post("/predict/batch", json={"transactions": txns})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(txns)
    assert [p["transaction_id"] for p in body["predictions"]] == [t["transaction_id"] for t in txns]
    assert body["flagged_count"] == sum(p["flagged"] for p in body["predictions"])


def test_metrics_endpoint(client, payload):
    client.post("/predict", json=payload)
    text = client.get("/metrics").text
    assert 'fraud_requests_total{route="/predict",status="200"}' in text
    assert "fraud_latency_ms" in text and "fraud_scoring_path_total" in text


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["model_version"] and info["decision_threshold"] > 0


def test_degraded_mode_serves_fallback(monkeypatch, payload):
    monkeypatch.setenv("FRAUD_FORCE_FALLBACK", "1")
    from serving.app import app
    with TestClient(app) as c:
        health = c.get("/health").json()
        assert health["status"] == "degraded" and not health["model_loaded"]
        body = c.post("/predict", json=payload).json()
        assert body["scoring_path"] == "fallback_rule"
