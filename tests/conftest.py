"""Shared fixtures. Tests need only the committed artifacts, not the raw dataset."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.config import ARTIFACT_DIR


def to_payload(row: dict, txn_id: str = "txn_test_1") -> dict:
    return {"transaction_id": txn_id, "time_seconds": float(row["Time"]),
            "amount": float(row["Amount"]),
            **{f"v{i}": float(row[f"V{i}"]) for i in range(1, 29)}}


@pytest.fixture(scope="session")
def golden() -> dict:
    return json.loads((ARTIFACT_DIR / "golden_sample.json").read_text())


@pytest.fixture()
def payload(golden) -> dict:
    return to_payload(golden["inputs"][0])


@pytest.fixture(scope="module")
def client():
    from serving.app import app
    with TestClient(app) as c:
        yield c
