"""Input contract: malformed payloads must be rejected, valid ones accepted."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, Transaction
from src.config import MAX_BATCH_SIZE, MAX_MISSING_FEATURES


def test_valid_payload_is_accepted(payload):
    txn = Transaction(**payload)
    assert txn.transaction_id == payload["transaction_id"]


@pytest.mark.parametrize("field", ["amount", "time_seconds", "transaction_id"])
def test_required_fields(payload, field):
    payload.pop(field)
    with pytest.raises(ValidationError):
        Transaction(**payload)


@pytest.mark.parametrize("field,value", [
    ("amount", -1.0),            # negative amount
    ("amount", "12.5"),          # string instead of number (strict mode)
    ("amount", math.nan),        # NaN
    ("amount", math.inf),        # infinity
    ("amount", 5e7),             # implausibly large
    ("time_seconds", -5.0),      # negative timestamp
    ("v1", "abc"),               # garbage in a feature
    ("v3", math.inf),
    ("transaction_id", ""),      # empty id
    ("transaction_id", "bad id;DROP"),  # characters outside the allowed set
])
def test_invalid_values_rejected(payload, field, value):
    payload[field] = value
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_unknown_field_rejected(payload):
    payload["ammount"] = 10.0  # typo must not be silently ignored
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_missing_features_within_limit_allowed(payload):
    for i in range(1, MAX_MISSING_FEATURES + 1):
        payload[f"v{i}"] = None
    Transaction(**payload)


def test_too_many_missing_features_rejected(payload):
    for i in range(1, MAX_MISSING_FEATURES + 2):
        payload.pop(f"v{i}")
    with pytest.raises(ValidationError, match="PCA features missing"):
        Transaction(**payload)


def test_batch_limits_and_uniqueness(payload):
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
    with pytest.raises(ValidationError, match="unique"):
        BatchRequest(transactions=[payload, payload])
    many = [{**payload, "transaction_id": f"t{i}"} for i in range(MAX_BATCH_SIZE + 1)]
    with pytest.raises(ValidationError):
        BatchRequest(transactions=many)
    assert len(BatchRequest(transactions=many[:MAX_BATCH_SIZE]).transactions) == MAX_BATCH_SIZE
