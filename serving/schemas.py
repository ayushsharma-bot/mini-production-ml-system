"""Pydantic input/output contracts for the fraud scoring API.

Design choices
* ``extra="forbid"``: unknown fields are rejected, so a typo (``ammount``) is a
  422, not a silently imputed value.
* ``strict`` floats: ``"12.5"`` (a string) is rejected instead of coerced.
* NaN/Infinity are rejected; negative amounts and timestamps are rejected.
* PCA components may be missing (null/absent): they are imputed with training
  medians and reported back in ``warnings``. More than MAX_MISSING_FEATURES
  missing components -> 422, because the score would be mostly imputation.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src.config import MAX_BATCH_SIZE, MAX_MISSING_FEATURES

V_FIELDS = [f"v{i}" for i in range(1, 29)]

_EXAMPLE = {
    "transaction_id": "txn_000123",
    "time_seconds": 152_340.0,
    "amount": 149.62,
    **{f"v{i}": v for i, v in enumerate(
        [-1.3598, -0.0728, 2.5363, 1.3782, -0.3383, 0.4624, 0.2396, 0.0987, 0.3638, 0.0908,
         -0.5516, -0.6178, -0.9914, -0.3112, 1.4682, -0.4704, 0.2080, 0.0258, 0.4040, 0.2514,
         -0.0183, 0.2778, -0.1105, 0.0669, 0.1285, -0.1891, 0.1336, -0.0211], start=1)},
}


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE})

    transaction_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-:.]+$",
                                description="Caller-supplied id, echoed back in the response")
    time_seconds: float = Field(ge=0, le=1e10, strict=True, allow_inf_nan=False,
                                description="Seconds since the reference epoch; only the time of day is used")
    amount: float = Field(ge=0, le=1e7, strict=True, allow_inf_nan=False,
                          description="Transaction amount in EUR")

    @model_validator(mode="after")
    def _limit_missing(self):
        missing = [f for f in V_FIELDS if getattr(self, f) is None]
        if len(missing) > MAX_MISSING_FEATURES:
            raise ValueError(
                f"{len(missing)} of 28 PCA features missing (max {MAX_MISSING_FEATURES}); "
                "refusing to score a mostly-imputed transaction"
            )
        return self


Transaction = create_model(
    "Transaction",
    __base__=_TransactionBase,
    **{f: (Optional[float], Field(default=None, strict=True, allow_inf_nan=False))
       for f in V_FIELDS},
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH_SIZE)  # type: ignore[valid-type]

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [t.transaction_id for t in self.transactions]
        if len(ids) != len(set(ids)):
            raise ValueError("transaction_id values must be unique within a batch")
        return self


ScoringPath = Literal["model", "fallback_rule", "prior"]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    flagged: bool
    decision: Literal["REVIEW", "APPROVE"]
    threshold: float
    scoring_path: ScoringPath
    model_version: str
    warnings: list[str] = []


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    model_version: str
    count: int
    flagged_count: int
    predictions: list[Prediction]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    model_loaded: bool
    fallback_rule_loaded: bool
    model_version: Optional[str]
    uptime_seconds: float
    load_errors: list[str] = []


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] = []


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str
