"""FastAPI online scoring service.

Run:  uvicorn serving.app:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health          liveness + readiness (model / fallback status)
  GET  /model/info      version, threshold, training metadata
  POST /predict         score one transaction
  POST /predict/batch   score up to 1,000 transactions in one call
  GET  /metrics         Prometheus-format counters, latency percentiles, alert rate

Error contract (every non-2xx response):
  {"error": {"code": ..., "message": ..., "details": [...]}, "request_id": ...}
  400 MALFORMED_JSON | 422 VALIDATION_ERROR | 503 SCORING_UNAVAILABLE | 500 INTERNAL_ERROR
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from serving.model_service import ModelService, ScoringUnavailable, to_array
from serving.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    Prediction,
    PredictResponse,
    Transaction,
)
from serving.telemetry import Telemetry
from src.config import ARTIFACT_DIR

log = logging.getLogger("serving.api")
access_log = logging.getLogger("serving.access")
if not logging.getLogger().handlers:  # uvicorn configures only its own loggers
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # model loading is separated from request handling: it happens once, at startup
    app.state.service = ModelService(os.getenv("FRAUD_ARTIFACT_DIR", str(ARTIFACT_DIR)))
    app.state.telemetry = Telemetry()
    yield


app = FastAPI(
    title="Real-time card fraud scoring",
    version="1.0.0",
    description="LightGBM fraud scorer with schema validation, fallback rule and telemetry.",
    lifespan=lifespan,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
               500: {"model": ErrorResponse}},
)


# --------------------------------------------------------------------------- middleware
@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - last line of defence, keep the error contract
        log.exception("unhandled error request_id=%s", request_id)
        response = _error(500, "INTERNAL_ERROR", "unexpected server error", request_id)
    latency_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{latency_ms:.3f}"
    telemetry: Telemetry | None = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        telemetry.record_request(request.url.path, response.status_code, latency_ms)
    access_log.info(json.dumps({"request_id": request_id, "method": request.method,
                                "path": request.url.path, "status": response.status_code,
                                "latency_ms": round(latency_ms, 3)}))
    return response


def _error(status: int, code: str, message: str, request_id: str, details=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "details": details or []},
            "request_id": request_id}
    return JSONResponse(status_code=status, content=body)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    details = [{"loc": [str(p) for p in e.get("loc", [])], "msg": str(e.get("msg")),
                "type": str(e.get("type"))} for e in errors]
    rid = getattr(request.state, "request_id", "-")
    if any(e.get("type") == "json_invalid" for e in errors):
        return _error(400, "MALFORMED_JSON", "request body is not valid JSON", rid, details)
    return _error(422, "VALIDATION_ERROR", "request payload failed schema validation", rid, details)


@app.exception_handler(ScoringUnavailable)
async def unavailable_handler(request: Request, exc: ScoringUnavailable):
    return _error(503, "SCORING_UNAVAILABLE", str(exc), getattr(request.state, "request_id", "-"))


# --------------------------------------------------------------------------- endpoints
def _predictions(request: Request, txns: list) -> list[Prediction]:
    service: ModelService = request.app.state.service
    result = service.score_array(to_array([t.model_dump() for t in txns]))
    request.app.state.telemetry.record_scores(result.proba, result.flagged, result.path)
    preds = []
    for i, t in enumerate(txns):
        path = str(result.path[i])
        preds.append(Prediction(
            transaction_id=t.transaction_id,
            fraud_probability=round(float(result.proba[i]), 6),
            flagged=bool(result.flagged[i]),
            decision="REVIEW" if result.flagged[i] else "APPROVE",
            threshold=round(service.threshold_for(path), 6),
            scoring_path=path,
            model_version=service.model_version,
            warnings=result.warnings[i],
        ))
    return preds


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    service: ModelService = request.app.state.service
    body = HealthResponse(status=service.status, model_loaded=service.model is not None,
                          fallback_rule_loaded=service.rule is not None,
                          model_version=service.model_version if service.model else None,
                          uptime_seconds=round(time.time() - service.started_at, 1),
                          load_errors=service.load_errors)
    code = 503 if service.status == "unavailable" else 200
    return JSONResponse(status_code=code, content=body.model_dump())


@app.get("/model/info")
def model_info(request: Request):
    service: ModelService = request.app.state.service
    md = service.metadata
    keys = ["model_version", "trained_at_utc", "training_rows", "decision_threshold",
            "cost_model", "model_features", "versions", "artifact_sha256"]
    return {k: md.get(k) for k in keys} | {"fallback_rule": (service.rule or {}).get("description")}


@app.post("/predict", response_model=PredictResponse)
def predict(request: Request, txn: Transaction):  # type: ignore[valid-type]
    t0 = time.perf_counter()
    pred = _predictions(request, [txn])[0]
    return PredictResponse(**pred.model_dump(), latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: Request, batch: BatchRequest):
    t0 = time.perf_counter()
    preds = _predictions(request, batch.transactions)
    return BatchResponse(model_version=request.app.state.service.model_version, count=len(preds),
                         flagged_count=sum(p.flagged for p in preds), predictions=preds,
                         latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.get("/metrics", response_class=PlainTextResponse)
def metrics(request: Request):
    return request.app.state.telemetry.prometheus()
