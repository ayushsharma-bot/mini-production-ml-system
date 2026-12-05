"""Model loading and scoring, independent of any web framework.

The FastAPI app, the batch CLI and the benchmark all score through this one
class, so online and batch predictions are produced by identical code.

Degradation ladder (per row):
  1. "model"          LightGBM pipeline, decision at the validated cost-optimal threshold
  2. "fallback_rule"  single-feature heuristic (e.g. V14 below a cutoff) if the model is
                      unavailable or raises; probability = empirical fraud rate of the rule
  3. "prior"          training fraud rate + APPROVE (fail-open) when even the rule's input
                      is missing; with FAIL_MODE="closed" a ScoringUnavailable is raised
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, FAIL_MODE, MODEL_VERSION, PCA_COLS, RAW_FEATURES
from src.features import MODEL_FEATURES

log = logging.getLogger("serving.model")


class CompiledScorer:
    """NumPy re-implementation of the *fitted* preprocessing + LightGBM booster call.

    The sklearn/pandas pipeline costs ~7 ms per single-row request, almost all of it
    DataFrame overhead (the booster itself needs ~0.2 ms). This class reads the
    learned parameters (imputation medians, clipping bounds, booster) straight
    from the fitted pipeline, so there is still one source of truth; equality with
    the pipeline is asserted at start-up and in tests/test_inference.py.
    Input: array (n, 30) in RAW_FEATURES order: Time, V1..V28, Amount.
    """

    def __init__(self, pipeline):
        pre = pipeline.named_steps["preprocess"]
        if "scale" in pre.named_steps:
            raise ValueError("compiled path supports the unscaled tree pipeline only")
        imputer, clipper = pre.named_steps["impute"], pre.named_steps["clip"]
        if list(clipper.feature_names_in_) != MODEL_FEATURES:
            raise ValueError("unexpected feature order in fitted pipeline")
        self.medians = np.asarray(imputer.statistics_, dtype=float)
        self.lower = np.asarray(clipper.lower_, dtype=float)
        self.upper = np.asarray(clipper.upper_, dtype=float)
        self.booster = pipeline.named_steps["model"].booster_

    def raw_features(self, X: np.ndarray) -> np.ndarray:
        """Engineered features before imputation/clipping (NaN preserved)."""
        F = np.empty((X.shape[0], len(MODEL_FEATURES)))
        F[:, :28] = X[:, 1:29]
        F[:, 28] = np.log1p(np.clip(X[:, 29], 0, None))
        angle = 2.0 * np.pi * (np.mod(X[:, 0], 86_400.0) / 3600.0) / 24.0
        F[:, 29] = np.sin(angle)
        F[:, 30] = np.cos(angle)
        return F

    def transform(self, F: np.ndarray) -> np.ndarray:
        nan = np.isnan(F)
        if nan.any():
            F = np.where(nan, self.medians, F)
        return np.clip(F, self.lower, self.upper)

    def predict(self, X: np.ndarray, num_threads: int = 1) -> np.ndarray:
        return self.booster.predict(self.transform(self.raw_features(X)), num_threads=num_threads)


class ScoringUnavailable(RuntimeError):
    """Neither the model nor any fallback can produce a score."""


@dataclass
class ScoreResult:
    proba: np.ndarray
    flagged: np.ndarray
    path: np.ndarray  # str per row: model | fallback_rule | prior
    warnings: list[list[str]] = field(default_factory=list)


_API_ORDER = ["time_seconds", *[f"v{i}" for i in range(1, 29)], "amount"]


def to_array(records: list[dict]) -> np.ndarray:
    """API payload dicts (snake_case) -> float array in RAW_FEATURES order (None -> NaN)."""
    return np.array([[np.nan if r.get(k) is None else r[k] for k in _API_ORDER] for r in records],
                    dtype=float)


def to_frame(records: list[dict]) -> pd.DataFrame:
    """API payload dicts (snake_case) -> raw feature frame (dataset column names)."""
    df = pd.DataFrame.from_records(records)
    rename = {"time_seconds": "Time", "amount": "Amount", **{f"v{i}": f"V{i}" for i in range(1, 29)}}
    df = df.rename(columns=rename)
    return df.reindex(columns=RAW_FEATURES).astype(float)


class ModelService:
    def __init__(self, artifact_dir: Path | str = ARTIFACT_DIR, force_fallback: bool | None = None,
                 fail_mode: str = FAIL_MODE):
        self.artifact_dir = Path(artifact_dir)
        self.fail_mode = fail_mode
        self.started_at = time.time()
        self.load_errors: list[str] = []
        self.model = None
        self.compiled: CompiledScorer | None = None
        self.rule: dict | None = None
        self.metadata: dict = {}
        self.threshold: float = 0.5
        self.clip_lower = self.clip_upper = None
        if force_fallback is None:
            force_fallback = os.getenv("FRAUD_FORCE_FALLBACK", "0") == "1"
        self._load(force_fallback)

    # ------------------------------------------------------------------ loading
    def _load(self, force_fallback: bool) -> None:
        try:
            self.rule = json.loads((self.artifact_dir / "fallback_rule.json").read_text())
        except Exception as exc:  # noqa: BLE001 - degrade, never crash on startup
            self.load_errors.append(f"fallback rule: {exc}")
            log.error("could not load fallback rule: %s", exc)

        if force_fallback:
            self.load_errors.append("model disabled by FRAUD_FORCE_FALLBACK=1")
            return
        try:
            self.metadata = json.loads((self.artifact_dir / "model_metadata.json").read_text())
            model = joblib.load(self.artifact_dir / "model_pipeline.joblib")
            # one thread per request: avoids thread-pool spin-up on single-row scoring
            model.named_steps["model"].set_params(n_jobs=1)
            self._integrity_check(model.predict_proba, model)
            self.model = model
            try:
                compiled = CompiledScorer(model)
                self._integrity_check(
                    lambda df: compiled.predict(df[RAW_FEATURES].to_numpy(dtype=float)), model)
                self.compiled = compiled
            except Exception as exc:  # noqa: BLE001 - keep the (slower) pipeline path
                self.load_errors.append(f"compiled path disabled: {exc}")
                log.warning("compiled scoring path disabled: %s", exc)
            self.threshold = float(self.metadata["decision_threshold"])
            clip = model.named_steps["preprocess"].named_steps["clip"]
            self.clip_lower = pd.Series(clip.lower_, index=clip.feature_names_in_)
            self.clip_upper = pd.Series(clip.upper_, index=clip.feature_names_in_)
            log.info("model %s loaded (threshold %.4f)", self.model_version, self.threshold)
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.load_errors.append(f"model: {exc}")
            log.error("model unavailable, serving with fallback rule: %s", exc)

    def _integrity_check(self, predict, model) -> None:
        """Refuse a scorer whose outputs differ from those recorded at training time."""
        golden_path = self.artifact_dir / "golden_sample.json"
        if not golden_path.exists():
            return
        golden = json.loads(golden_path.read_text())
        out = np.asarray(predict(pd.DataFrame(golden["inputs"])[RAW_FEATURES]))
        got = out[:, 1] if out.ndim == 2 else out
        if not np.allclose(got, golden["expected_proba"], rtol=1e-6, atol=1e-9):
            raise RuntimeError("golden-sample integrity check failed: artifact/library mismatch")

    # ------------------------------------------------------------------ status
    @property
    def model_version(self) -> str:
        return self.metadata.get("model_version", MODEL_VERSION)

    @property
    def status(self) -> str:
        if self.model is not None:
            return "ok"
        return "degraded" if self.rule is not None else "unavailable"

    # ------------------------------------------------------------------ scoring
    def _warnings(self, X: np.ndarray) -> list[list[str]]:
        out: list[list[str]] = [[] for _ in range(len(X))]
        missing = np.isnan(X[:, 1:29])
        outside = None
        if self.compiled is not None:
            F = self.compiled.raw_features(X)[:, :29]  # V1..V28 + log_amount
            with np.errstate(invalid="ignore"):
                outside = (F < self.compiled.lower[:29]) | (F > self.compiled.upper[:29])
        flagged_rows = missing.any(axis=1) | (outside.any(axis=1) if outside is not None else False)
        names = [*PCA_COLS, "log_amount"]
        for i in np.flatnonzero(flagged_rows):
            cols = [PCA_COLS[j] for j in np.flatnonzero(missing[i])]
            if cols:
                out[i].append(f"imputed_missing:{','.join(cols)}")
            if outside is not None:
                cols = [names[j] for j in np.flatnonzero(outside[i])]
                if cols:
                    out[i].append(f"clipped_out_of_training_range:{','.join(cols)}")
        return out

    def _score_rule(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        proba = np.full(n, np.nan)
        flagged = np.zeros(n, dtype=bool)
        path = np.full(n, "prior", dtype=object)
        if self.rule is not None:
            x = X[:, RAW_FEATURES.index(self.rule["feature"])]
            ok = ~np.isnan(x)
            fires = ok & (self.rule["sign"] * np.nan_to_num(x) >= self.rule["score_threshold"])
            proba[ok] = np.where(fires[ok], self.rule["p_fraud_if_fires"], self.rule["p_fraud_if_not"])
            flagged[ok] = fires[ok]
            path[ok] = "fallback_rule"
        prior_rows = path == "prior"
        if prior_rows.any():
            if self.fail_mode == "closed":
                raise ScoringUnavailable("model unavailable and fallback rule input missing")
            prior = self.rule["prior_fraud_rate"] if self.rule else 0.002
            proba[prior_rows] = prior
        return proba, flagged, path

    def score(self, raw: pd.DataFrame) -> ScoreResult:
        """Score a frame with the raw dataset columns (Time, V1..V28, Amount)."""
        return self.score_array(raw.reindex(columns=RAW_FEATURES).to_numpy(dtype=float))

    def score_array(self, X: np.ndarray) -> ScoreResult:
        """Score an (n, 30) float array in RAW_FEATURES order."""
        X = np.asarray(X, dtype=float)
        warnings = self._warnings(X)
        if self.model is not None:
            try:
                if self.compiled is not None:
                    threads = 1 if len(X) < 2048 else (os.cpu_count() or 1)
                    proba = self.compiled.predict(X, num_threads=threads)
                else:
                    proba = self.model.predict_proba(pd.DataFrame(X, columns=RAW_FEATURES))[:, 1]
                if not np.all(np.isfinite(proba)):
                    raise ValueError("non-finite model output")
                return ScoreResult(proba, proba >= self.threshold,
                                   np.full(len(X), "model", dtype=object), warnings)
            except Exception as exc:  # noqa: BLE001 - any model failure -> fallback
                log.exception("model scoring failed, using fallback rule: %s", exc)
        proba, flagged, path = self._score_rule(X)
        if self.rule is None:
            for w in warnings:
                w.append("scored_with_training_prior")
        return ScoreResult(proba, flagged, path, warnings)

    def threshold_for(self, path: str) -> float:
        """Probability threshold such that flagged <=> fraud_probability >= threshold."""
        if path == "model":
            return self.threshold
        if path == "fallback_rule" and self.rule is not None:
            return float(self.rule["p_fraud_if_fires"])
        return 1.0  # prior path never blocks (fail-open)
