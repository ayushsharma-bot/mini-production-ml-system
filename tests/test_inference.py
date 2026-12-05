"""Inference integrity, robustness to edge cases and graceful degradation."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from serving.model_service import ModelService, ScoringUnavailable
from src.config import ARTIFACT_DIR, PCA_COLS, RAW_FEATURES


@pytest.fixture(scope="module")
def service():
    return ModelService()


@pytest.fixture()
def frame(golden):
    return pd.DataFrame(golden["inputs"])[RAW_FEATURES]


def test_service_loads_healthy(service):
    assert service.status == "ok"
    assert 0 < service.threshold < 1


def test_golden_sample_reproduces_training_scores(service, frame, golden):
    res = service.score(frame)
    assert np.allclose(res.proba, golden["expected_proba"], rtol=1e-6, atol=1e-9)
    assert set(res.path) == {"model"}


def test_compiled_path_equals_sklearn_pipeline(service, frame):
    """The fast NumPy path must reproduce the serialised pipeline exactly, edge cases included."""
    rng = np.random.default_rng(0)
    rows = pd.concat([frame] * 40, ignore_index=True)
    noise = rng.normal(scale=2.0, size=(len(rows), 28))
    rows[PCA_COLS] = rows[PCA_COLS].to_numpy() + noise
    rows.loc[::7, "V3"] = np.nan                 # missing values -> imputation
    rows.loc[::11, "Amount"] = 1e7               # extreme outliers -> clipping
    rows.loc[::13, "V14"] = -1e5
    rows.loc[::17, "Time"] = 86_399.0            # end of day edge
    X = rows[RAW_FEATURES].to_numpy(dtype=float)
    expected = service.model.predict_proba(rows[RAW_FEATURES])[:, 1]
    assert np.allclose(service.compiled.predict(X), expected, rtol=0, atol=1e-12)


def test_model_separates_golden_frauds_from_legit(service, frame, golden):
    proba = service.score(frame).proba
    labels = np.asarray(golden["labels"])
    assert proba[labels == 1].mean() > 10 * proba[labels == 0].mean()


def test_extreme_outliers_give_bounded_scores_and_a_warning(service, frame):
    extreme = frame.iloc[[0]].copy()
    extreme[PCA_COLS] = 1e6
    extreme["Amount"] = 1e7
    res = service.score(extreme)
    assert np.isfinite(res.proba).all() and 0 <= res.proba[0] <= 1
    assert any(w.startswith("clipped_out_of_training_range") for w in res.warnings[0])


def test_missing_features_are_imputed_and_reported(service, frame):
    partial = frame.iloc[[0]].copy()
    partial[["V1", "V2", "V5"]] = np.nan
    res = service.score(partial)
    assert res.path[0] == "model" and np.isfinite(res.proba[0])
    assert "imputed_missing:V1,V2,V5" in res.warnings[0]


def test_model_exception_falls_back_to_rule(frame, monkeypatch):
    svc = ModelService()

    def boom(_):
        raise RuntimeError("simulated model crash")

    monkeypatch.setattr(svc.model, "predict_proba", boom)
    monkeypatch.setattr(svc.compiled, "predict", boom)
    res = svc.score(frame)
    assert set(res.path) == {"fallback_rule"}
    assert np.isfinite(res.proba).all()


def test_forced_fallback_and_prior_path(frame):
    svc = ModelService(force_fallback=True)
    assert svc.status == "degraded"
    rows = frame.iloc[:2].copy()
    rows.loc[rows.index[1], svc.rule["feature"]] = np.nan  # rule input missing -> prior
    res = svc.score(rows)
    assert list(res.path) == ["fallback_rule", "prior"]
    assert not res.flagged[1]  # fail-open: approve with the prior

    closed = ModelService(force_fallback=True, fail_mode="closed")
    with pytest.raises(ScoringUnavailable):
        closed.score(rows)


def test_corrupted_artifact_degrades_instead_of_crashing(tmp_path, frame):
    shutil.copytree(ARTIFACT_DIR, tmp_path / "artifacts")
    (tmp_path / "artifacts" / "model_pipeline.joblib").write_bytes(b"not a model")
    svc = ModelService(tmp_path / "artifacts")
    assert svc.status == "degraded" and svc.load_errors
    assert set(svc.score(frame).path) == {"fallback_rule"}
