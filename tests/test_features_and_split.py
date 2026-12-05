"""Feature transformers, temporal split and leakage audit, on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PCA_COLS, RAW_FEATURES, TARGET
from src.data_pipeline import drop_exact_duplicates, leakage_audit, temporal_split
from src.features import MODEL_FEATURES, FraudFeatureBuilder, QuantileClipper, build_preprocessor
from src.metrics import best_threshold, cost_curve, robust_threshold, total_cost


def synthetic(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_COLS)
    df.insert(0, "Time", np.sort(rng.integers(0, 172_800, n)).astype(float))
    df["Amount"] = rng.lognormal(3, 1, n)
    df[TARGET] = (rng.random(n) < 0.02).astype(int)
    return df


def test_feature_builder_columns_and_cyclic_hour():
    df = synthetic(5)
    df.loc[0, "Time"], df.loc[1, "Time"] = 0.0, 86_400.0  # same time of day, one day apart
    out = FraudFeatureBuilder().fit(df).transform(df[RAW_FEATURES])
    assert list(out.columns) == MODEL_FEATURES
    assert np.allclose(out.loc[0, ["hour_sin", "hour_cos"]], out.loc[1, ["hour_sin", "hour_cos"]])
    assert "Time" not in out.columns  # raw time index never reaches the model


def test_feature_builder_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing input columns"):
        FraudFeatureBuilder().fit(synthetic(5).drop(columns=["Amount"]))


def test_clipper_learns_bounds_on_fit_data_only():
    train = pd.DataFrame({"a": np.arange(1000.0)})
    clip = QuantileClipper(0.01, 0.99).fit(train)
    out = clip.transform(pd.DataFrame({"a": [-1e9, 500.0, 1e9]}))
    assert out["a"].iloc[0] == pytest.approx(train["a"].quantile(0.01))
    assert out["a"].iloc[2] == pytest.approx(train["a"].quantile(0.99))


def test_preprocessor_statistics_come_from_training_rows():
    df = synthetic()
    train, val, _, _ = temporal_split(df)
    pre = build_preprocessor().fit(train[RAW_FEATURES])
    medians = FraudFeatureBuilder().fit(train).transform(train[RAW_FEATURES]).median()
    assert np.allclose(pre.named_steps["impute"].statistics_, medians)
    assert pre.named_steps["scale"].n_samples_seen_ == len(train)


def test_temporal_split_is_ordered_and_never_straddles_a_timestamp():
    df = synthetic()
    df.loc[1190:1210, "Time"] = df.loc[1200, "Time"]  # a burst of identical timestamps at the cutoff
    train, val, test, cut = temporal_split(df)
    assert train["Time"].max() < val["Time"].min() <= val["Time"].max() < test["Time"].min()
    assert len(train) + len(val) + len(test) == len(df)
    assert all(c["passed"] is not False for c in leakage_audit(train, val, test))


def test_leakage_audit_catches_cross_split_duplicates():
    df = synthetic()
    train, val, test, _ = temporal_split(df)
    leaked = pd.concat([test, train.iloc[[0]]], ignore_index=True)  # train row copied into test
    checks = {c["check"]: c["passed"] for c in leakage_audit(train, val, leaked)}
    assert checks["No identical feature vector appears in train and in val/test"] is False


def test_drop_exact_duplicates():
    df = synthetic(50)
    dup = pd.concat([df, df.iloc[:3]], ignore_index=True)
    clean, info = drop_exact_duplicates(dup)
    assert len(clean) == 50 and info["exact_duplicates_removed"] == 3


def test_cost_curve_matches_brute_force():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.1).astype(int)
    score = rng.random(300)
    amount = rng.lognormal(3, 1, 300)
    thr, cost, *_ = cost_curve(y, score, amount)
    for t, c in zip(thr[1:50], cost[1:50]):
        assert c == pytest.approx(total_cost(y, score >= t, amount))
    t_best, c_best = best_threshold(y, score, amount)
    t_rob, c_rob, info = robust_threshold(y, score, amount, tol=0.01)
    assert c_rob <= c_best * 1.01 + 1e-9


def test_constant_scorer_flags_nothing():
    y = np.array([0, 0, 1, 0])
    t, _, _ = robust_threshold(y, np.zeros(4), np.array([1.0, 1.0, 1.0, 1.0]))
    assert t == float("inf")
