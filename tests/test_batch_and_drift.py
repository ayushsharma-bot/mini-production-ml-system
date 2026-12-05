"""Batch CLI behaviour and drift detectors."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import DriftMonitor, psi
from serving import predict_batch
from src.config import ARTIFACT_DIR


def test_batch_cli_scores_valid_rows_and_rejects_bad_ones(tmp_path, golden):
    df = pd.DataFrame(golden["inputs"])
    df.insert(0, "transaction_id", [f"b{i}" for i in range(len(df))])
    df.loc[1, "Amount"] = -10                     # invalid
    df["Amount"] = df["Amount"].astype(object)
    df.loc[2, "Amount"] = "twelve"                # non-numeric
    for i in range(1, 15):
        df.loc[3, f"V{i}"] = np.nan               # too many missing features
    src = tmp_path / "in.csv"
    df.to_csv(src, index=False)
    out = tmp_path / "out.csv"

    assert predict_batch.main(["--input", str(src), "--output", str(out)]) == 0
    res = pd.read_csv(out, keep_default_na=False)
    assert list(res["transaction_id"]) == list(df["transaction_id"])
    status = dict(zip(res["transaction_id"], res["status"]))
    assert status["b1"] == status["b2"] == status["b3"] == "REJECTED"
    assert (res["status"] == "SCORED").sum() == len(df) - 3
    summary = json.loads((tmp_path / "out.csv.summary.json").read_text())
    assert summary["rows_rejected"] == 3


def test_batch_cli_exit_code_on_schema_error(tmp_path):
    src = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1, 2]}).to_csv(src, index=False)
    assert predict_batch.main(["--input", str(src), "--output", str(tmp_path / "o.csv")]) == 2


def test_psi_is_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    edges = np.quantile(ref, np.linspace(0, 1, 11)[1:-1])
    props = np.full(10, 0.1)
    assert psi(edges, props, rng.normal(size=20_000)) < 0.01
    assert psi(edges, props, rng.normal(loc=1.0, size=20_000)) > 0.25


@pytest.fixture(scope="module")
def monitor():
    return DriftMonitor(ARTIFACT_DIR)


def test_monitor_tiers(monitor):
    ref = pd.read_parquet(ARTIFACT_DIR / "reference_sample.parquet")
    assert monitor.report(ref, "ref")["features_alert"] == 0

    top = monitor.critical[0]                    # dominant feature (V14 for this model)
    broken = ref.copy()
    broken[top] = broken[top] * 3.0              # upstream scaling bug
    rep = monitor.report(broken, "scale bug")
    assert rep["overall_status"] == "ALERT" and f"feature:{top}" in rep["triggers"]

    amount = ref.copy()
    amount["Amount"] = amount["Amount"] * 3      # low-importance feature: warn, do not page
    rep = monitor.report(amount, "amount")
    row = next(r for r in rep["table"] if r["feature"] == "Amount")
    assert row["psi"] >= 0.25 and row["status"] == "WARN"

    holes = ref.copy()
    holes.loc[holes.index[:200], "V2"] = np.nan  # 4% missing -> feed incident
    assert "feature:V2" in monitor.report(holes, "missing")["triggers"]
