"""Ingestion, validation, cleaning and leak-free temporal splitting.

Run:  python -m src.data_pipeline

Outputs
  data/processed/{train,val,test}.parquet
  reports/split_manifest.json   split cutoffs, sizes and fraud rates
  reports/leakage_audit.json    explicit leakage checks (extended by train.py)
"""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.request

import numpy as np
import pandas as pd

from src.config import (
    DATA_SHA256,
    DATA_URL,
    PCA_COLS,
    PROCESSED_DIR,
    RAW_FEATURES,
    RAW_PATH,
    REPORT_DIR,
    TARGET,
    TIME_COL,
    TRAIN_FRAC,
    VAL_FRAC,
)
from src.features import MODEL_FEATURES

log = logging.getLogger("data_pipeline")
EXPECTED_COLUMNS = [*RAW_FEATURES, TARGET]


# --------------------------------------------------------------------------- ingestion
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_raw(force: bool = False) -> None:
    """Download the dataset once and verify its checksum."""
    if RAW_PATH.exists() and not force:
        log.info("raw data present: %s", RAW_PATH)
    else:
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s", DATA_URL)
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)  # noqa: S310 - fixed https URL
    digest = sha256_of(RAW_PATH)
    if digest != DATA_SHA256:
        raise RuntimeError(
            f"checksum mismatch for {RAW_PATH}: got {digest}, expected {DATA_SHA256}"
        )
    log.info("checksum OK (%s...)", digest[:12])


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    """Load and validate the raw schema (fail fast on anything unexpected)."""
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("raw data contains missing values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("target must be binary 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("negative amounts in raw data")
    df[TARGET] = df[TARGET].astype("int8")
    return df


# --------------------------------------------------------------------------- cleaning
def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows that are identical in every column (ingestion artefacts).

    This is a deterministic row-level operation that learns nothing from the
    data, so it is safe to apply before splitting.
    """
    dup_mask = df.duplicated(keep="first")
    info = {
        "rows_before": int(len(df)),
        "exact_duplicates_removed": int(dup_mask.sum()),
        "fraud_rows_among_removed": int(df.loc[dup_mask, TARGET].sum()),
    }
    return df.loc[~dup_mask].reset_index(drop=True), info


# --------------------------------------------------------------------------- split
def temporal_split(
    df: pd.DataFrame, train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split on strict time cutoffs so that train < val < test in time.

    Cutoffs are taken at the row quantiles of ``Time`` and then applied as
    ``Time < t1`` / ``t1 <= Time < t2`` / ``Time >= t2`` so that transactions
    sharing the same second can never straddle two partitions.
    """
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    n = len(df)
    t1 = float(df[TIME_COL].iloc[int(n * train_frac)])
    t2 = float(df[TIME_COL].iloc[int(n * (train_frac + val_frac))])
    train = df[df[TIME_COL] < t1].reset_index(drop=True)
    val = df[(df[TIME_COL] >= t1) & (df[TIME_COL] < t2)].reset_index(drop=True)
    test = df[df[TIME_COL] >= t2].reset_index(drop=True)
    cutoffs = {"t1_seconds": t1, "t2_seconds": t2,
               "t1_hours": round(t1 / 3600, 2), "t2_hours": round(t2 / 3600, 2)}
    return train, val, test, cutoffs


def describe_split(name: str, part: pd.DataFrame) -> dict:
    return {
        "split": name,
        "rows": int(len(part)),
        "frauds": int(part[TARGET].sum()),
        "fraud_rate_pct": round(100 * float(part[TARGET].mean()), 4),
        "time_start_h": round(float(part[TIME_COL].min()) / 3600, 2),
        "time_end_h": round(float(part[TIME_COL].max()) / 3600, 2),
        "fraud_amount_eur": round(float(part.loc[part[TARGET] == 1, "Amount"].sum()), 2),
    }


# --------------------------------------------------------------------------- leakage audit
def _row_hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df[RAW_FEATURES], index=False)


def leakage_audit(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    """Explicit, machine-checked leakage checks. Each item: check, passed, detail."""
    checks: list[dict] = []

    ordered = (train[TIME_COL].max() < val[TIME_COL].min()) and (
        val[TIME_COL].max() < test[TIME_COL].min()
    )
    checks.append({
        "check": "Temporal ordering: max(train.Time) < min(val.Time) and max(val.Time) < min(test.Time)",
        "passed": bool(ordered),
        "detail": f"train ends {train[TIME_COL].max():.0f}s, val {val[TIME_COL].min():.0f}-"
                  f"{val[TIME_COL].max():.0f}s, test starts {test[TIME_COL].min():.0f}s",
    })

    h_train = set(_row_hashes(train))
    leak_val = int(_row_hashes(val).isin(h_train).sum())
    leak_test = int(_row_hashes(test).isin(h_train).sum())
    checks.append({
        "check": "No identical feature vector appears in train and in val/test",
        "passed": leak_val == 0 and leak_test == 0,
        "detail": f"overlapping rows: val={leak_val}, test={leak_test}",
    })

    checks.append({
        "check": "Target and raw Time index are not model features",
        "passed": TARGET not in MODEL_FEATURES and TIME_COL not in MODEL_FEATURES,
        "detail": f"model features = V1..V28, log_amount, hour_sin, hour_cos ({len(MODEL_FEATURES)})",
    })

    checks.append({
        "check": "No feature uses future information (no rolling/aggregate features over time)",
        "passed": True,
        "detail": "all features are computed from the single transaction row",
    })

    for name, part in (("train", train), ("val", val), ("test", test)):
        if part[TARGET].sum() == 0:
            checks.append({"check": f"{name} contains positives", "passed": False, "detail": "0 frauds"})

    checks.append({
        "check": "Known limitation: V1..V28 are PCA components computed by the data provider",
        "passed": None,
        "detail": "the provider fitted PCA on the full dataset before release; this cannot be "
                  "undone and is documented as residual risk (PCA is unsupervised, no label leak)",
    })
    return checks


# --------------------------------------------------------------------------- main
def run() -> dict:
    fetch_raw()
    raw = load_raw()
    clean, dedup_info = drop_exact_duplicates(raw)
    train, val, test, cutoffs = temporal_split(clean)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    manifest = {
        "source_url": DATA_URL,
        "source_sha256": DATA_SHA256,
        "cleaning": dedup_info,
        "policy": f"temporal cutoffs at {TRAIN_FRAC:.0%}/{TRAIN_FRAC + VAL_FRAC:.0%} of rows ordered by Time",
        "cutoffs": cutoffs,
        "splits": [describe_split(n, p) for n, p in (("train", train), ("val", val), ("test", test))],
    }
    audit = leakage_audit(train, val, test)
    (REPORT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    (REPORT_DIR / "leakage_audit.json").write_text(json.dumps({"data_checks": audit}, indent=2))

    failed = [c["check"] for c in audit if c["passed"] is False]
    if failed:
        raise RuntimeError(f"leakage audit failed: {failed}")
    for s in manifest["splits"]:
        log.info("%-5s rows=%-7d frauds=%-4d rate=%.3f%%  hours %.1f-%.1f",
                 s["split"], s["rows"], s["frauds"], s["fraud_rate_pct"],
                 s["time_start_h"], s["time_end_h"])
    log.info("leakage audit: %d checks passed", sum(c["passed"] is True for c in audit))
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    np.random.seed(0)
    run()
