"""Production-style batch scoring CLI.

Usage:
  python -m serving.predict_batch --input data/processed/test.parquet \
      --output reports/batch_predictions.csv [--id-col transaction_id] [--chunk-size 20000]

* accepts CSV or Parquet with the dataset columns (Time, V1..V28, Amount);
  an id column is used if present, otherwise the row number becomes the id
* row-level validation: rows with a missing/negative/non-numeric Amount or Time,
  or more than MAX_MISSING_FEATURES missing PCA components, are written out with
  status=REJECTED and a reason instead of failing the whole file
* vectorised scoring in chunks through the same ModelService as the API
* writes <output> plus <output>.summary.json (counts, timings, records/sec)

Exit codes: 0 success, 2 input/schema error, 1 unexpected runtime failure.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from serving.model_service import ModelService
from src.config import ARTIFACT_DIR, MAX_MISSING_FEATURES, PCA_COLS, RAW_FEATURES

log = logging.getLogger("predict_batch")
REQUIRED = ["Time", "Amount"]


class InputError(Exception):
    pass


def read_input(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputError(f"input file not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise InputError(f"unsupported file type {path.suffix!r} (use .csv or .parquet)")


def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Coerce to numeric and return (clean raw frame, rejection reason per row or '')."""
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise InputError(f"required columns missing: {missing_cols}")
    raw = df.reindex(columns=RAW_FEATURES).apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan)
    reason = pd.Series("", index=df.index, dtype=object)
    reason[raw["Amount"].isna()] = "amount missing or non-numeric"
    reason[(reason == "") & (raw["Amount"] < 0)] = "negative amount"
    reason[(reason == "") & raw["Time"].isna()] = "time missing or non-numeric"
    reason[(reason == "") & (raw["Time"] < 0)] = "negative time"
    n_missing = raw[PCA_COLS].isna().sum(axis=1)
    reason[(reason == "") & (n_missing > MAX_MISSING_FEATURES)] = (
        f"more than {MAX_MISSING_FEATURES} PCA features missing")
    return raw, reason


def run(input_path: Path, output_path: Path, id_col: str = "transaction_id",
        chunk_size: int = 20_000, artifact_dir: Path = ARTIFACT_DIR,
        service: ModelService | None = None) -> dict:
    t0 = time.perf_counter()
    df = read_input(input_path)
    t_read = time.perf_counter()
    ids = df[id_col].astype(str) if id_col in df.columns else pd.Series(
        np.arange(len(df)).astype(str), index=df.index)
    raw, reason = validate_rows(df)
    ok = (reason == "").to_numpy()

    service = service or ModelService(artifact_dir)
    if service.status == "unavailable":
        raise RuntimeError("no model and no fallback rule could be loaded")
    proba = np.full(len(df), np.nan)
    flagged = np.zeros(len(df), dtype=bool)
    path = np.full(len(df), "", dtype=object)
    warn = np.full(len(df), "", dtype=object)
    valid_idx = np.flatnonzero(ok)
    t_score0 = time.perf_counter()
    for start in range(0, len(valid_idx), chunk_size):
        idx = valid_idx[start:start + chunk_size]
        res = service.score(raw.iloc[idx])
        proba[idx], flagged[idx], path[idx] = res.proba, res.flagged, res.path
        warn[idx] = [";".join(w) for w in res.warnings]
    t_score = time.perf_counter() - t_score0

    out = pd.DataFrame({
        "transaction_id": ids.to_numpy(),
        "fraud_probability": np.round(proba, 6),
        "flagged": flagged,
        "decision": np.where(~ok, "", np.where(flagged, "REVIEW", "APPROVE")),
        "scoring_path": path,
        "status": np.where(ok, "SCORED", "REJECTED"),
        "reason": reason.to_numpy(),
        "warnings": warn,
        "model_version": service.model_version,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    elapsed = time.perf_counter() - t0
    summary = {
        "input": str(input_path), "output": str(output_path),
        "rows_read": int(len(df)), "rows_scored": int(ok.sum()), "rows_rejected": int((~ok).sum()),
        "rows_flagged": int(flagged.sum()),
        "scoring_paths": {k: int(v) for k, v in pd.Series(path[ok]).value_counts().items()},
        "read_seconds": round(t_read - t0, 3), "scoring_seconds": round(t_score, 3),
        "total_seconds": round(elapsed, 3),
        "scoring_records_per_sec": round(ok.sum() / t_score, 1) if t_score > 0 else None,
        "end_to_end_records_per_sec": round(len(df) / elapsed, 1),
        "model_version": service.model_version,
    }
    Path(str(output_path) + ".summary.json").write_text(json.dumps(summary, indent=2))
    log.info("scored %d rows (%d rejected, %d flagged) in %.2fs: %.0f records/s end-to-end",
             summary["rows_scored"], summary["rows_rejected"], summary["rows_flagged"],
             elapsed, summary["end_to_end_records_per_sec"])
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Batch fraud scoring")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id-col", default="transaction_id")
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run(args.input, args.output, args.id_col, args.chunk_size, args.artifacts)
    except InputError as exc:
        log.error("input error: %s", exc)
        return 2
    except Exception:  # noqa: BLE001
        log.exception("batch scoring failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
