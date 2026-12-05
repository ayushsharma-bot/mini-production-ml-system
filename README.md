# Mini Production ML System: Real-Time Card Fraud Detection

End-to-end ML system for **online credit-card fraud scoring**. It covers a leak-free
temporal split, cost-sensitive LightGBM with baselines, serialised artifacts, a FastAPI service
with schema validation and a fallback ladder, a batch scoring CLI, latency/throughput
benchmarks, and PSI/KS drift monitoring.

*ML Model Engineering assignment, BITS Pilani WILP.*

| Held-out test (hours 40–48, 56,746 txns, 74 frauds) | PR-AUC (95% CI) | Precision | Recall | Alerts | Cost (EUR) |
|---|---|---|---|---|---|
| Dummy prior | 0.001 | – | 0.00 | 0 | 8,468 |
| Heuristic rule (`V17 < -2.147`) | 0.485 (0.371–0.609) | 0.60 | 0.51 | 63 | 4,726 |
| Logistic regression (balanced) | 0.739 (0.634–0.852) | 0.73 | 0.73 | 74 | 3,533 |
| **LightGBM (served)** | **0.800 (0.711–0.878)** | **0.86** | **0.74** | **64** | **3,188 (−62%)** |

Online latency (FastAPI, 1 uvicorn worker, 2 vCPUs shared with the load generator):
**p50 1.9 ms · p95 2.4 ms · p99 2.9 ms** sequential (504 req/s); 670 req/s at 8 concurrent
requests with 0 errors. Batch CLI: **16,300 records/s** end-to-end. Medians of 3 independent runs.

---

## Quickstart

Requires **Python 3.12 or 3.13** (NumPy 2.5 needs ≥ 3.12).

```bash
git clone https://github.com/<your-username>/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact environment: pip install -r requirements.lock
```

The trained artifacts are committed under `artifacts/`, so you can **serve and test
immediately** without the dataset:

```bash
python -m pytest                                   # 49 tests, ~4 s
uvicorn serving.app:app --host 0.0.0.0 --port 8000 # API docs at http://localhost:8000/docs
```

### Reproduce everything from raw data

```bash
python -m src.data_pipeline          # download (102 MB, SHA-256 verified), dedupe, temporal split, leakage audit
python -m src.eda                    # exploratory figure from the training split only
python -m src.train                  # baselines + 24-config LightGBM grid, threshold, artifacts (~15 min on 2 vCPUs)
python -m src.evaluate               # test-split metrics, bootstrap CIs, figures (only step that reads test)
python -m monitoring.drift --scenarios   # PSI/KS drift report incl. simulated incidents
python -m serving.benchmark --spawn-server  # latency percentiles, throughput, batch CLI timing (3 repeats)
python -m src.robustness             # rolling-origin CV, cost sensitivity, calibration (~2 min)
```

On Linux/macOS, `make all` runs the same sequence. Results are written to `reports/` (JSON + figures).
LightGBM results can differ in the last decimals across CPUs and thread counts. The committed
artifacts are the reference run.

---

## Using the service

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"fallback_rule_loaded":true,"model_version":"fraud-lgbm-1.0.0",...}

curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_id": "txn_000123", "time_seconds": 152340, "amount": 149.62,
  "v1": -1.3598, "v2": -0.0728, "v3": 2.5363, "v4": 1.3782, "v5": -0.3383, "v6": 0.4624,
  "v7": 0.2396, "v8": 0.0987, "v9": 0.3638, "v10": 0.0908, "v11": -0.5516, "v12": -0.6178,
  "v13": -0.9914, "v14": -0.3112, "v15": 1.4682, "v16": -0.4704, "v17": 0.2080, "v18": 0.0258,
  "v19": 0.4040, "v20": 0.2514, "v21": -0.0183, "v22": 0.2778, "v23": -0.1105, "v24": 0.0669,
  "v25": 0.1285, "v26": -0.1891, "v27": 0.1336, "v28": -0.0211}'
# {"transaction_id":"txn_000123","fraud_probability":0.000047,"flagged":false,"decision":"APPROVE",
#  "threshold":0.366543,"scoring_path":"model","model_version":"fraud-lgbm-1.0.0","warnings":[],"latency_ms":1.007}

curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"transaction_id":"x","amount":-5}'
# 422 {"error":{"code":"VALIDATION_ERROR","message":"request payload failed schema validation",
#      "details":[{"loc":["body","time_seconds"],"msg":"Field required","type":"missing"},
#                 {"loc":["body","amount"],"msg":"Input should be greater than or equal to 0",...}]},
#      "request_id":"2282bf70bc754c50"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness: `ok` (model), `degraded` (fallback rule only, still 200), `unavailable` (503) |
| `GET /model/info` | Version, threshold, cost model, library versions, artifact SHA-256 |
| `POST /predict` | Score one transaction |
| `POST /predict/batch` | Score 1–1,000 transactions (unique ids) |
| `GET /metrics` | Prometheus text: requests by status, scoring-path counts, p50/p95/p99, rolling alert rate |

Error contract: every non-2xx response is `{"error": {"code", "message", "details"}, "request_id"}`.
The codes are `400 MALFORMED_JSON`, `422 VALIDATION_ERROR`, `503 SCORING_UNAVAILABLE` and `500 INTERNAL_ERROR`.

**Validation:** unknown fields, strings in numeric fields, NaN/Infinity, negative amounts and
timestamps, ids with unsafe characters, and more than 10 missing PCA features are all rejected (422). Up to 10
missing PCA features are imputed with training medians and reported in `warnings`. Values outside the
training range are clipped and reported.

**Degradation ladder:** if the model artifact fails to load, fails its golden-sample integrity
check, or raises at scoring time, requests are scored by the fallback rule (`scoring_path: "fallback_rule"`).
If the rule's input is also missing, the service approves with the training prior (fail-open, configurable
to fail-closed → 503). Set `FRAUD_FORCE_FALLBACK=1` to exercise degraded mode.

### Batch scoring

```bash
python -m serving.predict_batch --input data/processed/test.parquet --output reports/batch_predictions_test.csv
```

The CLI accepts CSV or Parquet with the dataset columns and uses `transaction_id` if present. Invalid
rows are written with `status=REJECTED` and a reason instead of failing the file. A
`*.summary.json` sidecar records counts and records/sec. Exit codes: `0` ok, `2` input/schema error, `1` runtime failure.

### Docker (optional)

```bash
docker build -t fraud-scoring . && docker run --rm -p 8000:8000 fraud-scoring
```

The pinned Python environment above is the supported path; the container is a convenience.

---

## Repository layout

```
mini-production-ml-system/
├── README.md, requirements.txt, requirements.lock, pyproject.toml, Makefile, Dockerfile
├── data/                      # created by src.data_pipeline (git-ignored, 102 MB)
├── artifacts/
│   ├── model_pipeline.joblib  # preprocessing + LightGBM (one sklearn Pipeline)
│   ├── model_metadata.json    # version, threshold, params, library versions, checksums
│   ├── fallback_rule.json     # heuristic used when the model is unavailable
│   ├── baselines/             # dummy + logistic regression pipelines, frozen thresholds
│   ├── reference_profile.json # training distributions (PSI bins) for drift monitoring
│   ├── reference_sample.parquet
│   └── golden_sample.json     # inputs + expected scores (startup + test integrity check)
├── src/
│   ├── config.py              # paths, split policy, cost model, serving + drift thresholds
│   ├── data_pipeline.py       # ingestion, validation, dedupe, temporal split, leakage audit
│   ├── features.py            # FraudFeatureBuilder, QuantileClipper, preprocessing pipeline
│   ├── train.py               # baselines, LightGBM grid, cost-based threshold, export
│   ├── metrics.py             # cost curve, plateau threshold, summary metrics
│   └── evaluate.py            # test metrics, bootstrap CIs, figures
├── serving/
│   ├── app.py                 # FastAPI service
│   ├── schemas.py             # Pydantic request/response contracts
│   ├── model_service.py       # artifact loading, compiled NumPy scorer, fallback ladder
│   ├── telemetry.py           # /metrics counters and rolling percentiles
│   ├── predict_batch.py       # batch CLI
│   └── benchmark.py           # latency / throughput profiling
├── monitoring/drift.py        # PSI / KS / missing-rate / score / alert-rate drift checks
├── reports/                   # metrics.json, benchmark.json, drift_report.json, figures/
└── tests/                     # schemas, features/split, inference, API, batch CLI, drift
```

## Key design decisions

* **Temporal split, not random:** train = hours 0–33.4, validation = 33.4–40.3, test = 40.3–48.0, with
  strict time cutoffs. The 1,081 exact duplicate rows are removed before splitting. A machine-checked
  leakage audit is in `reports/leakage_audit.json`.
* **Everything learned on train only:** imputation medians, clipping bounds and scaling are fitted on
  the training split and serialised with the model. `train.py` raises if it is asked for the test split.
* **Imbalance:** class weights were treated as a hyper-parameter (1, 5, 25, 497 = neg/pos). Weighting did
  not improve validation PR-AUC (0.784 unweighted vs 0.776 for full balancing), so imbalance is handled at
  the decision layer: the threshold minimises expected cost
  (EUR 5 per alert + amount + EUR 10 fee per missed fraud).
* **Robustness:** three-fold rolling-origin CV confirms the model choice (served LightGBM mean PR-AUC
  0.759 ± 0.048 vs 0.702 ± 0.138 for logistic regression). Test savings stay between 50% and 67% across
  12 alert-cost / fee settings. Brier skill vs the prior is 0.68 (`reports/robustness.json`).
* **Robust threshold:** the validation cost curve is flat from t ≈ 0.16 to 0.65. The raw argmin sits exactly
  on one fraud's score, where moving t by 0.00003 adds EUR 329. The service uses the median of all thresholds
  within 1% of the minimum cost (t = 0.367).
* **Fast, verified inference:** the sklearn/pandas pipeline costs ~5.6 ms per row, mostly DataFrame overhead.
  `CompiledScorer` reuses the fitted parameters in NumPy (0.2 ms). Its output is asserted equal to the
  pipeline at start-up and in tests. Sequential p50 dropped from 13.8 ms to 1.9 ms
  (`reports/benchmark_before_optimisation.json` vs `reports/benchmark.json`).
* **Drift alerts that matter:** on genuine next-day data 7 PCA features exceed PSI 0.25 while score PSI is
  0.008 and recall is unchanged. Hard alerts are therefore limited to the dominant features (V14, V10, V17),
  score PSI, missing values and the alert rate. A simulated V14 sign flip is invisible to PSI but cuts the
  alert rate from 0.11% to 0.02% (recall 0.74 → 0.16). The alert-rate monitor catches it.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), by the
Machine Learning Group (ULB) and Worldline. It holds 284,807 European card transactions from two days in
September 2013, of which 492 are fraud (0.173%). Features V1–V28 are PCA components; the licence is ODbL.
It is fetched from a public GitHub mirror and verified by SHA-256 (`src/config.py`).

> Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with
> Undersampling for Unbalanced Classification.* IEEE SSCI.
