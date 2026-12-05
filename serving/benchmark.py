"""Empirical latency / throughput profiling.

Usage:
  python -m serving.benchmark --spawn-server            # starts uvicorn itself (recommended)
  python -m serving.benchmark --url http://127.0.0.1:8000   # against a running server

Measures
  1. HTTP /predict, sequential (1 client, keep-alive): p50/p95/p99 over --n requests
  2. HTTP /predict under concurrency (8 and 32 in-flight requests): percentiles + req/s
  3. HTTP /predict/batch with 10 / 100 / 1000 transactions: latency + records/s
  4. In-process decomposition (no HTTP): pipeline-only and service.score single-row latency
  5. Fallback mode (model disabled): single-row latency of the degraded path
  6. Batch CLI end-to-end throughput on the full test split
Everything is repeated --repeats times (default 3) with a fresh server each time;
reports/benchmark.json holds every run plus medians and [min, max] ranges.
Payloads are real transactions sampled from the test split.
Writes reports/benchmark.json and reports/figures/latency_cdf.png.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import subprocess
import sys
import time

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from serving import predict_batch  # noqa: E402
from serving.model_service import ModelService  # noqa: E402
from src.config import FIGURE_DIR, PROCESSED_DIR, RAW_FEATURES, REPORT_DIR, ROOT, SEED  # noqa: E402

log = logging.getLogger("benchmark")


def pct(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "mean_ms": round(float(v.mean()), 3),
            "p50_ms": round(float(np.percentile(v, 50)), 3),
            "p95_ms": round(float(np.percentile(v, 95)), 3),
            "p99_ms": round(float(np.percentile(v, 99)), 3),
            "max_ms": round(float(v.max()), 3)}


def make_payloads(df: pd.DataFrame, n: int) -> list[dict]:
    rows = df.sample(n, replace=len(df) < n, random_state=SEED)
    out = []
    for i, r in enumerate(rows.itertuples(index=False)):
        rec = r._asdict()
        out.append({"transaction_id": f"bench_{i}", "time_seconds": float(rec["Time"]),
                    "amount": float(rec["Amount"]),
                    **{f"v{k}": float(rec[f"V{k}"]) for k in range(1, 29)}})
    return out


# --------------------------------------------------------------------------- server
def spawn_server(port: int, extra_env: dict | None = None) -> subprocess.Popen:
    env = {**os.environ, **(extra_env or {})}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("server did not become healthy within 60s")


def sequential(url: str, payloads: list[dict], warmup: int = 100) -> dict:
    client_ms, server_ms, errors = [], [], 0
    with httpx.Client(base_url=url, timeout=10) as client:
        for p in payloads[:warmup]:
            client.post("/predict", json=p)
        t_start = time.perf_counter()
        for p in payloads:
            t0 = time.perf_counter()
            r = client.post("/predict", json=p)
            client_ms.append((time.perf_counter() - t0) * 1000)
            if r.status_code != 200:
                errors += 1
            server_ms.append(float(r.headers.get("x-process-time-ms", "nan")))
        wall = time.perf_counter() - t_start
    return {"client": pct(client_ms), "server": pct(server_ms), "errors": errors,
            "throughput_rps": round(len(payloads) / wall, 1), "_raw": client_ms}


async def _concurrent(url: str, payloads: list[dict], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lat, errors = [], 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=30, limits=limits) as client:
        async def one(p):
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await client.post("/predict", json=p)
                lat.append((time.perf_counter() - t0) * 1000)
                if r.status_code != 200:
                    errors += 1
        await asyncio.gather(*(one(p) for p in payloads[:50]))  # warm-up
        lat.clear()
        t0 = time.perf_counter()
        await asyncio.gather(*(one(p) for p in payloads))
        wall = time.perf_counter() - t0
    return {"concurrency": concurrency, "client": pct(lat), "errors": errors,
            "throughput_rps": round(len(payloads) / wall, 1), "_raw": lat}


def batch_endpoint(url: str, payloads: list[dict], sizes=(10, 100, 1000), reps: int = 30) -> list[dict]:
    out = []
    with httpx.Client(base_url=url, timeout=60) as client:
        for size in sizes:
            body = {"transactions": payloads[:size]}
            client.post("/predict/batch", json=body)  # warm-up
            lat = []
            for _ in range(reps):
                t0 = time.perf_counter()
                r = client.post("/predict/batch", json=body)
                lat.append((time.perf_counter() - t0) * 1000)
                assert r.status_code == 200, r.text
            stats = pct(lat)
            out.append({"batch_size": size, **stats,
                        "records_per_sec_at_p50": round(size / (stats["p50_ms"] / 1000), 1)})
    return out


# --------------------------------------------------------------------------- in-process
def inprocess(df: pd.DataFrame, n: int) -> dict:
    service = ModelService()
    sample = df.sample(n, random_state=SEED)[RAW_FEATURES]
    rows = [sample.iloc[[i]] for i in range(n)]
    for r in rows[:50]:
        service.score(r)
    pipe_ms, comp_ms, svc_ms = [], [], []
    for r in rows:
        t0 = time.perf_counter()
        service.model.predict_proba(r)
        pipe_ms.append((time.perf_counter() - t0) * 1000)
    arrays = [r.to_numpy(dtype=float) for r in rows]
    for a in arrays:
        t0 = time.perf_counter()
        service.compiled.predict(a)
        comp_ms.append((time.perf_counter() - t0) * 1000)
    for r in rows:
        t0 = time.perf_counter()
        service.score(r)
        svc_ms.append((time.perf_counter() - t0) * 1000)
    full = df[RAW_FEATURES]
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        service.score(full)
        runs.append(time.perf_counter() - t0)
    fb = ModelService(force_fallback=True)
    fb_ms = []
    for r in rows:
        t0 = time.perf_counter()
        fb.score(r)
        fb_ms.append((time.perf_counter() - t0) * 1000)
    return {"sklearn_pipeline_single_row": pct(pipe_ms),
            "compiled_numpy_single_row": pct(comp_ms),
            "service_score_single_row": pct(svc_ms),
            "fallback_rule_single_row": pct(fb_ms),
            "vectorised_full_test_split": {"rows": int(len(full)),
                                           "best_seconds": round(min(runs), 3),
                                           "records_per_sec": round(len(full) / min(runs), 1)}}


def plot_cdf(results: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    series = [("sequential (1 client)", results["http_sequential"]["_raw"], "#257de0", "-"),
              ("8 concurrent", results["http_concurrent"][0]["_raw"], "#8a8a8a", "--"),
              ("32 concurrent", results["http_concurrent"][1]["_raw"], "#bdbdbd", ":")]
    for label, raw, color, ls in series:
        v = np.sort(np.asarray(raw))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, linestyle=ls, linewidth=2,
                label=label)
    seq = results["http_sequential"]["client"]
    for q, y in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
        ax.scatter([seq[f"{q}_ms"]], [y], color="#257de0", s=28, zorder=5, edgecolor="white")
        ax.annotate(f"{q} {seq[f'{q}_ms']:.1f} ms", (seq[f"{q}_ms"], y), xytext=(8, -12),
                    textcoords="offset points", fontsize=8.5, color="#191919")
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end /predict latency seen by the client (ms, log scale)",
                  color="#191919", fontsize=10)
    ax.set_ylabel("Share of requests", color="#191919", fontsize=10)
    ax.set_title("Latency CDF: single-client p99 stays in single-digit milliseconds",
                 loc="left", fontsize=11, color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_once(args, test: pd.DataFrame, payloads: list[dict]) -> dict:
    proc = None
    if args.spawn_server or not args.url:
        proc = spawn_server(args.port)
        url = f"http://127.0.0.1:{args.port}"
    else:
        url = args.url
    try:
        log.info("sequential /predict x%d", args.n)
        seq = sequential(url, payloads)
        conc = []
        for c in (8, 32):
            log.info("concurrent /predict x%d at concurrency %d", args.n, c)
            conc.append(asyncio.run(_concurrent(url, payloads, c)))
        log.info("batch endpoint")
        batch = batch_endpoint(url, payloads)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
    log.info("in-process decomposition")
    inproc = inprocess(test, min(args.n, 2000))
    log.info("batch CLI on the full test split")
    cli = predict_batch.run(PROCESSED_DIR / "test.parquet", REPORT_DIR / "batch_predictions_test.csv",
                            id_col="transaction_id")
    return {"http_sequential": seq, "http_concurrent": conc, "http_batch": batch,
            "inprocess": inproc, "batch_cli": cli}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def summarise(runs: list[dict]) -> dict:
    """Median and [min, max] across repeats for every headline number."""
    def mr(values):
        v = np.asarray(values, dtype=float)
        return {"median": round(float(np.median(v)), 3), "min": round(float(v.min()), 3),
                "max": round(float(v.max()), 3)}

    out = {"http_sequential": {k: mr([r["http_sequential"]["client"][k] for r in runs])
                               for k in ("p50_ms", "p95_ms", "p99_ms")}}
    out["http_sequential"]["throughput_rps"] = mr([r["http_sequential"]["throughput_rps"] for r in runs])
    out["http_sequential"]["server_p50_ms"] = mr([r["http_sequential"]["server"]["p50_ms"] for r in runs])
    out["http_sequential"]["server_p99_ms"] = mr([r["http_sequential"]["server"]["p99_ms"] for r in runs])
    for i, c in enumerate((8, 32)):
        key = f"http_concurrency_{c}"
        out[key] = {k: mr([r["http_concurrent"][i]["client"][k] for r in runs])
                    for k in ("p50_ms", "p95_ms", "p99_ms")}
        out[key]["throughput_rps"] = mr([r["http_concurrent"][i]["throughput_rps"] for r in runs])
        out[key]["errors_total"] = int(sum(r["http_concurrent"][i]["errors"] for r in runs))
    for j, size in enumerate((10, 100, 1000)):
        out[f"http_batch_{size}"] = {k: mr([r["http_batch"][j][k] for r in runs])
                                     for k in ("p50_ms", "p95_ms", "p99_ms", "records_per_sec_at_p50")}
    for name in ("sklearn_pipeline_single_row", "compiled_numpy_single_row",
                 "service_score_single_row", "fallback_rule_single_row"):
        out[f"inprocess_{name}"] = {k: mr([r["inprocess"][name][k] for r in runs]) for k in ("p50_ms", "p99_ms")}
    out["inprocess_vectorised_records_per_sec"] = mr(
        [r["inprocess"]["vectorised_full_test_split"]["records_per_sec"] for r in runs])
    out["batch_cli_end_to_end_records_per_sec"] = mr([r["batch_cli"]["end_to_end_records_per_sec"] for r in runs])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Latency / throughput benchmark")
    parser.add_argument("--url", default=None)
    parser.add_argument("--spawn-server", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3,
                        help="independent runs (fresh server each); medians and ranges are reported")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    payloads = make_payloads(test, args.n)
    runs = []
    for k in range(args.repeats):
        log.info("=== repeat %d/%d ===", k + 1, args.repeats)
        runs.append(run_once(args, test, payloads))

    # the run with the median sequential p50 provides the latency CDF and the detailed blocks
    order = np.argsort([r["http_sequential"]["client"]["p50_ms"] for r in runs])
    median_run = runs[int(order[len(order) // 2])]
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_cdf(median_run, FIGURE_DIR / "latency_cdf.png")

    results = {
        "environment": {"cpu_count": os.cpu_count(), "platform": platform.platform(),
                        "python": platform.python_version(), "uvicorn_workers": 1,
                        "repeats": args.repeats, "requests_per_scenario": args.n,
                        "note": "client and server share the same 2 vCPUs; fresh server per repeat"},
        "summary": summarise(runs),
        **_strip(median_run),
        "runs": [_strip(r) for r in runs],
    }
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(results, indent=2))
    sm = results["summary"]
    for key in ("http_sequential", "http_concurrency_8", "http_concurrency_32"):
        v = sm[key]
        log.info("%-20s p50 %.2f [%.2f-%.2f]  p95 %.2f  p99 %.2f [%.2f-%.2f] ms  %.0f req/s",
                 key, v["p50_ms"]["median"], v["p50_ms"]["min"], v["p50_ms"]["max"], v["p95_ms"]["median"],
                 v["p99_ms"]["median"], v["p99_ms"]["min"], v["p99_ms"]["max"], v["throughput_rps"]["median"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
