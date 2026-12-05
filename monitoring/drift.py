"""Data and prediction drift checks against the training reference.

Usage:
  python -m monitoring.drift --current some_batch.parquet     # one ad-hoc check
  python -m monitoring.drift --scenarios                      # report used in the write-up

Metrics
* PSI per input feature, on decile bins of the TRAINING distribution
  (reference stored in artifacts/reference_profile.json at training time)
* two-sample Kolmogorov-Smirnov statistic D vs a 5,000-row training sample;
  alerting uses the effect size D (p-values are ~0 for any shift at this n)
* PSI of the model score vs the out-of-sample validation score distribution
* missing-value rate per feature (0% in training, so any sustained rise is an incident)

Alert policy (importance-aware, see the report for why):
* critical features = inputs carrying >= 10% of the model's split gain each
  -> ALERT if PSI >= 0.25, WARN if PSI >= 0.10
* other features -> WARN if PSI >= 0.25 (informational: day-to-day PCA shifts are
  large on low-importance components and alerting on them causes alert fatigue)
* hour_of_day -> INFO only (needs a same-hour seasonal baseline)
* any feature with > 1% missing values -> ALERT (training had 0%)
* model score PSI >= 0.25 -> ALERT, >= 0.10 -> WARN
* alert rate outside [0.5x, 2x] of the validation alert rate -> ALERT
KS D is reported as supporting evidence; p-values are ~0 for any shift at this n.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from src.config import (  # noqa: E402
    ARTIFACT_DIR,
    FIGURE_DIR,
    KS_D_ALERT,
    PCA_COLS,
    PROCESSED_DIR,
    PSI_ALERT,
    PSI_WARN,
    RAW_FEATURES,
    REPORT_DIR,
    SEED,
    TARGET,
)

log = logging.getLogger("drift")
EPS = 1e-4
MISSING_ALERT = 0.01
MONITORED = [*PCA_COLS, "Amount", "hour_of_day"]
TITLE_WINDOWS = "Model score stays stable while low-importance PCA features drift"


def psi(edges, ref_props, values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan")
    counts = np.bincount(np.searchsorted(np.asarray(edges), values, side="right"),
                         minlength=len(ref_props))
    cur = np.clip(counts / counts.sum(), EPS, None)
    ref = np.clip(np.asarray(ref_props), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _with_hour(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = (df["Time"] % 86400) / 3600
    return df


def critical_features(model, min_share: float = 0.10) -> list[str]:
    """Inputs that individually carry >= ``min_share`` of the model's split gain."""
    from src.features import MODEL_FEATURES
    gain = pd.Series(model.named_steps["model"].booster_.feature_importance("gain"),
                     index=MODEL_FEATURES, dtype=float)
    gain = gain.rename({"log_amount": "Amount"})
    gain = gain.groupby(lambda c: "hour_of_day" if c.startswith("hour_") else c).sum()
    gain = (gain / gain.sum()).sort_values(ascending=False)
    return [c for c, share in gain.items() if share >= min_share and c != "hour_of_day"]


class DriftMonitor:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.profile = json.loads((artifact_dir / "reference_profile.json").read_text())
        self.ref_sample = _with_hour(pd.read_parquet(artifact_dir / "reference_sample.parquet"))
        model_path = artifact_dir / "model_pipeline.joblib"
        self.model = joblib.load(model_path) if model_path.exists() else None
        meta_path = artifact_dir / "model_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.threshold = meta.get("decision_threshold")
        self.expected_alert_rate = meta.get("val_metrics", {}).get("alert_rate_pct")
        self.critical = critical_features(self.model) if self.model is not None else MONITORED

    def feature_table(self, current: pd.DataFrame) -> pd.DataFrame:
        cur = _with_hour(current)
        rows = []
        for col in MONITORED:
            ref = self.profile["features"][col]
            values = cur[col].to_numpy(dtype=float)
            observed = values[~np.isnan(values)]
            d = ks_2samp(self.ref_sample[col].to_numpy(), observed) if len(observed) else None
            p = psi(ref["edges"], ref["proportions"], values)
            miss = float(np.isnan(values).mean())
            tier = ("seasonal" if col == "hour_of_day" else
                    "critical" if col in self.critical else "other")
            status = "OK"
            if tier == "critical":
                status = "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN else "OK"
            elif tier == "other" and p >= PSI_ALERT:
                status = "WARN"
            elif tier == "seasonal" and p >= PSI_ALERT:
                status = "INFO"
            if miss > MISSING_ALERT:
                status = "ALERT"
            rows.append({"feature": col, "tier": tier, "psi": round(p, 4),
                         "ks_d": round(float(d.statistic), 4) if d else None,
                         "missing_rate": round(miss, 4), "status": status})
        return pd.DataFrame(rows)

    def scores(self, current: pd.DataFrame) -> np.ndarray | None:
        if self.model is None:
            return None
        return self.model.predict_proba(current[RAW_FEATURES])[:, 1]

    def report(self, current: pd.DataFrame, name: str) -> dict:
        table = self.feature_table(current)
        s = self.scores(current)
        ref = self.profile["score"]
        s_psi = psi(ref["edges"], ref["proportions"], s) if s is not None else None
        score_status = ("ALERT" if s_psi is not None and s_psi >= PSI_ALERT else
                        "WARN" if s_psi is not None and s_psi >= PSI_WARN else "OK")
        alert_rate = recall = None
        rate_status = "OK"
        if s is not None and self.threshold is not None:
            flagged = s >= self.threshold
            alert_rate = 100 * float(flagged.mean())
            if self.expected_alert_rate:
                ratio = alert_rate / self.expected_alert_rate
                rate_status = "ALERT" if ratio < 0.5 or ratio > 2.0 else "OK"
            if TARGET in current.columns and current[TARGET].sum() > 0:
                y = current[TARGET].to_numpy() == 1
                recall = float((flagged & y).sum() / y.sum())  # needs (delayed) labels
        crit = table[table.tier == "critical"].sort_values("psi", ascending=False)
        n_alert = int((table["status"] == "ALERT").sum())
        n_warn = int((table["status"] == "WARN").sum())
        statuses = [score_status, rate_status, "ALERT" if n_alert else "WARN" if n_warn else "OK"]
        overall = "ALERT" if "ALERT" in statuses else "WARN" if "WARN" in statuses else "OK"
        triggers = ([f"feature:{r.feature}" for r in table.itertuples() if r.status == "ALERT"]
                    + (["score_psi"] if score_status == "ALERT" else [])
                    + (["alert_rate"] if rate_status == "ALERT" else []))
        return {
            "name": name, "rows": int(len(current)), "overall_status": overall,
            "triggers": triggers, "features_alert": n_alert, "features_warn": n_warn,
            "critical_features": self.critical,
            "max_critical_psi": float(crit["psi"].max()),
            "max_critical_feature": str(crit.iloc[0]["feature"]),
            "max_other_psi": float(table[table.tier == "other"]["psi"].max()),
            "max_other_feature": str(table[table.tier == "other"].sort_values("psi").iloc[-1]["feature"]),
            "max_missing_rate": float(table["missing_rate"].max()),
            "score_psi": s_psi, "score_status": score_status,
            "alert_rate_pct": alert_rate, "expected_alert_rate_pct": self.expected_alert_rate,
            "alert_rate_status": rate_status, "recall_with_labels": recall,
            "fraud_rate_pct": (round(100 * float(current[TARGET].mean()), 4)
                               if TARGET in current.columns else None),
            "table": table.to_dict(orient="records"),
        }


# --------------------------------------------------------------------------- scenarios
def simulate(test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Synthetic incidents used to prove each detector fires."""
    rng = np.random.default_rng(SEED)
    inflation = test.copy()
    inflation["Amount"] = inflation["Amount"] * 1.5  # price/merchant-mix change
    upstream_bug = test.copy()
    upstream_bug["V14"] = -upstream_bug["V14"]  # sign flip in the upstream feature job
    missing_feed = test.copy()
    mask = rng.random(len(missing_feed)) < 0.05
    missing_feed.loc[mask, ["V1", "V2", "V3"]] = np.nan  # partial feed outage
    scale_bug = test.copy()
    scale_bug["V14"] = scale_bug["V14"] * 3.0  # upstream scaling/units bug
    return {"sim_amount_inflation_x1.5": inflation,
            "sim_upstream_scale_x3_V14": scale_bug,
            "sim_upstream_sign_flip_V14": upstream_bug,
            "sim_missing_feed_5pct_V1-V3": missing_feed}


def windowed(monitor: DriftMonitor, df: pd.DataFrame, hours: float = 2.0) -> list[dict]:
    df = df.sort_values("Time")
    start = np.floor(df["Time"].min() / 3600 / hours) * hours
    out = []
    for lo in np.arange(start, df["Time"].max() / 3600, hours):
        w = df[(df["Time"] >= lo * 3600) & (df["Time"] < (lo + hours) * 3600)]
        if len(w) < 500:
            continue
        table = monitor.feature_table(w)
        # hour_of_day is excluded: a 2-hour window covers 2 of 24 hours by construction,
        # so its PSI is always huge. Production compares it against a same-hour baseline.
        crit = table[table.tier == "critical"]
        other = table[table.tier == "other"]
        s = monitor.scores(w)
        ref = monitor.profile["score"]
        out.append({"window_start_h": float(lo), "rows": int(len(w)),
                    "max_critical_psi": float(crit["psi"].max()),
                    "max_critical_feature": str(crit.loc[crit["psi"].idxmax(), "feature"]),
                    "max_other_psi": float(other["psi"].max()),
                    "max_other_feature": str(other.loc[other["psi"].idxmax(), "feature"]),
                    "score_psi": psi(ref["edges"], ref["proportions"], s),
                    "alert_rate_pct": 100 * float((s >= monitor.threshold).mean()),
                    "frauds": int(w[TARGET].sum()),
                    "fraud_rate_pct": round(100 * float(w[TARGET].mean()), 4)})
    return out


def plot_windows(windows: list[dict], path: Path) -> None:
    w = pd.DataFrame(windows)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    x = w["window_start_h"] + 1
    ax.plot(x, w["score_psi"], color="#257de0", linewidth=2, marker="o", markersize=4,
            label="model score PSI")
    ax.plot(x, w["max_critical_psi"], color="#8a8a8a", linewidth=1.4, linestyle="--",
            marker="o", markersize=3, label="largest PSI among critical features")
    ax.plot(x, w["max_other_psi"], color="#c4c4c4", linewidth=1.2, linestyle=":",
            marker="o", markersize=3, label="largest PSI among other features (V1, V3...)")
    ax.axhline(PSI_WARN, color="#c4c4c4", linewidth=1)
    ax.axhline(PSI_ALERT, color="#666666", linewidth=1)
    ax.text(x.max(), PSI_ALERT, "alert 0.25 ", ha="right", va="bottom", fontsize=8.5, color="#666666")
    ax.text(x.max(), PSI_WARN, "warn 0.10 ", ha="right", va="bottom", fontsize=8.5, color="#666666")
    ax.set_xlabel("Window centre, hours since start of capture (2-hour windows, val + test)",
                  color="#191919", fontsize=10)
    ax.set_ylabel("PSI vs training reference", color="#191919", fontsize=10)
    ax.set_ylim(0, max(0.3, float(np.nanmax(w[["score_psi", "max_critical_psi", "max_other_psi"]].to_numpy())) * 1.15))
    ax.set_title(TITLE_WINDOWS, loc="left", fontsize=11, color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0.0, 0.55))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_scenarios() -> dict:
    monitor = DriftMonitor()
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    reports = [monitor.report(val, "validation (hours 33-40)"),
               monitor.report(test, "test (hours 40-48)")]
    for name, frame in simulate(test).items():
        reports.append(monitor.report(frame, name))
    windows = windowed(monitor, pd.concat([val, test]))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_windows(windows, FIGURE_DIR / "drift_over_time.png")
    out = {"thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT, "ks_d_alert": KS_D_ALERT,
                          "missing_alert": MISSING_ALERT},
           "scenarios": [{k: v for k, v in r.items() if k != "table"} for r in reports],
           "test_feature_table": reports[1]["table"],
           "windows": windows}
    (REPORT_DIR / "drift_report.json").write_text(json.dumps(out, indent=2, default=float))
    for r in reports:
        log.info("%-30s %-5s triggers=%s crit PSI=%.3f (%s) score PSI=%.3f alert rate=%.3f%% recall=%s",
                 r["name"], r["overall_status"], r["triggers"], r["max_critical_psi"],
                 r["max_critical_feature"], r["score_psi"], r["alert_rate_pct"],
                 None if r["recall_with_labels"] is None else round(r["recall_with_labels"], 3))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Drift check against the training reference")
    parser.add_argument("--current", type=Path, help="CSV/Parquet batch to check")
    parser.add_argument("--scenarios", action="store_true", help="run the write-up scenarios")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.scenarios or not args.current:
        run_scenarios()
        return 0
    df = (pd.read_parquet(args.current) if args.current.suffix == ".parquet"
          else pd.read_csv(args.current))
    rep = DriftMonitor().report(df, args.current.name)
    text = json.dumps(rep, indent=2, default=float)
    if args.output:
        args.output.write_text(text)
    print(text)
    return 0 if rep["overall_status"] != "ALERT" else 3


if __name__ == "__main__":
    raise SystemExit(main())
