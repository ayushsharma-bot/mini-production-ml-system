"""Exploratory analysis on the TRAINING partition only.

Run:  python -m src.eda      (after src.data_pipeline)

Validation and test are never opened here, so no evaluation data can shape
feature design. Produces:
  reports/figures/eda_train.png   fraud rate by hour, amount bands by class, V14 by class
  reports/eda_summary.json        the numbers quoted in the report
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURE_DIR, PROCESSED_DIR, REPORT_DIR, TARGET  # noqa: E402

log = logging.getLogger("eda")
ACCENT, GREY, LIGHT, INK, INK_2, GRID = "#257de0", "#8a8a8a", "#c4c4c4", "#191919", "#666666", "#e6e6e6"
BANDS = [(0, 2, "<2"), (2, 20, "2-20"), (20, 100, "20-\n100"), (100, 500, "100-\n500"), (500, np.inf, ">500")]


def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=7.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def summarise(tr: pd.DataFrame) -> dict:
    y = tr[TARGET].astype(int)  # int8 labels would overflow in grouped sums
    hour = ((tr["Time"] % 86400) // 3600).astype(int)
    by_hour = pd.DataFrame({"y": y, "hour": hour}).groupby("hour")["y"].agg(["size", "sum"])
    by_hour["rate_pct"] = 100 * by_hour["sum"] / by_hour["size"]
    fraud, legit = tr[y == 1], tr[y == 0]
    bands = []
    for lo, hi, label in BANDS:
        bands.append({"band_eur": label.replace("\n", ""),
                      "fraud_share": float(((fraud.Amount >= lo) & (fraud.Amount < hi)).mean()),
                      "legit_share": float(((legit.Amount >= lo) & (legit.Amount < hi)).mean())})
    night = hour.between(1, 4)
    day = hour.between(8, 22)
    return {
        "partition": "train (hours 0-33.4)", "rows": int(len(tr)), "frauds": int(y.sum()),
        "fraud_rate_by_hour_pct": {int(h): round(float(r), 4) for h, r in by_hour["rate_pct"].items()},
        "hours_1_4": {"share_of_transactions": float(night.mean()),
                      "fraud_rate_pct": float(100 * y[night].mean())},
        "hours_8_22_fraud_rate_pct": float(100 * y[day].mean()),
        "amount_median_eur": {"fraud": float(fraud.Amount.median()), "legit": float(legit.Amount.median())},
        "amount_bands": bands,
        "top_feature_medians": {c: {"fraud": float(fraud[c].median()), "legit": float(legit[c].median()),
                                    "legit_p01": float(legit[c].quantile(0.01))}
                                for c in ["V14", "V17", "V12", "V10"]},
    }


def plot(tr: pd.DataFrame, s: dict, path) -> None:
    y = tr[TARGET].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), dpi=200,
                             gridspec_kw={"width_ratios": [1.2, 1.1, 1]})

    ax = axes[0]
    hours = np.arange(24)
    rates = [s["fraud_rate_by_hour_pct"][int(h)] for h in hours]
    ax.bar(hours, rates, color=[ACCENT if 1 <= h <= 4 else LIGHT for h in hours], width=0.75)
    overall = 100 * y.mean()
    ax.axhline(overall, color=INK_2, linewidth=0.8, linestyle="--")
    ax.text(16, overall + 0.03, f"avg {overall:.2f}%", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel("hour of day (from capture start)", fontsize=7.5, color=INK)
    ax.set_ylabel("fraud rate (%)", fontsize=7.5, color=INK)
    ax.set_title("(a) Hours 1-4: 5x the daytime fraud rate", loc="left", fontsize=8, color=INK)
    _axes(ax)

    ax = axes[1]
    x = np.arange(len(BANDS))
    ax.bar(x - 0.2, [100 * b["legit_share"] for b in s["amount_bands"]], 0.38, color=LIGHT, label="legit")
    ax.bar(x + 0.2, [100 * b["fraud_share"] for b in s["amount_bands"]], 0.38, color=ACCENT, label="fraud")
    ax.set_xticks(x, [label for _, _, label in BANDS], fontsize=6.5)
    ax.set_xlabel("amount band (EUR)", fontsize=7.5, color=INK)
    ax.set_ylabel("share of class (%)", fontsize=7.5, color=INK)
    ax.set_title("(b) 40% of frauds are under EUR 2", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    _axes(ax)

    ax = axes[2]
    bins = np.linspace(-15, 5, 61)
    ax.hist(tr.loc[y == 0, "V14"].clip(-15, 5), bins=bins, density=True, color=LIGHT, label="legit")
    ax.hist(tr.loc[y == 1, "V14"].clip(-15, 5), bins=bins, density=True, color=ACCENT, alpha=0.85, label="fraud")
    ax.set_xlabel("V14 (clipped to [-15, 5])", fontsize=7.5, color=INK)
    ax.set_ylabel("density", fontsize=7.5, color=INK)
    ax.set_title("(c) V14 separates the classes", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _axes(ax)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def run() -> dict:
    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    s = summarise(tr)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot(tr, s, FIGURE_DIR / "eda_train.png")
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(s, indent=2))
    log.info("hours 1-4: %.1f%% of txns, fraud rate %.2f%% vs %.2f%% in hours 8-22",
             100 * s["hours_1_4"]["share_of_transactions"], s["hours_1_4"]["fraud_rate_pct"],
             s["hours_8_22_fraud_rate_pct"])
    return s


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
