"""Held-out evaluation on the test partition (the only module that reads it).

Run:  python -m src.evaluate

Loads the *serialised* artifacts (proving they are self-contained), scores the
test split with every model at the threshold that was frozen on validation,
and writes:
  reports/metrics.json        test metrics, bootstrap CIs, confusion matrices
  reports/figures/*.png       PR curves, cost curve, score distributions, importances
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from src.config import ARTIFACT_DIR, FIGURE_DIR, PROCESSED_DIR, RAW_FEATURES, REPORT_DIR, SEED, TARGET  # noqa: E402
from src.metrics import best_threshold, classification_summary, cost_curve, total_cost  # noqa: E402

log = logging.getLogger("evaluate")

# chart styling: one accent (the production model), everything else recessive grey
ACCENT, GREY, LIGHT_GREY = "#257de0", "#8a8a8a", "#c4c4c4"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"lightgbm": (ACCENT, "-", 2.0), "logistic_regression": (GREY, "-", 1.6),
         "heuristic_rule": (GREY, "--", 1.4), "dummy_prior": (LIGHT_GREY, ":", 1.4)}
LABELS = {"lightgbm": "LightGBM", "logistic_regression": "Logistic regression (balanced)",
          "heuristic_rule": "Heuristic rule", "dummy_prior": "Dummy prior"}


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_models():
    rule = json.loads((ARTIFACT_DIR / "fallback_rule.json").read_text())
    thresholds = json.loads((ARTIFACT_DIR / "baselines" / "thresholds.json").read_text())
    models = {
        "dummy_prior": joblib.load(ARTIFACT_DIR / "baselines" / "dummy_prior.joblib"),
        "logistic_regression": joblib.load(ARTIFACT_DIR / "baselines" / "logistic_regression.joblib"),
        "lightgbm": joblib.load(ARTIFACT_DIR / "model_pipeline.joblib"),
    }
    return models, rule, thresholds


def score_all(models, rule, X) -> dict[str, np.ndarray]:
    scores = {k: m.predict_proba(X)[:, 1] for k, m in models.items()}
    scores["heuristic_rule"] = rule["sign"] * X[rule["feature"]].to_numpy(dtype=float)
    return scores


def bootstrap(y, amount, scores: dict, thresholds: dict, n: int = 1000) -> dict:
    """Stratified bootstrap of the test set: CIs for PR-AUC, cost, and the paired PR-AUC gap."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keys = ["lightgbm", "logistic_regression", "heuristic_rule"]
    ap = {k: [] for k in keys}
    cost = {k: [] for k in keys}
    gap = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        yb, ab = y[idx], amount[idx]
        for k in keys:
            s = scores[k][idx]
            ap[k].append(average_precision_score(yb, s))
            cost[k].append(total_cost(yb, s >= thresholds[k], ab))
        gap.append(ap["lightgbm"][-1] - ap["logistic_regression"][-1])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "n_resamples": n,
        "pr_auc_ci95": {k: ci(v) for k, v in ap.items()},
        "cost_eur_ci95": {k: ci(v) for k, v in cost.items()},
        "pr_auc_gap_lgbm_minus_logreg_ci95": ci(gap),
        "p_lgbm_pr_auc_le_logreg": float(np.mean(np.asarray(gap) <= 0)),
    }


# --------------------------------------------------------------------------- figures
def plot_pr_curves(y, scores, metrics, path):
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    for key in ["dummy_prior", "heuristic_rule", "logistic_regression", "lightgbm"]:
        color, ls, lw = STYLE[key]
        p, r, _ = precision_recall_curve(y, scores[key])
        ax.plot(r, p, color=color, linestyle=ls, linewidth=lw,
                label=f"{LABELS[key]}  (PR-AUC {metrics[key]['pr_auc']:.3f})")
    m = metrics["lightgbm"]
    ax.scatter([m["recall"]], [m["precision"]], s=46, color=ACCENT, zorder=5,
               edgecolor="white", linewidth=1.5)
    ax.annotate(f"t = {m['threshold']:.3f}\nP {m['precision']:.2f}, R {m['recall']:.2f}",
                (m["recall"], m["precision"]), xytext=(0.615, 0.505), textcoords="data",
                fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    ax.set_xlabel("Recall (share of frauds caught)", color=INK, fontsize=10)
    ax.set_ylabel("Precision (share of alerts that are fraud)", color=INK, fontsize=10)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_title("Test split: LightGBM has the highest PR-AUC; dot = frozen operating point",
                 loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost_curve(y, score, amount, threshold, plateau, path, title):
    thr, cost, alerts, recall, _ = cost_curve(y, score, amount)
    keep = np.isfinite(thr) & (thr > 1e-4)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    if plateau.get("plateau_low") is not None:
        ax.axvspan(plateau["plateau_low"], plateau["plateau_high"], color=ACCENT, alpha=0.08, lw=0)
        ax.text(np.sqrt(plateau["plateau_low"] * plateau["plateau_high"]), cost[0] * 0.04,
                "within 1%\nof min cost", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.plot(thr[keep], cost[keep], color=ACCENT, linewidth=2, drawstyle="steps-post")
    ax.axhline(cost[0], color=GREY, linestyle="--", linewidth=1)
    ax.text(0.02, cost[0], " no model: every fraud is lost", ha="left", va="bottom",
            fontsize=8.5, color=INK_2, transform=ax.get_yaxis_transform())
    i = int(np.searchsorted(-thr, -threshold, side="right") - 1)
    ax.axvline(threshold, color=INK, linewidth=0.9)
    ax.annotate(f"chosen t = {threshold:.3f}: cost EUR {cost[i]:,.0f},\n{alerts[i]} alerts, "
                f"recall {recall[i]:.2f}", (threshold, cost[i]), xytext=(-14, 40),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Decision threshold on fraud probability (log scale)", color=INK, fontsize=10)
    ax.set_ylabel("Total cost (EUR)", color=INK, fontsize=10)
    ax.set_ylim(0, cost[0] * 1.08)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_score_distribution(y, score, threshold, path):
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    bins = np.linspace(-6, 0, 61)
    ax.hist(np.log10(np.clip(score[y == 0], 1e-6, 1)), bins=bins, color=LIGHT_GREY,
            label="legitimate", density=True)
    ax.hist(np.log10(np.clip(score[y == 1], 1e-6, 1)), bins=bins, color=ACCENT, alpha=0.85,
            label="fraud", density=True)
    ax.axvline(np.log10(threshold), color=INK, linewidth=1)
    ax.text(np.log10(threshold), ax.get_ylim()[1] * 0.92, "  threshold", fontsize=8.5, color=INK)
    ax.set_xlabel("log10 fraud probability", color=INK, fontsize=10)
    ax.set_ylabel("density", color=INK, fontsize=10)
    ax.set_title("Test split: fraud and legitimate scores separate by ~3 orders of magnitude",
                 loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(importance: dict, path, top: int = 12):
    s = pd.Series(importance).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    colors = [ACCENT if i >= len(s) - 3 else LIGHT_GREY for i in range(len(s))]
    ax.barh(s.index, 100 * s.values, color=colors, height=0.62)
    for i, v in enumerate(s.values):
        ax.text(100 * v + 0.4, i, f"{100 * v:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Share of total split gain (%)", color=INK, fontsize=10)
    ax.set_title(f"Top {top} features by LightGBM gain", loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_model_results(y, scores, metrics, y_val, p_val, amount_val, threshold, plateau, path):
    """Report figure: (a) test PR curves, (b) validation cost curve with the plateau threshold."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=200)
    for key in ["dummy_prior", "heuristic_rule", "logistic_regression", "lightgbm"]:
        color, ls, lw = STYLE[key]
        p, r, _ = precision_recall_curve(y, scores[key])
        ax.plot(r, p, color=color, linestyle=ls, linewidth=lw * 0.8,
                label=f"{LABELS[key].split(' (')[0]} ({metrics[key]['pr_auc']:.3f})")
    m = metrics["lightgbm"]
    ax.scatter([m["recall"]], [m["precision"]], s=26, color=ACCENT, zorder=5, edgecolor="white", linewidth=1)
    ax.annotate(f"t = {m['threshold']:.3f}\nP {m['precision']:.2f}, R {m['recall']:.2f}",
                (m["recall"], m["precision"]), xytext=(0.6, 0.5), textcoords="data", fontsize=7, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.7})
    ax.set_xlabel("recall", fontsize=7.5, color=INK)
    ax.set_ylabel("precision", fontsize=7.5, color=INK)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_title("(a) Test PR curves (PR-AUC in brackets)", loc="left", fontsize=8, color=INK)
    _style_axes(ax)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", labelcolor=INK)

    thr, cost, alerts, recall, _ = cost_curve(y_val, p_val, amount_val)
    keep = np.isfinite(thr) & (thr > 1e-4)
    if plateau.get("plateau_low") is not None:
        bx.axvspan(plateau["plateau_low"], plateau["plateau_high"], color=ACCENT, alpha=0.08, lw=0)
    bx.plot(thr[keep], cost[keep], color=ACCENT, linewidth=1.6, drawstyle="steps-post")
    bx.axhline(cost[0], color=GREY, linestyle="--", linewidth=0.8)
    bx.text(0.02, cost[0], " no model", ha="left", va="bottom", fontsize=7, color=INK_2,
            transform=bx.get_yaxis_transform())
    i = int(np.searchsorted(-thr, -threshold, side="right") - 1)
    bx.axvline(threshold, color=INK, linewidth=0.8)
    bx.annotate(f"t = {threshold:.3f}\nEUR {cost[i]:,.0f}, {alerts[i]} alerts", (threshold, cost[i]),
                xytext=(-10, 30), textcoords="offset points", ha="right", fontsize=7, color=INK)
    bx.set_xscale("log")
    bx.set_ylim(0, cost[0] * 1.1)
    bx.set_xlabel("threshold (log scale); band = within 1% of min cost", fontsize=7.5, color=INK)
    bx.set_ylabel("validation cost (EUR)", fontsize=7.5, color=INK)
    bx.set_title("(b) Cost is flat across a wide band", loc="left", fontsize=8, color=INK)
    _style_axes(bx)
    bx.tick_params(labelsize=7)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def run() -> dict:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    X, y, amount = test[RAW_FEATURES], test[TARGET].to_numpy(), test["Amount"].to_numpy()
    models, rule, thresholds = load_models()

    scores = score_all(models, rule, X)
    metrics = {k: classification_summary(y, s, amount, thresholds[k]) for k, s in scores.items()}
    boot = bootstrap(y, amount, scores, thresholds)

    # how much did freezing the threshold on validation cost us? (hindsight, for analysis only)
    hindsight_thr, hindsight_cost = best_threshold(y, scores["lightgbm"], amount)
    threshold_transfer = {
        "val_frozen_threshold": thresholds["lightgbm"],
        "val_frozen_cost_eur": metrics["lightgbm"]["cost_eur"],
        "hindsight_best_threshold_on_test": hindsight_thr,
        "hindsight_best_cost_eur": hindsight_cost,
    }

    # error analysis: what do the missed frauds look like?
    flagged = scores["lightgbm"] >= thresholds["lightgbm"]
    missed = test[(y == 1) & ~flagged]
    caught = test[(y == 1) & flagged]
    error_analysis = {
        "missed_count": int(len(missed)),
        "missed_amount_median_eur": float(missed["Amount"].median()) if len(missed) else 0.0,
        "missed_amount_sum_eur": float(missed["Amount"].sum()),
        "caught_amount_median_eur": float(caught["Amount"].median()) if len(caught) else 0.0,
        "false_positive_amount_median_eur": float(test.loc[(y == 0) & flagged, "Amount"].median()),
    }

    out = {"test_rows": int(len(y)), "test_frauds": int(y.sum()), "models": metrics,
           "bootstrap": boot, "threshold_transfer": threshold_transfer,
           "error_analysis": error_analysis}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))

    # figures
    summary = json.loads((REPORT_DIR / "training_summary.json").read_text())
    plot_pr_curves(y, scores, metrics, FIGURE_DIR / "pr_curves_test.png")
    p_val = models["lightgbm"].predict_proba(val[RAW_FEATURES])[:, 1]
    plot_cost_curve(val[TARGET].to_numpy(), p_val, val["Amount"].to_numpy(), thresholds["lightgbm"],
                    summary["threshold_selection"], FIGURE_DIR / "cost_vs_threshold_val.png",
                    "Validation cost is flat across a wide band; the threshold sits mid-plateau")
    plot_score_distribution(y, scores["lightgbm"], thresholds["lightgbm"],
                            FIGURE_DIR / "score_distribution_test.png")
    plot_importance(summary["feature_importance_gain"], FIGURE_DIR / "feature_importance.png")
    plot_model_results(y, scores, metrics, val[TARGET].to_numpy(), p_val, val["Amount"].to_numpy(),
                       thresholds["lightgbm"], summary["threshold_selection"],
                       FIGURE_DIR / "model_results.png")

    for k in ["dummy_prior", "heuristic_rule", "logistic_regression", "lightgbm"]:
        m = metrics[k]
        log.info("%-20s PR-AUC %.4f  P %.3f  R %.3f  F1 %.3f  cost EUR %8.0f  saving %5.1f%%",
                 k, m["pr_auc"], m["precision"], m["recall"], m["f1"], m["cost_eur"],
                 m["cost_saving_pct"])
    log.info("LightGBM PR-AUC 95%% CI %s", boot["pr_auc_ci95"]["lightgbm"])
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
