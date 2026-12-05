"""Metric helpers shared by training (threshold selection) and evaluation.

Business cost model (see src/config.py):
    cost = ALERT_COST * (#alerts) + sum over missed frauds of (amount + CHARGEBACK_FEE)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.config import ALERT_COST_EUR, CHARGEBACK_FEE_EUR


def fraud_loss(y, amount, fee: float = CHARGEBACK_FEE_EUR) -> np.ndarray:
    """Per-transaction loss if the fraud is missed (0 for legitimate rows)."""
    y = np.asarray(y)
    return np.where(y == 1, np.asarray(amount, dtype=float) + fee, 0.0)


def total_cost(y, flagged, amount, alert_cost: float = ALERT_COST_EUR,
               fee: float = CHARGEBACK_FEE_EUR) -> float:
    flagged = np.asarray(flagged, dtype=bool)
    missed = fraud_loss(y, amount, fee)[~flagged].sum()
    return float(alert_cost * flagged.sum() + missed)


def cost_curve(y, score, amount, alert_cost: float = ALERT_COST_EUR,
               fee: float = CHARGEBACK_FEE_EUR):
    """Cost for every distinct threshold t (flag if score >= t), vectorised.

    Returns (thresholds, cost, n_alerts, recall, precision) sorted by descending threshold.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    loss = fraud_loss(y, amount, fee)
    order = np.argsort(-score, kind="stable")
    s_sorted, y_sorted, loss_sorted = score[order], y[order], loss[order]
    # last index of each run of equal scores -> flagging everything up to it
    last = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    alerts = last + 1
    caught_loss = np.cumsum(loss_sorted)[last]
    tp = np.cumsum(y_sorted)[last]
    cost = alert_cost * alerts + (loss.sum() - caught_loss)
    recall = tp / max(y.sum(), 1)
    precision = tp / alerts
    thresholds = s_sorted[last]
    # prepend the "flag nothing" policy
    return (
        np.r_[np.inf, thresholds],
        np.r_[loss.sum(), cost],
        np.r_[0, alerts],
        np.r_[0.0, recall],
        np.r_[1.0, precision],
    )


def best_threshold(y, score, amount, **costs) -> tuple[float, float]:
    """Raw argmin of the cost curve (can sit on a cliff edge with few positives)."""
    thr, cost, *_ = cost_curve(y, score, amount, **costs)
    i = int(np.argmin(cost))
    return float(thr[i]), float(cost[i])


def robust_threshold(y, score, amount, tol: float = 0.01, **costs) -> tuple[float, float, dict]:
    """Centre of the near-optimal plateau of the cost curve.

    With ~60 positives the cost curve is a staircase and its argmin often sits
    exactly on one fraud's score, so a tiny score shift on new data misses that
    fraud. Instead take every threshold whose cost is within ``tol`` of the
    minimum and use the median of them: same expected cost, more margin.
    ``costs`` optionally overrides alert_cost / fee (used by the sensitivity analysis).
    """
    thr, cost, *_ = cost_curve(y, score, amount, **costs)
    finite = np.isfinite(thr)
    min_cost = cost.min()
    if cost[0] == min_cost:  # flagging nothing is optimal (e.g. a constant scorer)
        return float("inf"), float(cost[0]), {"plateau_low": None, "plateau_high": None,
                                              "n_candidates": 0, "argmin_cost": float(min_cost)}
    cand = np.sort(thr[finite & (cost <= min_cost * (1 + tol))])
    t = float(np.median(cand))
    i = int(np.searchsorted(-thr, -t, side="right") - 1)  # cost of flagging score >= t
    return t, float(cost[i]), {"plateau_low": float(cand[0]), "plateau_high": float(cand[-1]),
                               "n_candidates": int(len(cand)), "argmin_cost": float(min_cost)}


def recall_at_precision(y, score, min_precision: float) -> float:
    precision, recall, _ = precision_recall_curve(y, score)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def classification_summary(y, score, amount, threshold: float) -> dict:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    flagged = score >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    loss = fraud_loss(y, amount)
    no_model_cost = float(loss.sum())
    cost = total_cost(y, flagged, amount)
    single_class = len(np.unique(y)) < 2
    return {
        "pr_auc": float(average_precision_score(y, score)) if not single_class else float("nan"),
        "roc_auc": float(roc_auc_score(y, score)) if not single_class else float("nan"),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_at_p80": recall_at_precision(y, score, 0.80),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "alerts": tp + fp,
        "alert_rate_pct": 100 * (tp + fp) / len(y),
        "fraud_eur_caught": float(loss[flagged].sum() - CHARGEBACK_FEE_EUR * tp),
        "fraud_eur_total": float(loss.sum() - CHARGEBACK_FEE_EUR * (y == 1).sum()),
        "cost_eur": cost,
        "cost_no_model_eur": no_model_cost,
        "cost_saving_pct": 100 * (no_model_cost - cost) / no_model_cost if no_model_cost else 0.0,
    }
