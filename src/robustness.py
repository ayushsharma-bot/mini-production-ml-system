"""Robustness checks on the frozen modelling decisions.

Run:  python -m src.robustness      (after src.data_pipeline and src.train)

1. Rolling-origin cross-validation on train + validation (hours 0-40.3): three
   expanding windows, each validated on the next 20% of time-ordered rows. It
   checks that the model choice made on the single 57-fraud validation window
   holds on other time periods.
2. Cost sensitivity: the plateau threshold is re-derived on validation for a grid
   of alert costs and chargeback fees, then applied to test. This shows how much
   the business result depends on the assumed EUR 5 / EUR 10 costs.
3. Calibration on test: Brier score, Brier skill vs the training prior, and a
   reliability table by score band.

No modelling decision is taken from this script: the served model and its
threshold were frozen by src/train.py. Writes reports/robustness.json.
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline

from src.config import ARTIFACT_DIR, PROCESSED_DIR, RAW_FEATURES, REPORT_DIR, SEED, TARGET
from src.features import build_preprocessor
from src.metrics import fraud_loss, robust_threshold, total_cost

log = logging.getLogger("robustness")


def _lgbm(spw: float, n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(objective="binary", n_estimators=n_estimators, learning_rate=0.03,
                              num_leaves=15, min_child_samples=20, scale_pos_weight=spw,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=1.0, random_state=SEED, n_jobs=2, verbose=-1)


def rolling_origin_cv(df: pd.DataFrame, n_trees: int, neg_pos: float) -> dict:
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    cuts = [0.4, 0.6, 0.8, 1.0]
    models = {
        "lightgbm_unweighted (served config)": lambda: Pipeline(
            [("preprocess", build_preprocessor(scale=False)), ("model", _lgbm(1.0, n_trees))]),
        "lightgbm_balanced (spw = neg/pos)": lambda: Pipeline(
            [("preprocess", build_preprocessor(scale=False)), ("model", _lgbm(neg_pos, n_trees))]),
        "logistic_regression (balanced)": lambda: Pipeline(
            [("preprocess", build_preprocessor(scale=True)),
             ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))]),
    }
    folds = []
    for k in range(3):
        tr = df.iloc[: int(n * cuts[k])]
        va = df.iloc[int(n * cuts[k]): int(n * cuts[k + 1])]
        row = {"fold": k + 1, "train_rows": len(tr), "val_rows": len(va),
               "val_frauds": int(va[TARGET].sum()),
               "val_hours": [round(va["Time"].min() / 3600, 1), round(va["Time"].max() / 3600, 1)]}
        for name, make in models.items():
            m = make().fit(tr[RAW_FEATURES], tr[TARGET])
            row[name] = float(average_precision_score(va[TARGET], m.predict_proba(va[RAW_FEATURES])[:, 1]))
        log.info("fold %d: %s", k + 1, {k2: round(v, 3) for k2, v in row.items() if isinstance(v, float)})
        folds.append(row)
    summary = {name: {"mean_pr_auc": float(np.mean([f[name] for f in folds])),
                      "std_pr_auc": float(np.std([f[name] for f in folds])),
                      "wins": int(sum(max(models, key=lambda m: f[m]) == name for f in folds))}
               for name in models}
    return {"design": "expanding window on train+val; folds validate on 40-60%, 60-80%, 80-100% of rows",
            "n_trees": n_trees, "folds": folds, "summary": summary}


def cost_sensitivity(model, val: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    p_val = model.predict_proba(val[RAW_FEATURES])[:, 1]
    p_test = model.predict_proba(test[RAW_FEATURES])[:, 1]
    y_v, a_v = val[TARGET].to_numpy(), val["Amount"].to_numpy()
    y_t, a_t = test[TARGET].to_numpy(), test["Amount"].to_numpy()
    rows = []
    for alert_cost in (2.0, 5.0, 10.0, 20.0):
        for fee in (0.0, 10.0, 25.0):
            costs = {"alert_cost": alert_cost, "fee": fee}
            t, _, _ = robust_threshold(y_v, p_val, a_v, **costs)
            flagged = p_test >= t
            no_model = float(fraud_loss(y_t, a_t, fee).sum())
            cost = total_cost(y_t, flagged, a_t, **costs)
            rows.append({"alert_cost_eur": alert_cost, "fee_eur": fee, "threshold": t,
                         "test_alerts": int(flagged.sum()),
                         "test_recall": float((flagged & (y_t == 1)).sum() / y_t.sum()),
                         "test_cost_eur": cost, "test_no_model_cost_eur": no_model,
                         "test_saving_pct": 100 * (no_model - cost) / no_model})
    return rows


def calibration(model, test: pd.DataFrame, prior: float) -> dict:
    p = model.predict_proba(test[RAW_FEATURES])[:, 1]
    y = test[TARGET].to_numpy()
    brier = brier_score_loss(y, p)
    brier_prior = brier_score_loss(y, np.full(len(y), prior))
    edges = [0, 0.001, 0.01, 0.1, 0.5, 1.0000001]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            bands.append({"band": f"[{lo:g}, {min(hi, 1):g})", "n": int(m.sum()), "frauds": int(y[m].sum()),
                          "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean())})
    return {"brier": float(brier), "brier_prior_only": float(brier_prior),
            "brier_skill_score": float(1 - brier / brier_prior),
            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()), "bands": bands}


def run() -> dict:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    meta = json.loads((ARTIFACT_DIR / "model_metadata.json").read_text())
    model = joblib.load(ARTIFACT_DIR / "model_pipeline.joblib")

    cv = rolling_origin_cv(pd.concat([train, val], ignore_index=True),
                           n_trees=meta["selected_params"]["best_iteration"],
                           neg_pos=meta["neg_pos_ratio_train"])
    out = {"rolling_origin_cv": cv,
           "cost_sensitivity": cost_sensitivity(model, val, test),
           "calibration_test": calibration(model, test, float(train[TARGET].mean()))}
    (REPORT_DIR / "robustness.json").write_text(json.dumps(out, indent=2))
    for name, s in cv["summary"].items():
        log.info("%-40s mean PR-AUC %.3f +/- %.3f, best in %d/3 folds",
                 name, s["mean_pr_auc"], s["std_pr_auc"], s["wins"])
    savings = [r["test_saving_pct"] for r in out["cost_sensitivity"]]
    log.info("cost sensitivity: test saving %.1f%% to %.1f%% across 12 cost settings",
             min(savings), max(savings))
    c = out["calibration_test"]
    log.info("calibration: Brier %.5f vs prior %.5f (skill %.2f)", c["brier"], c["brier_prior_only"],
             c["brier_skill_score"])
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
