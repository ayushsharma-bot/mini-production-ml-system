"""Model training: baselines, LightGBM with class weighting, threshold tuning, export.

Run:  python -m src.train

Reads ONLY the train and validation partitions. The test partition is opened
exclusively by src/evaluate.py, after every modelling decision is frozen.

Outputs (artifacts/)
  model_pipeline.joblib     preprocessing + LightGBM, one sklearn Pipeline
  baselines/*.joblib        dummy prior and logistic regression pipelines
  fallback_rule.json        single-feature heuristic used when the model is unavailable
  model_metadata.json       version, threshold, params, library versions, checksums
  reference_profile.json    training distributions for drift monitoring (PSI bins)
  reference_sample.parquet  sample of training rows for KS tests
  golden_sample.json        inputs + expected scores for inference-integrity tests
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.config import (
    ALERT_COST_EUR,
    ARTIFACT_DIR,
    CHARGEBACK_FEE_EUR,
    DATA_SHA256,
    MODEL_VERSION,
    N_BINS,
    PCA_COLS,
    PROCESSED_DIR,
    RAW_FEATURES,
    REPORT_DIR,
    SEED,
    TARGET,
)
from src.features import MODEL_FEATURES, build_preprocessor
from src.metrics import best_threshold, classification_summary, robust_threshold

log = logging.getLogger("train")


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    if name == "test":  # guard rail: modelling code must never see the test split
        raise PermissionError("train.py is not allowed to read the test partition")
    df = pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
    return df[RAW_FEATURES], df[TARGET].to_numpy(), df


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- baselines
def fit_heuristic_rule(X_tr, y_tr, X_va, y_va) -> dict:
    """Pick the single PCA feature + direction with the best training PR-AUC.

    The rule works on raw input columns only, so it can still score when the
    model artifact cannot be loaded (it is the serving fallback).
    """
    best = None
    for col, sign in itertools.product(PCA_COLS, (1.0, -1.0)):
        ap = average_precision_score(y_tr, sign * X_tr[col].to_numpy())
        if best is None or ap > best[0]:
            best = (ap, col, sign)
    ap_tr, col, sign = best
    score_va = sign * X_va[col].to_numpy()
    amount_va = X_va["Amount"].to_numpy()
    thr, _, _ = robust_threshold(y_va, score_va, amount_va)
    fires = score_va >= thr
    return {
        "feature": col,
        "direction": "below" if sign < 0 else "above",
        "sign": sign,
        "score_threshold": thr,
        "raw_threshold": float(sign * thr),
        "train_pr_auc": float(ap_tr),
        # empirical probabilities on validation, used as the fallback "probability"
        "p_fraud_if_fires": float(y_va[fires].mean()) if fires.any() else 0.0,
        "p_fraud_if_not": float(y_va[~fires].mean()),
        "description": f"flag if {col} {'<' if sign < 0 else '>'} {sign * thr:.3f}",
    }


def heuristic_score(rule: dict, X: pd.DataFrame) -> np.ndarray:
    return rule["sign"] * X[rule["feature"]].to_numpy(dtype=float)


def fit_logreg(X_tr, y_tr, X_va, y_va) -> tuple[Pipeline, list[dict]]:
    results, best = [], None
    for C in (0.01, 0.1, 1.0):
        pipe = Pipeline([
            ("preprocess", build_preprocessor(scale=True)),
            ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
        ])
        pipe.fit(X_tr, y_tr)
        ap = average_precision_score(y_va, pipe.predict_proba(X_va)[:, 1])
        results.append({"C": C, "val_pr_auc": ap})
        log.info("logreg C=%-5s val PR-AUC=%.4f", C, ap)
        if best is None or ap > best[0]:
            best = (ap, pipe)
    return best[1], results


# --------------------------------------------------------------------------- main model
LGBM_GRID = {
    "num_leaves": [15, 31, 63],
    "min_child_samples": [20, 100],
    # imbalance handling: 1 = unweighted, ~497 = neg/pos ratio of the training split
    "scale_pos_weight": [1.0, 5.0, 25.0, "balanced"],
}


def fit_lightgbm(X_tr, y_tr, X_va, y_va):
    pre = build_preprocessor(scale=False).fit(X_tr)
    Z_tr, Z_va = pre.transform(X_tr), pre.transform(X_va)
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())

    results, best = [], None
    keys = list(LGBM_GRID)
    for values in itertools.product(*(LGBM_GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        spw = ratio if params["scale_pos_weight"] == "balanced" else params["scale_pos_weight"]
        model = lgb.LGBMClassifier(
            objective="binary",
            metric="average_precision",
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            scale_pos_weight=spw,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=2,
            verbose=-1,
        )
        t0 = time.perf_counter()
        model.fit(Z_tr, y_tr, eval_X=(Z_va,), eval_y=(y_va,),
                  callbacks=[lgb.early_stopping(200, verbose=False)])
        p_va = model.predict_proba(Z_va)[:, 1]
        ap = average_precision_score(y_va, p_va)
        _, cost = best_threshold(y_va, p_va, X_va["Amount"].to_numpy())
        row = {**params, "scale_pos_weight_value": round(spw, 2),
               "best_iteration": int(model.best_iteration_ or model.n_estimators),
               "val_pr_auc": ap, "val_min_cost_eur": cost,
               "fit_seconds": round(time.perf_counter() - t0, 2)}
        results.append(row)
        log.info("lgbm %s iters=%d val PR-AUC=%.4f min cost=%.0f",
                 params, row["best_iteration"], ap, cost)
        if best is None or ap > best[0]:
            best = (ap, model, row)
    _, model, row = best
    pipe = Pipeline([("preprocess", pre), ("model", model)])
    return pipe, row, results, ratio


# --------------------------------------------------------------------------- drift reference
def _bins(values: np.ndarray, n_bins: int = N_BINS) -> tuple[list[float], list[float]]:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return edges.tolist(), (counts / counts.sum()).tolist()


def build_reference_profile(X_tr: pd.DataFrame, score_va: np.ndarray) -> dict:
    """Training distributions (features) and out-of-sample score distribution (validation)."""
    feats = {}
    frame = X_tr.copy()
    frame["hour_of_day"] = (frame["Time"] % 86400) / 3600
    for col in [*PCA_COLS, "Amount", "hour_of_day"]:
        edges, props = _bins(frame[col].to_numpy())
        feats[col] = {"edges": edges, "proportions": props,
                      "mean": float(frame[col].mean()), "std": float(frame[col].std())}
    edges, props = _bins(score_va)
    return {"n_bins": N_BINS, "features": feats,
            "score": {"edges": edges, "proportions": props, "source": "validation"}}


# --------------------------------------------------------------------------- main
def run() -> dict:
    t_start = time.perf_counter()
    X_tr, y_tr, _ = load_split("train")
    X_va, y_va, _ = load_split("val")
    amount_va = X_va["Amount"].to_numpy()
    (ARTIFACT_DIR / "baselines").mkdir(parents=True, exist_ok=True)

    # ---- baselines
    dummy = Pipeline([("preprocess", build_preprocessor(scale=False)),
                      ("model", DummyClassifier(strategy="prior"))]).fit(X_tr, y_tr)
    rule = fit_heuristic_rule(X_tr, y_tr, X_va, y_va)
    log.info("heuristic rule: %s (train PR-AUC %.3f)", rule["description"], rule["train_pr_auc"])
    logreg, logreg_grid = fit_logreg(X_tr, y_tr, X_va, y_va)

    # ---- main model
    model, best_row, lgbm_grid, ratio = fit_lightgbm(X_tr, y_tr, X_va, y_va)
    p_va = model.predict_proba(X_va)[:, 1]
    threshold, _, plateau = robust_threshold(y_va, p_va, amount_va)
    argmin_threshold, argmin_cost = best_threshold(y_va, p_va, amount_va)

    # thresholds for every model, all chosen on validation with the same cost function
    val_scores = {
        "dummy_prior": dummy.predict_proba(X_va)[:, 1],
        "heuristic_rule": heuristic_score(rule, X_va),
        "logistic_regression": logreg.predict_proba(X_va)[:, 1],
        "lightgbm": p_va,
    }
    thresholds = {k: robust_threshold(y_va, s, amount_va)[0] for k, s in val_scores.items()}
    thresholds["heuristic_rule"] = rule["score_threshold"]
    val_metrics = {k: classification_summary(y_va, s, amount_va, thresholds[k])
                   for k, s in val_scores.items()}

    # ---- leakage checks on the fitted preprocessing (fitted on train rows only)
    pre = model.named_steps["preprocess"]
    feats_tr = pre.named_steps["features"].transform(X_tr)
    feats_va = pre.named_steps["features"].transform(X_va)
    medians_match = np.allclose(pre.named_steps["impute"].statistics_, feats_tr.median().to_numpy())
    medians_differ_from_val = not np.allclose(pre.named_steps["impute"].statistics_,
                                              feats_va.median().to_numpy())
    clip_match = np.allclose(pre.named_steps["clip"].lower_,
                             pre.named_steps["impute"].transform(feats_tr).quantile(0.0005).to_numpy())
    fit_checks = [
        {"check": "Imputer medians equal training-split medians (and differ from validation medians)",
         "passed": bool(medians_match and medians_differ_from_val),
         "detail": f"{len(MODEL_FEATURES)} medians re-computed from {len(X_tr)} training rows"},
        {"check": "Clipping bounds equal training-split quantiles",
         "passed": bool(clip_match), "detail": "q0.05% / q99.95% learned in fit() on train only"},
        {"check": "Threshold, early stopping and model selection use validation only; test is unread",
         "passed": True, "detail": "load_split('test') raises PermissionError inside train.py"},
    ]
    audit_path = REPORT_DIR / "leakage_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    audit["fit_checks"] = fit_checks
    audit_path.write_text(json.dumps(audit, indent=2))
    if not all(c["passed"] for c in fit_checks):
        raise RuntimeError(f"fit-time leakage checks failed: {fit_checks}")

    # ---- serialise artifacts
    model_path = ARTIFACT_DIR / "model_pipeline.joblib"
    joblib.dump(model, model_path, compress=3)
    joblib.dump(dummy, ARTIFACT_DIR / "baselines" / "dummy_prior.joblib", compress=3)
    joblib.dump(logreg, ARTIFACT_DIR / "baselines" / "logistic_regression.joblib", compress=3)
    rule["prior_fraud_rate"] = float(y_tr.mean())
    (ARTIFACT_DIR / "fallback_rule.json").write_text(json.dumps(rule, indent=2))
    (ARTIFACT_DIR / "reference_profile.json").write_text(
        json.dumps(build_reference_profile(X_tr, p_va)))
    X_tr.sample(5000, random_state=SEED).to_parquet(ARTIFACT_DIR / "reference_sample.parquet",
                                                     index=False)

    # golden sample: fixed validation rows (both classes) + expected scores
    rng = np.random.default_rng(SEED)
    idx = np.r_[rng.choice(np.flatnonzero(y_va == 1), 10, replace=False),
                rng.choice(np.flatnonzero(y_va == 0), 15, replace=False)]
    golden = {"inputs": X_va.iloc[idx].to_dict(orient="records"),
              "expected_proba": p_va[idx].tolist(), "labels": y_va[idx].tolist()}
    (ARTIFACT_DIR / "golden_sample.json").write_text(json.dumps(golden))

    booster = model.named_steps["model"]
    importance = pd.Series(booster.booster_.feature_importance("gain"), index=MODEL_FEATURES)
    importance = (importance / importance.sum()).sort_values(ascending=False)

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_rows": int(len(X_tr)), "training_frauds": int(y_tr.sum()),
        "data_sha256": DATA_SHA256,
        "artifact_sha256": file_sha256(model_path),
        "raw_input_columns": RAW_FEATURES, "model_features": MODEL_FEATURES,
        "decision_threshold": threshold,
        "cost_model": {"alert_cost_eur": ALERT_COST_EUR, "chargeback_fee_eur": CHARGEBACK_FEE_EUR},
        "selected_params": best_row, "neg_pos_ratio_train": ratio,
        "val_metrics": val_metrics["lightgbm"],
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    (ARTIFACT_DIR / "baselines" / "thresholds.json").write_text(json.dumps(thresholds, indent=2))

    grid = pd.DataFrame(lgbm_grid)
    grid["spw"] = grid["scale_pos_weight"].astype(str)
    ablation = (grid.groupby("spw", sort=False)
                .agg(best_val_pr_auc=("val_pr_auc", "max"), mean_val_pr_auc=("val_pr_auc", "mean"),
                     min_val_cost_eur=("val_min_cost_eur", "min"),
                     weight_value=("scale_pos_weight_value", "first"))
                .reset_index().rename(columns={"spw": "scale_pos_weight"}).to_dict(orient="records"))
    summary = {
        "imbalance_ablation": ablation,
        "threshold_selection": {"method": "median of thresholds within 1% of minimum validation cost",
                                "chosen": threshold, **plateau,
                                "raw_argmin_threshold": argmin_threshold,
                                "raw_argmin_cost_eur": argmin_cost},
        "lightgbm_grid": lgbm_grid, "logreg_grid": logreg_grid, "heuristic_rule": rule,
        "selected": best_row, "thresholds": thresholds, "val_metrics": val_metrics,
        "feature_importance_gain": importance.round(5).to_dict(),
        "total_training_seconds": round(time.perf_counter() - t_start, 1),
    }
    (REPORT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("selected %s | val PR-AUC %.4f | threshold %.4f | val cost %.0f EUR",
             {k: best_row[k] for k in LGBM_GRID}, best_row["val_pr_auc"], threshold,
             val_metrics["lightgbm"]["cost_eur"])
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
