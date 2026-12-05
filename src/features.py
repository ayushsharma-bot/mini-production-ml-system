"""Feature engineering and preprocessing transformers.

Every learned statistic (medians, clipping bounds, scaling) is learned in
``fit`` and only *applied* in ``transform``. The full preprocessing chain is
serialised together with the model, so training and serving run the exact
same code path (no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import AMOUNT_COL, PCA_COLS, RAW_FEATURES, TIME_COL

SECONDS_PER_DAY = 86_400.0
MODEL_FEATURES = [*PCA_COLS, "log_amount", "hour_sin", "hour_cos"]


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless: raw transaction columns -> model features.

    * ``Time`` is seconds since the first transaction in the capture window. The raw
      value is a monotonically increasing index, so it is never given to the model
      (it would just encode "position in the dataset"). Only the time of day is
      kept, as a cyclical sin/cos pair.
    * ``Amount`` is heavily right-skewed, so log1p is applied (negatives clipped to 0).
    * ``V1..V28`` pass through unchanged.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=RAW_FEATURES)
        hours = (X[TIME_COL].astype(float) % SECONDS_PER_DAY) / 3600.0
        angle = 2.0 * np.pi * hours / 24.0
        out = X[PCA_COLS].astype(float).copy()
        out["log_amount"] = np.log1p(X[AMOUNT_COL].astype(float).clip(lower=0))
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        return out[MODEL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(MODEL_FEATURES, dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise each feature to [q_low, q_high] quantiles learned on training data.

    Protects the linear baseline (and score stability in general) from extreme
    out-of-range values arriving at inference time.
    """

    def __init__(self, q_low: float = 0.0005, q_high: float = 0.9995):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.lower_ = X.quantile(self.q_low).to_numpy()
        self.upper_ = X.quantile(self.q_high).to_numpy()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Raw columns -> engineered, imputed, clipped (and optionally scaled) features."""
    steps = [
        ("features", FraudFeatureBuilder()),
        # median imputation: no missing values in training, but production payloads
        # may omit PCA components; medians are learned on the training split only.
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    pre = Pipeline(steps)
    pre.set_output(transform="pandas")
    return pre
