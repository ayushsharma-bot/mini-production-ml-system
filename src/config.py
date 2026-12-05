"""Central configuration: paths, split policy, business costs and serving policy.

Every number that shapes a decision (split fractions, cost assumptions, drift
thresholds) lives here so the report and the code cannot disagree.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "creditcard.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# --------------------------------------------------------------------------- data
# Public mirror of the ULB / Worldline "Credit Card Fraud Detection" dataset
# (Dal Pozzolo et al., 2015; originally distributed on Kaggle, licence ODbL).
DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
DATA_SHA256 = "33a178be65174943a07d1736acf5898f6c8e1fa80950dbbe598c17eda968ec59"

TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = [TIME_COL, *PCA_COLS, AMOUNT_COL]  # columns the system accepts

# --------------------------------------------------------------------------- split
# Strict time-cutoff split: the model is always evaluated on transactions that
# happen *after* everything it was trained on (no look-ahead).
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20  # test = remaining 0.20

SEED = 42

# --------------------------------------------------------------------------- business cost
# Example-dependent cost model used to pick the operating threshold.
#   - every alert is reviewed by an analyst / triggers a step-up check: ALERT_COST
#   - a missed fraud loses the transaction amount plus a chargeback handling fee
ALERT_COST_EUR = 5.0
CHARGEBACK_FEE_EUR = 10.0

# --------------------------------------------------------------------------- serving
MODEL_VERSION = "fraud-lgbm-1.0.0"
MAX_MISSING_FEATURES = 10  # more missing PCA features than this -> 422 reject
MAX_BATCH_SIZE = 1000
# What to do if neither the model nor the fallback rule can score a request:
#   "open"   -> approve with the training prior (payments default: avoid blocking customers)
#   "closed" -> return 503 so the caller applies its own policy
FAIL_MODE = "open"

# --------------------------------------------------------------------------- drift monitoring
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_D_ALERT = 0.10  # effect-size threshold; p-values alone flag everything at this n
N_BINS = 10
