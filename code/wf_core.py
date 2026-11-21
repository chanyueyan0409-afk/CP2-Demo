"""
Shared components of the CP2 walk-forward evaluation.

Protocol (as committed in the CP1 proposal):
  - expanding-window walk-forward, 5 folds
  - initial training window ~2,000 trading days, test window ~300 days
  - 1-day embargo between each training window and its test window
  - feature scaler fitted on the training fold only
  - primary metric: macro-F1 (both classes weighted equally)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

SEED = 42
N_FOLDS = 5
TEST_WINDOW = 300
EMBARGO = 1

DATA = "nvidia_cp2_dataset.csv"

TECH = ["bb_position", "price_to_sma200", "macd_hist", "atr_pct",
        "volume_ratio", "volume_change", "momentum_5", "ret_lag1", "ret_lag2"]
FUND = ["rev_qoq", "rev_yoy", "gross_margin", "gm_change", "gm_yoy",
        "days_since_earnings"]
FEATURE_SETS = {
    "Technical":   TECH,
    "Fundamental": FUND,
    "Combined":    TECH + FUND,
}


def load():
    df = pd.read_csv(DATA, parse_dates=["date"])
    core = df.dropna(subset=TECH + FUND).reset_index(drop=True)
    return core


def make_folds(n):
    """Expanding windows. Returns list of (train_idx, test_idx) numpy arrays."""
    initial = n - N_FOLDS * TEST_WINDOW
    if initial < 500:
        raise ValueError("initial training window too small")
    folds = []
    for k in range(N_FOLDS):
        split = initial + k * TEST_WINDOW
        tr = np.arange(0, split - EMBARGO)          # embargo drops the last row
        te = np.arange(split, min(split + TEST_WINDOW, n))
        folds.append((tr, te))
    return folds


def metrics(y_true, y_pred, y_score=None):
    out = {
        "accuracy":   accuracy_score(y_true, y_pred),
        "macro_f1":   f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_up":      f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_down":    f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        "pred_up_rate":    float(np.mean(y_pred)),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
    else:
        out["roc_auc"] = np.nan
    return out


def inner_split(n_train, frac=0.2):
    """Last `frac` of the training window, used for hyper-parameter selection.
    Selection never touches the test fold."""
    cut = int(n_train * (1 - frac))
    return np.arange(0, cut), np.arange(cut, n_train)
