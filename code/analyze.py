"""
Statistical comparison of the nine experiments.

  1. per-fold and pooled performance tables
  2. paired t-tests across the five folds
       - between feature sets, holding the model fixed
       - between models, holding the feature set fixed
       - each configuration against the always-up baseline
  3. moving-block bootstrap confidence intervals for the pooled macro-F1
     (blocks of 20 trading days, so the serial dependence of daily returns
      is preserved under resampling)
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats

from wf_core import metrics

RNG = np.random.default_rng(42)
BLOCK = 20
N_BOOT = 2000

folds = pd.concat([pd.read_csv("results_classical_folds.csv"),
                   pd.read_csv("results_lstm_folds.csv")], ignore_index=True)
preds = pd.concat([pd.read_csv("preds_classical.csv"),
                   pd.read_csv("preds_lstm.csv")], ignore_index=True)

folds.to_csv("results_all_folds.csv", index=False)

MODELS = ["Logistic Regression", "XGBoost", "LSTM"]
SETS = ["Technical", "Fundamental", "Combined"]

# -----------------------------------------------------------------------------
# 1. tables
# -----------------------------------------------------------------------------
base = folds[folds["model"] == "Baseline (always up)"]
BASE_F1 = base["macro_f1"].mean()
BASE_ACC = base["accuracy"].mean()

pivot = (folds[folds["model"].isin(MODELS)]
         .pivot_table(index=["model", "feature_set"], values="macro_f1",
                      aggfunc=["mean", "std"]))
pivot.columns = ["macro_f1_mean", "macro_f1_sd"]

summary = []
for m in MODELS:
    for s in SETS:
        sub = folds[(folds["model"] == m) & (folds["feature_set"] == s)]
        p = preds[(preds["model"] == m) & (preds["feature_set"] == s)]
        pooled = metrics(p["y_true"].values, p["y_pred"].values, p["y_score"].values)
        summary.append(dict(
            model=m, feature_set=s,
            fold_macro_f1_mean=sub["macro_f1"].mean(),
            fold_macro_f1_sd=sub["macro_f1"].std(ddof=1),
            pooled_macro_f1=pooled["macro_f1"],
            pooled_accuracy=pooled["accuracy"],
            pooled_f1_up=pooled["f1_up"],
            pooled_f1_down=pooled["f1_down"],
            pooled_roc_auc=pooled["roc_auc"],
            pred_up_rate=pooled["pred_up_rate"],
        ))
summary = pd.DataFrame(summary)


# -----------------------------------------------------------------------------
# 2. bootstrap intervals
# -----------------------------------------------------------------------------
def block_bootstrap_ci(y_true, y_pred, n_boot=N_BOOT, block=BLOCK):
    n = len(y_true)
    n_blocks = int(np.ceil(n / block))
    starts_pool = np.arange(0, n - block + 1)
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = RNG.choice(starts_pool, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        yt, yp = y_true[idx], y_pred[idx]
        if len(np.unique(yt)) < 2:
            out[b] = np.nan
            continue
        out[b] = metrics(yt, yp)["macro_f1"]
    out = out[~np.isnan(out)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


cis = []
for m in MODELS:
    for s in SETS:
        p = preds[(preds["model"] == m) & (preds["feature_set"] == s)]
        lo, hi = block_bootstrap_ci(p["y_true"].values, p["y_pred"].values)
        cis.append(dict(model=m, feature_set=s, ci_low=lo, ci_high=hi))
        print(f"  bootstrap {m:20} {s:12}  [{lo:.4f}, {hi:.4f}]", flush=True)
summary = summary.merge(pd.DataFrame(cis), on=["model", "feature_set"])
summary["beats_baseline"] = summary["ci_low"] > BASE_F1
summary.to_csv("results_summary.csv", index=False)


# -----------------------------------------------------------------------------
# 3. paired t-tests across the five folds
# -----------------------------------------------------------------------------
def series(model, fs):
    return (folds[(folds["model"] == model) & (folds["feature_set"] == fs)]
            .sort_values("fold")["macro_f1"].values)


def paired(a, b, label_a, label_b, kind):
    t, p = stats.ttest_rel(a, b)
    d = a - b
    cohen = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    return dict(comparison=kind, a=label_a, b=label_b,
                mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(),
                t=t, p_value=p, cohens_d=cohen,
                significant_05=bool(p < 0.05))


tests = []
# feature sets, model fixed  -> the research question
for m in MODELS:
    for s1, s2 in itertools.combinations(SETS, 2):
        tests.append(paired(series(m, s1), series(m, s2),
                            f"{m} / {s1}", f"{m} / {s2}", "feature set"))
# models, feature set fixed
for s in SETS:
    for m1, m2 in itertools.combinations(MODELS, 2):
        tests.append(paired(series(m1, s), series(m2, s),
                            f"{m1} / {s}", f"{m2} / {s}", "model"))
# against the baseline
b = (folds[folds["model"] == "Baseline (always up)"]
     .sort_values("fold")["macro_f1"].values)
for m in MODELS:
    for s in SETS:
        tests.append(paired(series(m, s), b, f"{m} / {s}",
                            "Baseline (always up)", "vs baseline"))

tests = pd.DataFrame(tests)
tests.to_csv("results_tests.csv", index=False)

# -----------------------------------------------------------------------------
# 4. report
# -----------------------------------------------------------------------------
pd.set_option("display.width", 200)
print(f"\nBaseline (always up): macro-F1 = {BASE_F1:.4f}, accuracy = {BASE_ACC:.4f}\n")

print("=== Table 1. Performance of the nine experiments ===")
t1 = summary.copy()
t1["macro-F1 (fold mean ± SD)"] = (t1["fold_macro_f1_mean"].round(4).astype(str)
                                   + " ± " + t1["fold_macro_f1_sd"].round(4).astype(str))
t1["pooled macro-F1 [95% CI]"] = (t1["pooled_macro_f1"].round(4).astype(str)
                                  + " [" + t1["ci_low"].round(4).astype(str)
                                  + ", " + t1["ci_high"].round(4).astype(str) + "]")
print(t1[["model", "feature_set", "macro-F1 (fold mean ± SD)",
          "pooled macro-F1 [95% CI]", "pooled_accuracy", "pooled_roc_auc",
          "pred_up_rate", "beats_baseline"]].round(4).to_string(index=False))

print("\n=== Table 2. Feature-set comparison (paired t-test over five folds) ===")
print(tests[tests["comparison"] == "feature set"]
      [["a", "b", "mean_a", "mean_b", "mean_diff", "t", "p_value", "significant_05"]]
      .round(4).to_string(index=False))

print("\n=== Table 3. Model comparison (paired t-test over five folds) ===")
print(tests[tests["comparison"] == "model"]
      [["a", "b", "mean_a", "mean_b", "mean_diff", "t", "p_value", "significant_05"]]
      .round(4).to_string(index=False))

print("\n=== Table 4. Against the always-up baseline ===")
print(tests[tests["comparison"] == "vs baseline"]
      [["a", "mean_a", "mean_b", "mean_diff", "t", "p_value", "significant_05"]]
      .round(4).to_string(index=False))

print("\nwritten: results_all_folds.csv, results_summary.csv, results_tests.csv")
