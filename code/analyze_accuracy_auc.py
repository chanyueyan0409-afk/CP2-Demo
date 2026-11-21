"""
Two checks that macro-F1 alone cannot provide.

  (a) Accuracy against the majority-class rate. Macro-F1 flatters any model
      that predicts both classes, because the always-up rule scores 0 on the
      down class by construction. Accuracy is the test of whether a model is
      actually better than the trivial rule.
  (b) ROC-AUC with a bootstrap interval, which is threshold-free and shows
      whether the predicted scores carry any ranking information at all.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

MODELS = ["Logistic Regression", "XGBoost", "LSTM"]
SETS = ["Technical", "Fundamental", "Combined"]
BLOCK, N_BOOT = 20, 2000
rng = np.random.default_rng(7)

folds = pd.read_csv("results_all_folds.csv")
preds = pd.concat([pd.read_csv("preds_classical.csv"),
                   pd.read_csv("preds_lstm.csv")], ignore_index=True)
base_acc = folds[folds.model == "Baseline (always up)"].sort_values("fold")["accuracy"].values

rows = []
for m in MODELS:
    for s in SETS:
        a = folds[(folds.model == m) & (folds.feature_set == s)] \
            .sort_values("fold")["accuracy"].values
        t, p = stats.ttest_rel(a, base_acc)

        g = preds[(preds.model == m) & (preds.feature_set == s)]
        y, sc = g["y_true"].values, g["y_score"].values
        n = len(y)
        n_blocks = int(np.ceil(n / BLOCK))
        pool = np.arange(0, n - BLOCK + 1)
        boot = []
        for _ in range(N_BOOT):
            st = rng.choice(pool, size=n_blocks, replace=True)
            idx = np.concatenate([np.arange(x, x + BLOCK) for x in st])[:n]
            if len(np.unique(y[idx])) < 2:
                continue
            boot.append(roc_auc_score(y[idx], sc[idx]))
        lo, hi = np.percentile(boot, [2.5, 97.5])

        rows.append(dict(model=m, feature_set=s,
                         accuracy=a.mean(), baseline_accuracy=base_acc.mean(),
                         acc_diff=a.mean() - base_acc.mean(), acc_t=t, acc_p=p,
                         beats_majority_accuracy=bool(a.mean() > base_acc.mean() and p < 0.05),
                         roc_auc=roc_auc_score(y, sc), auc_ci_low=lo, auc_ci_high=hi,
                         auc_above_chance=bool(lo > 0.5)))

out = pd.DataFrame(rows)
out.to_csv("results_accuracy_auc.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
