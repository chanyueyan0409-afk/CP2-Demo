"""
Which block of information does each model actually rely on?

Runs the same five walk-forward folds and records, for the combined feature
set, the XGBoost gain importance and the absolute standardised Logistic
Regression coefficients. Both are then aggregated by block (technical or
fundamental), which answers the research question from the model's side
rather than from the metric's side.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from wf_core import SEED, TECH, FUND, load, make_folds

cols = TECH + FUND
core = load()
X_all = core[cols].values.astype(float)
y_all = core["target"].values
folds = make_folds(len(core))

rows = []
for k, (tr, te) in enumerate(folds):
    sc = StandardScaler().fit(X_all[tr])
    Xtr, ytr = sc.transform(X_all[tr]), y_all[tr]

    lr = LogisticRegression(class_weight="balanced", max_iter=5000,
                            random_state=SEED).fit(Xtr, ytr)
    lr_imp = np.abs(lr.coef_.ravel())
    lr_imp = lr_imp / lr_imp.sum()

    pos, neg = float((ytr == 1).sum()), float((ytr == 0).sum())
    xgb = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                        scale_pos_weight=neg / pos, random_state=SEED,
                        n_jobs=2, tree_method="hist", max_depth=3,
                        learning_rate=0.05, n_estimators=300,
                        subsample=0.8).fit(Xtr, ytr, verbose=False)
    xgb_imp = xgb.feature_importances_
    xgb_imp = xgb_imp / xgb_imp.sum()

    for f, a, b in zip(cols, lr_imp, xgb_imp):
        rows.append(dict(fold=k + 1, feature=f,
                         block="Technical" if f in TECH else "Fundamental",
                         lr_importance=a, xgb_importance=b))

imp = pd.DataFrame(rows)
imp.to_csv("results_importance_folds.csv", index=False)

avg = (imp.groupby(["feature", "block"], as_index=False)
          [["lr_importance", "xgb_importance"]].mean()
          .sort_values("xgb_importance", ascending=False))
avg.to_csv("results_importance.csv", index=False)

blk = imp.groupby(["block"], as_index=False)[["lr_importance", "xgb_importance"]].sum()
blk[["lr_importance", "xgb_importance"]] /= len(folds)

print("=== mean importance by feature (combined set, averaged over five folds) ===")
print(avg.round(4).to_string(index=False))
print("\n=== share of total importance by block ===")
print(blk.round(4).to_string(index=False))
