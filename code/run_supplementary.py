"""
Supplementary robustness check (not part of the main comparison).

Two models that were considered in CP1 and deliberately left out of the main
design are run under exactly the same protocol as the main experiments:
  Random Forest  (bagged trees; same family as XGBoost)
  SVM (RBF)      (kernel classifier)
Same folds, embargo, training-only scaling, inner-split tuning on macro-F1,
balanced class weights. The purpose is only to check whether the main
conclusions change; the research questions are unchanged.
"""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from wf_core import SEED, FEATURE_SETS, load, make_folds, metrics, inner_split

core = load(); y_all = core["target"].values; folds = make_folds(len(core))

RF_GRID = [{"max_depth": d, "min_samples_leaf": l} for d in (3, 5, 8) for l in (20, 50)]
SVM_GRID = [{"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01)]

def fit_rf(X, y, p):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  max_features="sqrt", random_state=SEED, n_jobs=4, **p).fit(X, y)
def fit_svm(X, y, p):
    return SVC(kernel="rbf", class_weight="balanced", random_state=SEED, **p).fit(X, y)
def score(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") and not isinstance(m, SVC) else m.decision_function(X)

def select(fit, grid, X, y):
    a, b = inner_split(len(y)); best, bs = grid[0], -1
    for p in grid:
        s = metrics(y[b], fit(X[a], y[a], p).predict(X[b]))["macro_f1"]
        if s > bs: best, bs = p, s
    return best, bs

rows, preds = [], []
for sname, cols in FEATURE_SETS.items():
    X_all = core[cols].values.astype(float)
    for mname, fit, grid in (("Random Forest", fit_rf, RF_GRID), ("SVM (RBF)", fit_svm, SVM_GRID)):
        for k, (tr, te) in enumerate(folds):
            sc = StandardScaler().fit(X_all[tr])
            Xtr, Xte = sc.transform(X_all[tr]), sc.transform(X_all[te])
            p, f = select(fit, grid, Xtr, y_all[tr])
            m = fit(Xtr, y_all[tr], p); pr = m.predict(Xte); s = score(m, Xte)
            mt = metrics(y_all[te], pr, s)
            rows.append(dict(model=mname, feature_set=sname, fold=k+1, params=str(p), inner_macro_f1=f, **mt))
            preds.append(pd.DataFrame(dict(model=mname, feature_set=sname, fold=k+1,
                         date=core["date"].values[te], y_true=y_all[te], y_pred=pr, y_score=s)))
            print(f"{mname:14} {sname:12} fold {k+1} F1={mt['macro_f1']:.4f} acc={mt['accuracy']:.4f} auc={mt['roc_auc']:.4f} {p}", flush=True)

pd.DataFrame(rows).to_csv("results_supp_folds.csv", index=False)
pd.concat(preds).to_csv("preds_supp.csv", index=False)
