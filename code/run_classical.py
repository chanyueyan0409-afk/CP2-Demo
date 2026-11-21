"""
Walk-forward evaluation of the two classical models.

  Logistic Regression  (baseline)
  XGBoost              (gradient-boosted trees)

Each is run on the three feature sets, giving six of the nine experiments.
Hyper-parameters are selected on an inner split taken from the training
window only; the model is then refitted on the full training window before
the test fold is scored.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from wf_core import (SEED, FEATURE_SETS, load, make_folds, metrics,
                     inner_split, N_FOLDS)

core = load()
y_all = core["target"].values
folds = make_folds(len(core))

print(f"rows: {len(core)}  ({core['date'].min().date()} -> {core['date'].max().date()})")
for k, (tr, te) in enumerate(folds):
    print(f"  fold {k+1}: train {core['date'][tr[0]].date()}–{core['date'][tr[-1]].date()}"
          f" (n={len(tr)})  test {core['date'][te[0]].date()}–{core['date'][te[-1]].date()}"
          f" (n={len(te)})")

LR_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
XGB_GRID = [
    {"max_depth": d, "learning_rate": lr, "n_estimators": ne, "subsample": ss}
    for d in (2, 3, 4)
    for lr in (0.03, 0.1)
    for ne in (200, 400)
    for ss in (0.8,)
]


def fit_lr(Xtr, ytr, params):
    m = LogisticRegression(class_weight="balanced", max_iter=5000,
                           random_state=SEED, **params)
    m.fit(Xtr, ytr)
    return m


def fit_xgb(Xtr, ytr, params):
    pos = float((ytr == 1).sum())
    neg = float((ytr == 0).sum())
    m = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        scale_pos_weight=neg / pos,          # equivalent of balanced weighting
        random_state=SEED, n_jobs=2, tree_method="hist",
        **params)
    m.fit(Xtr, ytr, verbose=False)
    return m


def select(fit_fn, grid, Xtr, ytr):
    """Pick the parameter set with the best inner-validation macro-F1."""
    i_tr, i_va = inner_split(len(ytr))
    best, best_score = grid[0], -1.0
    for p in grid:
        m = fit_fn(Xtr[i_tr], ytr[i_tr], p)
        s = metrics(ytr[i_va], m.predict(Xtr[i_va]))["macro_f1"]
        if s > best_score:
            best, best_score = p, s
    return best, best_score


rows = []
pooled = {}
preds = []          # per-observation predictions, for the bootstrap intervals

for set_name, cols in FEATURE_SETS.items():
    X_all = core[cols].values.astype(float)

    for model_name, fit_fn, grid in (("Logistic Regression", fit_lr, LR_GRID),
                                     ("XGBoost", fit_xgb, XGB_GRID)):
        pool_y, pool_p, pool_s = [], [], []

        for k, (tr, te) in enumerate(folds):
            sc = StandardScaler().fit(X_all[tr])        # training fold only
            Xtr, Xte = sc.transform(X_all[tr]), sc.transform(X_all[te])
            ytr, yte = y_all[tr], y_all[te]

            params, inner_f1 = select(fit_fn, grid, Xtr, ytr)
            model = fit_fn(Xtr, ytr, params)
            pred = model.predict(Xte)
            score = model.predict_proba(Xte)[:, 1]

            m = metrics(yte, pred, score)
            rows.append(dict(model=model_name, feature_set=set_name, fold=k + 1,
                             n_train=len(tr), n_test=len(te),
                             test_start=core["date"][te[0]].date(),
                             test_end=core["date"][te[-1]].date(),
                             params=str(params), inner_macro_f1=round(inner_f1, 4),
                             **m))
            pool_y.append(yte); pool_p.append(pred); pool_s.append(score)
            preds.append(pd.DataFrame(dict(
                model=model_name, feature_set=set_name, fold=k + 1,
                date=core["date"].values[te], y_true=yte,
                y_pred=pred, y_score=score)))
            print(f"  {model_name:20} {set_name:12} fold {k+1}  "
                  f"macroF1={m['macro_f1']:.4f}  acc={m['accuracy']:.4f}", flush=True)

        pooled[(model_name, set_name)] = metrics(
            np.concatenate(pool_y), np.concatenate(pool_p), np.concatenate(pool_s))

# ---- always-up baseline, evaluated on exactly the same test folds ----
pool_y, pool_p = [], []
for k, (tr, te) in enumerate(folds):
    yte = y_all[te]
    pred = np.ones_like(yte)
    m = metrics(yte, pred)
    rows.append(dict(model="Baseline (always up)", feature_set="—", fold=k + 1,
                     n_train=0, n_test=len(te),
                     test_start=core["date"][te[0]].date(),
                     test_end=core["date"][te[-1]].date(),
                     params="—", inner_macro_f1=np.nan, **m))
    pool_y.append(yte); pool_p.append(pred)
pooled[("Baseline (always up)", "—")] = metrics(np.concatenate(pool_y),
                                                np.concatenate(pool_p))

res = pd.DataFrame(rows)
res.to_csv("results_classical_folds.csv", index=False)
pd.concat(preds, ignore_index=True).to_csv("preds_classical.csv", index=False)

pool = pd.DataFrame([dict(model=m, feature_set=f, **v) for (m, f), v in pooled.items()])
pool.to_csv("results_classical_pooled.csv", index=False)

print("\n=== pooled over all five test folds ===")
print(pool[["model", "feature_set", "accuracy", "macro_f1", "f1_up",
            "f1_down", "roc_auc", "pred_up_rate"]].round(4).to_string(index=False))
