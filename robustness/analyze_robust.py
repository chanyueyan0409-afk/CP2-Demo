"""Summarise a robustness variant (folder with preds_classical.csv, preds_lstm.csv,
results_classical_folds.csv, results_lstm_folds.csv) with the same statistics as the main study."""
import sys, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
d = sys.argv[1]; tag = sys.argv[2]
SETS = ["Technical", "Fundamental", "Combined"]; MODELS = ["Logistic Regression", "XGBoost", "LSTM"]
folds = pd.concat([pd.read_csv(f"{d}/results_classical_folds.csv"), pd.read_csv(f"{d}/results_lstm_folds.csv")], ignore_index=True)
preds = pd.concat([pd.read_csv(f"{d}/preds_classical.csv"), pd.read_csv(f"{d}/preds_lstm.csv")], ignore_index=True)
rng = np.random.default_rng(7); B, NB = 20, 2000
def boot(y, s):
    n = len(y); nb = int(np.ceil(n / B)); pool = np.arange(0, n - B + 1); out = []
    for _ in range(NB):
        idx = np.concatenate([np.arange(x, x + B) for x in rng.choice(pool, nb)])[:n]
        out.append(roc_auc_score(y[idx], s[idx]))
    return np.array(out)
def ser(m, s, col="macro_f1"):
    return folds[(folds.model == m) & (folds.feature_set == s)].sort_values("fold")[col].values
rows = []
for m in MODELS:
    for s in SETS:
        g = preds[(preds.model == m) & (preds.feature_set == s)]
        y, sc = g.y_true.values, g.y_score.values
        bs = boot(y, sc); p1 = (bs <= 0.5).mean()
        fa = ser(m, s, "roc_auc")
        rows.append(dict(variant=tag, model=m, feature_set=s, n_test=len(y), up_rate=y.mean(),
                         accuracy=accuracy_score(y, g.y_pred), pooled_macro_f1=f1_score(y, g.y_pred, average="macro"),
                         roc_auc=roc_auc_score(y, sc), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5),
                         p_one_sided=p1, p_bonf9=min(1, p1 * 9), folds_auc_above_half=int((fa > 0.5).sum()), n_folds=len(fa)))
out = pd.DataFrame(rows); out.to_csv(f"{d}/robust_summary.csv", index=False)
pd.set_option("display.width", 250); print(out.drop(columns=["variant"]).round(4).to_string(index=False))
tests = []
for m in MODELS:
    a, b = ser(m, "Combined"), ser(m, "Technical"); t, p = stats.ttest_rel(a, b)
    tests.append(dict(variant=tag, comparison=f"{m}: Combined - Technical", diff=np.mean(a - b), p=p, improved=f"{int((a > b).sum())}/{len(a)}"))
    a, b = ser(m, "Technical"), ser(m, "Fundamental"); t, p = stats.ttest_rel(a, b)
    tests.append(dict(variant=tag, comparison=f"{m}: Technical - Fundamental", diff=np.mean(a - b), p=p, improved=f"{int((a > b).sum())}/{len(a)}"))
for s in SETS:
    for m in ["XGBoost", "LSTM"]:
        a, b = ser(m, s), ser("Logistic Regression", s); t, p = stats.ttest_rel(a, b)
        tests.append(dict(variant=tag, comparison=f"{m} - Logistic Regression [{s}]", diff=np.mean(a - b), p=p, improved=f"{int((a > b).sum())}/{len(a)}"))
tt = pd.DataFrame(tests); tt.to_csv(f"{d}/robust_tests.csv", index=False)
print(); print(tt.drop(columns=["variant"]).round(4).to_string(index=False))
