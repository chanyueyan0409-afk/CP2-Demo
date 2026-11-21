import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy import stats
rng=np.random.default_rng(11)
pc=pd.read_csv("preds_classical.csv",parse_dates=["date"]); pl=pd.read_csv("preds_lstm.csv",parse_dates=["date"])
P=pd.concat([pc,pl],ignore_index=True)
raw=pd.read_csv("nvidia_real_data_with_revenue.csv",parse_dates=["date"]).sort_values("date").reset_index(drop=True)
raw["ret_next"]=raw["close"].shift(-1)/raw["close"]-1
raw["ret_today"]=raw["close"]/raw["close"].shift(1)-1
MODELS=["Logistic Regression","XGBoost","LSTM"]; SETS=["Technical","Fundamental","Combined"]

def block_idx(n,B=20):
    nb=int(np.ceil(n/B)); st=rng.choice(np.arange(0,n-B+1),size=nb); return np.concatenate([np.arange(s,s+B) for s in st])[:n]

print("=== 1. AUC vs 0.5: one-sided bootstrap p, and Bonferroni-adjusted (x9) 99.44% CI ===")
for m in MODELS:
  for s in SETS:
    g=P[(P.model==m)&(P.feature_set==s)].sort_values("date"); y=g.y_true.values; sc=g.y_score.values
    bs=[]
    for _ in range(3000):
        i=block_idx(len(y)); 
        if len(np.unique(y[i]))<2: continue
        bs.append(roc_auc_score(y[i],sc[i]))
    bs=np.array(bs); p1=(bs<=0.5).mean(); lo,hi=np.percentile(bs,[0.278,99.722])
    print(f"{m:20} {s:12} AUC={roc_auc_score(y,sc):.4f} p_one_sided={p1:.4f} p_bonf={min(1,p1*9):.4f} 99.44%CI=[{lo:.4f},{hi:.4f}]")

print("\n=== 2. XGBoost Combined: AUC and accuracy per fold ===")
g=P[(P.model=="XGBoost")&(P.feature_set=="Combined")]
for k,gg in g.groupby("fold"):
    print(f"fold {k}: AUC={roc_auc_score(gg.y_true,gg.y_score):.4f} acc={(gg.y_true==gg.y_pred).mean():.4f} base={gg.y_true.mean():.4f} pred_up={gg.y_pred.mean():.3f}")

print("\n=== 3. Trading check: long on predicted-up days, cash otherwise (test period) ===")
r=raw.set_index("date")["ret_next"]
bh=None
for m in MODELS:
  for s in SETS:
    g=P[(P.model==m)&(P.feature_set==s)].sort_values("date"); rn=r.loc[g.date].values; pos=g.y_pred.values
    strat=pos*rn; switches=np.abs(np.diff(np.concatenate([[0],pos]))).sum()
    cost=0.001; strat_c=strat-cost*np.abs(np.diff(np.concatenate([[0],pos])))
    tot=np.prod(1+strat)-1; totc=np.prod(1+strat_c)-1
    shp=strat.mean()/strat.std()*np.sqrt(252)
    if bh is None:
        bh=np.prod(1+rn)-1; bhs=rn.mean()/rn.std()*np.sqrt(252)
        print(f"Buy & hold: total={bh*100:.0f}%  Sharpe={bhs:.2f}  days in market=1500")
    print(f"{m:20} {s:12} total={tot*100:7.0f}%  with 0.1% cost={totc*100:7.0f}%  Sharpe={shp:.2f}  days in market={pos.sum():4d}  trades={int(switches)}")

print("\n=== 4. Effect size XGB Combined vs Technical (fold macro-F1) ===")
f=pd.read_csv("results_all_folds.csv")
a=f[(f.model=="XGBoost")&(f.feature_set=="Combined")].sort_values("fold").macro_f1.values
b=f[(f.model=="XGBoost")&(f.feature_set=="Technical")].sort_values("fold").macro_f1.values
d=a-b; print("per-fold diff:",np.round(d,4),"mean",d.mean().round(4),"dz",(d.mean()/d.std(ddof=1)).round(2),"folds improved:",(d>0).sum(),"/5")

print("\n=== 5. Naive rules on the test period ===")
g=P[(P.model=="XGBoost")&(P.feature_set=="Combined")].sort_values("date"); y=g.y_true.values
rt=raw.set_index("date")["ret_today"].loc[g.date].values
mom=(rt>0).astype(int); rev=1-mom
print("always up acc:",y.mean().round(4)," momentum (same as today):",(mom==y).mean().round(4)," reversal (opposite of today):",(rev==y).mean().round(4))

print("\n=== 6. Fold 2 (2022 bear market) accuracy vs always-up ===")
for m in MODELS:
  for s in SETS:
    x=f[(f.model==m)&(f.feature_set==s)&(f.fold==2)].iloc[0]
    print(f"{m:20} {s:12} acc={x.accuracy:.4f} (always-up {f[(f.model=='Baseline (always up)')&(f.fold==2)].accuracy.iloc[0]:.4f})")

print("\n=== 7. LSTM seed spread (macro-F1 SD across 3 seeds) ===")
l=pd.read_csv("results_lstm_folds.csv"); print(l.groupby("feature_set").seed_macro_f1_sd.agg(["mean","max"]).round(4))

d=pd.read_csv("nvidia_cp2_dataset.csv",parse_dates=["date"])
print("\n=== 8. Volume around splits (raw vs ratio) ===")
for day in ["2021-07-20","2024-06-10"]:
    w=d[(d.date>=pd.Timestamp(day)-pd.Timedelta(days=5))&(d.date<=pd.Timestamp(day)+pd.Timedelta(days=4))][["date","close","volume","volume_ratio","volume_change"]]
    print(w.round(3).to_string(index=False))

print("\n=== 9. Distinct fundamental quarters seen per training window ===")
core=d.dropna(subset=["rev_qoq","rev_yoy","gross_margin","gm_change","gm_yoy","days_since_earnings","bb_position","price_to_sma200","macd_hist","atr_pct","volume_ratio","volume_change","momentum_5","ret_lag1","ret_lag2"]).reset_index(drop=True)
n=len(core); init=n-1500
for k in range(5):
    tr=core.iloc[:init+300*k-1]; print(f"fold {k+1}: train days={len(tr)}  distinct quarters={tr.rev_qoq.nunique()}")

print("\n=== 10. When each recent quarter's revenue first appears in the data ===")
first=core.groupby("quarterly_revenue").date.min().sort_values().tail(10)
for rv,dt in first.items(): print(f"revenue {rv:>8.0f}  first used {dt.date()}")
