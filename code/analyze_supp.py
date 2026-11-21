import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
SETS=["Technical","Fundamental","Combined"]
sf=pd.read_csv("results_supp_folds.csv"); mf=pd.read_csv("results_all_folds.csv")
sp=pd.read_csv("preds_supp.csv")
mp=pd.concat([pd.read_csv("preds_classical.csv"),pd.read_csv("preds_lstm.csv")])
allf=pd.concat([mf,sf],ignore_index=True); allp=pd.concat([mp,sp],ignore_index=True)
base=mf[mf.model=="Baseline (always up)"].sort_values("fold")
base_acc=base.accuracy.values
rng=np.random.default_rng(7); B=20; NB=2000
def boot_auc(y,s):
    n=len(y); nb=int(np.ceil(n/B)); pool=np.arange(0,n-B+1); out=[]
    for _ in range(NB):
        idx=np.concatenate([np.arange(x,x+B) for x in rng.choice(pool,nb)])[:n]
        out.append(roc_auc_score(y[idx],s[idx]))
    return np.array(out)
def ser(m,s,col="macro_f1"): return allf[(allf.model==m)&(allf.feature_set==s)].sort_values("fold")[col].values
rows=[]
for m in ["Logistic Regression","XGBoost","LSTM","Random Forest","SVM (RBF)"]:
    for s in SETS:
        g=allp[(allp.model==m)&(allp.feature_set==s)]; y=g.y_true.values; sc=g.y_score.values
        bs=boot_auc(y,sc); p1=(bs<=0.5).mean()
        acc=ser(m,s,"accuracy"); t,pa=stats.ttest_rel(acc,base_acc)
        rows.append(dict(model=m,feature_set=s,
            pooled_macro_f1=f1_score(y,g.y_pred,average="macro"),
            accuracy=acc.mean(),acc_vs_majority_p=pa,
            roc_auc=roc_auc_score(y,sc),ci95_lo=np.percentile(bs,2.5),ci95_hi=np.percentile(bs,97.5),
            p_one_sided=p1,p_bonf9=min(1,p1*9),p_bonf15=min(1,p1*15),
            ci_bonf15_lo=np.percentile(bs,100*0.025/15)))
out=pd.DataFrame(rows); out.to_csv("results_supp_summary.csv",index=False)
pd.set_option("display.width",250); print(out.round(4).to_string(index=False))
print("\nCombined - Technical (fold macro-F1, paired t):")
for m in ["Random Forest","SVM (RBF)"]:
    a,b=ser(m,"Combined"),ser(m,"Technical"); t,p=stats.ttest_rel(a,b); print(f"  {m}: {np.mean(a-b):+.4f} p={p:.3f} improved {int((a>b).sum())}/5")
print("Technical - Fundamental:")
for m in ["Random Forest","SVM (RBF)"]:
    a,b=ser(m,"Technical"),ser(m,"Fundamental"); t,p=stats.ttest_rel(a,b); print(f"  {m}: {np.mean(a-b):+.4f} p={p:.3f}")
print("vs Logistic Regression / vs XGBoost (macro-F1):")
for m in ["Random Forest","SVM (RBF)"]:
    for ref in ["Logistic Regression","XGBoost"]:
        for s in SETS:
            a,b=ser(m,s),ser(ref,s); t,p=stats.ttest_rel(a,b); print(f"  {m} - {ref} [{s}]: {np.mean(a-b):+.4f} p={p:.3f}")
