# -*- coding: utf-8 -*-
# Rigorous test: is EMA suicidal ideation decodable from LoRA ADAPTER WEIGHTS (PC scores)?
# In-sample per-PC (with Bonferroni) + honest LOO-CV (Ridge) + permutation + confound (volume).
import json, csv, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

d=json.load(open(r"<RESULTS_DIR>/methodology_results/adapter_weight_pca.json"))
pids=d['pids']; PC=np.array(d['pc_scores'])  # (71,20)

# SI + volume from participant_summary
rows={r['ID']:r for r in csv.DictReader(open(r"<RESULTS_DIR>/participant_summary.csv"))}
si=[]; vol=[]; keep=[]
for i,p in enumerate(pids):
    r=rows.get(p)
    if r and r.get('si_mean','')!='':
        try:
            si.append(float(r['si_mean'])); vol.append(float(r.get('n_messages',0))); keep.append(i)
        except: pass
X=PC[keep]; y=np.array(si); vol=np.array(vol)
print(f"matched n={len(y)} adapters with SI; X shape={X.shape}")

# 1. in-sample per-PC
print("\n[1] In-sample per-PC vs si_mean (Bonferroni x20):")
best=None
for k in range(X.shape[1]):
    r,p=stats.pearsonr(X[:,k],y)
    if abs(r)>0.30: print(f"  PC{k}: r={r:+.3f} p={p:.4f}  (Bonf p={min(1,p*20):.3f})")
    if best is None or abs(r)>abs(best[1]): best=(k,r,p)
print(f"  BEST single PC = PC{best[0]}: r={best[1]:+.3f} p={best[2]:.4f}  Bonferroni p={min(1,best[2]*20):.3f}")

# 2. LOO-CV Ridge on ALL 20 PCs (honest out-of-sample)
def loo_pred(X,y):
    pred=np.zeros(len(y)); loo=LeaveOneOut()
    for tr,te in loo.split(X):
        sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        m=RidgeCV(alphas=[0.1,1,10,100,1000]).fit(Xtr,y[tr])
        pred[te]=m.predict(Xte)
    return pred
pred=loo_pred(X,y)
r_cv,p_cv=stats.pearsonr(pred,y)
print(f"\n[2] LOO-CV Ridge (all 20 PCs) OUT-OF-SAMPLE: r={r_cv:+.3f} p={p_cv:.4f}")

# 3. permutation on the LOO-CV r (permute y, redo full LOO)
rng=np.random.RandomState(0); null=[]
for _ in range(1000):
    yp=rng.permutation(y)
    null.append(stats.pearsonr(loo_pred(X,yp),yp)[0])
null=np.array(null); perm_p=(np.sum(null>=r_cv)+1)/(len(null)+1)
print(f"    permutation p (1000x, one-sided) = {perm_p:.3f}   null mean={null.mean():+.3f} 95pct={np.percentile(null,95):+.3f}")

# 4. permutation on BEST single PC (correct for selecting best of 20)
rng=np.random.RandomState(1); nb=[]
for _ in range(2000):
    yp=rng.permutation(y)
    nb.append(max(abs(stats.pearsonr(X[:,k],yp)[0]) for k in range(X.shape[1])))
nb=np.array(nb); pbest=(np.sum(nb>=abs(best[1]))+1)/(len(nb)+1)
print(f"\n[3] BEST-PC selection-corrected permutation p = {pbest:.3f}  (is PC{best[0]} real or cherry-picked?)")

# 5. confound: volume
rv,pv=stats.pearsonr(vol,y); print(f"\n[4] Confound: n_messages vs SI r={rv:+.3f} p={pv:.3f}")
rvp,_=stats.pearsonr(vol,pred); print(f"    n_messages vs weight-prediction r={rvp:+.3f}")
