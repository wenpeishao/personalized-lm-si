# -*- coding: utf-8 -*-
# Rigorous test: is EMA SI decodable from per-agent ACTIVATION vectors?
# LOOCV Ridge on PCA-reduced activations + difference-of-means "risk direction" (LOOCV) + permutation.
import json, os, csv, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB="<RESULTS_DIR>"
AR="<RESULTS_DIR>/agent_arena"
path=os.path.join(SB,"agent_activations_qwen3.json")
if not os.path.exists(path): path=os.path.join(AR,"agent_activations_qwen3.json")
act=json.load(open(path))
ps={r['ID']:float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv")) if r.get('si_mean','')!=''}
pids=[p for p in act if p in ps]
X=np.array([act[p] for p in pids]); y=np.array([ps[p] for p in pids])
print(f"n={len(pids)}  activation dim={X.shape[1]}")

# 1. LOOCV Ridge on PCA(20) of activations (out-of-sample)
def loo_pca_ridge(X,y,ncomp=20):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        pca=PCA(n_components=min(ncomp,len(tr)-1)).fit(Xtr)
        Ztr=pca.transform(Xtr); Zte=pca.transform(Xte)
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(Ztr,y[tr])
        pred[te]=m.predict(Zte)
    return pred
pred=loo_pca_ridge(X,y)
r_cv,p_cv=stats.pearsonr(pred,y)
print(f"[1] LOOCV Ridge on PCA-20 activations: OUT-OF-SAMPLE r={r_cv:+.3f} p={p_cv:.4f}")

# 2. difference-of-means "risk direction", LOOCV projection
def loo_dir(X,y):
    med=np.median(y); pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        hi=Xtr[y[tr]>med].mean(0); lo=Xtr[y[tr]<=med].mean(0); d=hi-lo
        d=d/np.linalg.norm(d)
        pred[te]=Xte@d
    return pred
pd_=loo_dir(X,y); r_d,p_d=stats.pearsonr(pd_,y)
print(f"[2] Risk-direction (diff-of-means, LOOCV projection): r={r_d:+.3f} p={p_d:.4f}")

# 3. permutation on the LOOCV ridge r
rng=np.random.RandomState(0); null=[]
for _ in range(500):
    yp=rng.permutation(y); null.append(stats.pearsonr(loo_pca_ridge(X,yp),yp)[0])
null=np.array(null); perm=(np.sum(null>=r_cv)+1)/(len(null)+1)
print(f"[3] permutation p (500x) on LOOCV ridge = {perm:.3f}  (null mean {null.mean():+.3f}, 95pct {np.percentile(null,95):+.3f})")

verdict = "REAL activation risk direction" if (p_cv<0.05 and perm<0.05) else "NULL (activations do not decode SI out-of-sample)"
print(f"\n=== VERDICT: {verdict} ===")
print(f"reference: probe-arena behavioral composite r=+.576; weight-PCA out-of-sample r=-.03 (null)")
