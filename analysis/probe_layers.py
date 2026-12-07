# -*- coding: utf-8 -*-
# Per-LAYER decode of SI from activations: which layer maximally encodes suicidal risk?
# LOOCV Ridge on PCA-20 per layer; permutation on the best layer.
import os, csv, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB="<RESULTS_DIR>"; AR="<RESULTS_DIR>/agent_arena"
p=os.path.join(SB,"agent_acts_layers_qwen3.npz")
if not os.path.exists(p): p=os.path.join(AR,"agent_acts_layers_qwen3.npz")
d=np.load(p, allow_pickle=True); pids=list(d['pids']); acts=d['acts']  # [n,layers,hidden]
ps={r['ID']:float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv")) if r.get('si_mean','')!=''}
keep=[i for i,pid in enumerate(pids) if pid in ps]
acts=acts[keep]; y=np.array([ps[pids[i]] for i in keep])
nL=acts.shape[1]; print(f"n={len(y)} layers={nL} hidden={acts.shape[2]}")

def loo(X,y,nc=20):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr])
        pca=PCA(n_components=min(nc,len(tr)-1)).fit(sc.transform(X[tr]))
        Ztr=pca.transform(sc.transform(X[tr])); Zte=pca.transform(sc.transform(X[te]))
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(Ztr,y[tr]); pred[te]=m.predict(Zte)
    return pred

rs=[]
for L in range(nL):
    r=stats.pearsonr(loo(acts[:,L,:],y),y)[0]; rs.append(r)
    if r>0.20: print(f"  layer {L:2d}: LOOCV r={r:+.3f}")
best=int(np.argmax(rs))
print(f"\nBEST layer = {best}  LOOCV r={rs[best]:+.3f}  (last layer r={rs[-1]:+.3f})")
# permutation on best layer
Xb=acts[:,best,:]; r_best=rs[best]
rng=np.random.RandomState(0); null=[stats.pearsonr(loo(Xb,rng.permutation(y)),rng.permutation(y) if False else y)[0] for _ in range(1)]
# proper perm: permute y each iter
null=[]
for _ in range(500):
    yp=rng.permutation(y); null.append(stats.pearsonr(loo(Xb,yp),yp)[0])
null=np.array(null); perm=(np.sum(null>=r_best)+1)/(len(null)+1)
print(f"BEST-layer permutation p (500x, selection-corrected? no) = {perm:.3f}")
# selection-corrected: max over layers under permutation
rng2=np.random.RandomState(1); nmax=[]
for _ in range(300):
    yp=rng2.permutation(y); nmax.append(max(stats.pearsonr(loo(acts[:,L,:],yp),yp)[0] for L in range(0,nL,3)))
nmax=np.array(nmax); perm_sel=(np.sum(nmax>=r_best)+1)/(len(nmax)+1)
print(f"BEST-layer SELECTION-CORRECTED permutation p (max over layers) = {perm_sel:.3f}")
print(f"\nlayer profile (every 4th): "+" ".join(f"L{L}:{rs[L]:+.2f}" for L in range(0,nL,4)))
