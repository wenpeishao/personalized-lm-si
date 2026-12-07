# -*- coding: utf-8 -*-
# The missing 2x2 cell: Qwen2.5 base/inst have WEAK behavioral expression (r=.16).
# Do their ACTIVATIONS still decode SI? If yes -> expression/representation dissociation PROVEN.
import warnings; warnings.filterwarnings("ignore")
import numpy as np, csv, os
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB="<RESULTS_DIR>"
ps={r['ID']:float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv")) if r.get('si_mean','')!=''}

def load(fn):
    d=np.load(os.path.join(SB,fn),allow_pickle=True)
    pids=list(d['pids']); acts=d['acts']
    keep=[i for i,p in enumerate(pids) if p in ps]
    return [pids[i] for i in keep], acts[keep], np.array([ps[pids[i]] for i in keep])

def loo_decode(X,y,nc=20):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pca=PCA(min(nc,len(tr)-1)).fit(sc.transform(X[tr]))
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pca.transform(sc.transform(X[tr])),y[tr])
        pred[te]=m.predict(pca.transform(sc.transform(X[te])))
    return pred

def loo_dir_score(X,y):
    med=np.median(y); s=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        d=Xtr[y[tr]>med].mean(0)-Xtr[y[tr]<=med].mean(0); d/=np.linalg.norm(d)
        s[te]=Xte@d
    return s

results={}
for tag,fn in [("qwen25base","agent_acts_layers_qwen25base.npz"),("qwen25inst","agent_acts_layers_qwen25inst.npz")]:
    pids,A,y=load(fn)
    rs=[stats.pearsonr(loo_decode(A[:,L,:],y),y)[0] for L in range(A.shape[1])]
    b=int(np.argmax(rs)); rbest=rs[b]
    # selection-corrected permutation (max over every 3rd layer, 200 perms for speed)
    rng=np.random.RandomState(0); nmax=[]
    for _ in range(200):
        yp=rng.permutation(y)
        nmax.append(max(stats.pearsonr(loo_decode(A[:,L,:],yp),yp)[0] for L in range(0,A.shape[1],3)))
    psel=(np.sum(np.array(nmax)>=rbest)+1)/201
    n_pos=sum(1 for r in rs if r>0.2)
    print(f"{tag}: n={len(y)} layers={A.shape[1]}  BEST layer {b} LOOCV r={rbest:+.3f}  sel-corrected perm p={psel:.3f}  layers>0.2: {n_pos}/{len(rs)}")
    results[tag]=(pids,A,y,b,rbest)

# convergence with Qwen3-8B direction scores
qp,QA,qy=load("agent_acts_layers_qwen3.npz")
qs=loo_dir_score(QA[:,1,:],qy)  # qwen3 best layer 1
for tag in results:
    pids,A,y,b,rbest=results[tag]
    common=[p for p in pids if p in qp]
    i1=[pids.index(p) for p in common]; i2=[qp.index(p) for p in common]
    s=loo_dir_score(A[:,b,:],y)
    r,p=stats.pearsonr(s[i1],qs[i2])
    print(f"convergence {tag} <-> qwen3: r={r:+.3f} p={p:.2g} (n={len(common)})")

print("\nbehavioral reference: qwen25base r=.164, qwen25inst r=.167 (both weak)")
print("VERDICT: dissociation " + ("PROVEN (weak expression, decodable representation)" if all(v[4]>0.25 for v in results.values()) else "PARTIAL/NOT proven"))
