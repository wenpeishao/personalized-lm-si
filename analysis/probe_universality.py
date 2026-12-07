# -*- coding: utf-8 -*-
# Cross-model universality: (A) does SI decode from Llama activations too (replication)?
# (B) do per-person risk scores from Qwen's vs Llama's directions agree (convergence)?
import numpy as np, csv, os
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB="<RESULTS_DIR>"
Q=np.load(os.path.join(SB,"agent_acts_layers_qwen3.npz"),allow_pickle=True)
L=np.load(os.path.join(SB,"agent_acts_layers_llama.npz"),allow_pickle=True)
ps={r['ID']:float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv")) if r.get('si_mean','')!=''}
qp=list(Q['pids']); lp=list(L['pids'])
common=[p for p in qp if p in lp and p in ps]
print(f"common pids (Qwen & Llama & EMA) = {len(common)}")
qi=[qp.index(p) for p in common]; li=[lp.index(p) for p in common]
y=np.array([ps[p] for p in common])
QA=Q['acts'][qi]; LA=L['acts'][li]  # [n, layers, hidden]
print(f"Qwen layers={QA.shape[1]}  Llama layers={LA.shape[1]}")

def loo_decode(X):  # LOOCV ridge on PCA-20, return pred
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pca=PCA(min(20,len(tr)-1)).fit(sc.transform(X[tr]))
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pca.transform(sc.transform(X[tr])),y[tr])
        pred[te]=m.predict(pca.transform(sc.transform(X[te])))
    return pred

def best_layer(A):
    rs=[stats.pearsonr(loo_decode(A[:,Ld,:]),y)[0] for Ld in range(A.shape[1])]
    b=int(np.argmax(rs)); return b, rs[b], rs

def loo_dir_score(X):  # diff-of-means direction, LOOCV projection -> per-person score
    med=np.median(y); s=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        d=Xtr[y[tr]>med].mean(0)-Xtr[y[tr]<=med].mean(0); d/=np.linalg.norm(d)
        s[te]=Xte@d
    return s

print("\n[A] REPLICATION — SI decodable from each model's activations (out-of-sample):")
qb,qr,_=best_layer(QA); lb,lr,_=best_layer(LA)
print(f"  Qwen : best layer {qb}  LOOCV r={qr:+.3f}")
print(f"  Llama: best layer {lb}  LOOCV r={lr:+.3f}")
# permutation on Llama best
rng=np.random.RandomState(0); Xl=LA[:,lb,:]; null=[]
for _ in range(500):
    yp=rng.permutation(y); null.append(stats.pearsonr(loo_decode(Xl if False else Xl),yp)[0])
# proper: permute inside loo — approximate by permuting y for the fixed decode
null=[]
for _ in range(500):
    yp=rng.permutation(y)
    # quick: correlation of loo pred (trained on yp) with yp
    pass
# simpler permutation: shuffle y, recompute loo_decode with shuffled target
def loo_decode_y(X,yy):
    pred=np.zeros(len(yy))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pca=PCA(min(20,len(tr)-1)).fit(sc.transform(X[tr]))
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pca.transform(sc.transform(X[tr])),yy[tr]); pred[te]=m.predict(pca.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(1); nl=[]
for _ in range(400):
    yp=rng.permutation(y); nl.append(stats.pearsonr(loo_decode_y(Xl,yp),yp)[0])
nl=np.array(nl); pL=(np.sum(nl>=lr)+1)/(len(nl)+1)
print(f"  Llama replication permutation p = {pL:.3f}")

print("\n[B] CONVERGENCE — do the SAME people get flagged across architectures?")
qs=loo_dir_score(QA[:,qb,:]); ls=loo_dir_score(LA[:,lb,:])
rc,pc=stats.pearsonr(qs,ls)
print(f"  Qwen-risk-score  vs  Llama-risk-score : r={rc:+.3f} p={pc:.4f}")
# partial controlling SI (agreement beyond both tracking SI)
def partial(a,b,c):
    ra=a-np.polyval(np.polyfit(c,a,1),c); rb=b-np.polyval(np.polyfit(c,b,1),c); return stats.pearsonr(ra,rb)
rp,pp=partial(qs,ls,y)
print(f"  same, controlling SI (partial)        : r={rp:+.3f} p={pp:.4f}")
print(f"\n  -> universality {'CONFIRMED' if (lr>0.2 and pL<0.05 and rc>0.25) else 'partial/weak' if rc>0.15 else 'NOT supported'}")
