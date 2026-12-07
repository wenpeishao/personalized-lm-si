import csv, json, numpy as np, sys, os
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# Early-layer sign flip: decode SI from the MEAN activation over the first 5 layers (L1-5) vs the last 5 layers (L32-36)
# for the full-corpus adapters and for every subsample draw, fixed 36 cohort, PCA-20 ridge LOOCV, 50 perms (no layer selection).
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
D=Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/"
full=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"); ref=load(D+"acts_sub400.npz")
sets={"full":full}
for N in (50,100,200,300,400):
    for s in (0,1,2):
        f=D+(f"acts_sub{N}.npz" if s==0 else f"acts_sub{N}_seed{s}.npz")
        if os.path.exists(f): sets[f"t{N}_s{s}"]=load(f)
fixed=[p for p in full if p in ps and p in ref]; y=np.array([ps[p] for p in fixed]); print("n=",len(fixed),"sets",list(sets),flush=True)
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={"n":len(fixed)}
for name,A in sets.items():
    X=np.stack([A[p] for p in fixed]); L=X.shape[1]
    groups={"first5":X[:,1:6].mean(1),"last5":X[:,L-5:].mean(1),"mid":X[:,L//2-2:L//2+3].mean(1)}
    row={}
    for g,Xg in groups.items():
        r=stats.pearsonr(loo(Xg,y),y)[0]
        null=[stats.pearsonr(loo(Xg,yp),yp)[0] for yp in (rng.permutation(y) for _ in range(50))]
        p=(np.sum(np.array(null)>=r)+1)/51 if r>=0 else (np.sum(np.array(null)<=r)+1)/51
        row[g]={"r":round(float(r),3),"p_onesided":round(float(p),3)}
    out[name]=row; print(name,{g:(v["r"],v["p_onesided"]) for g,v in row.items()},flush=True)
    json.dump(out,open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/layer_groups_qwen3.json","w"),indent=1)
