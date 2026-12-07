# Variant of rb_lc_fixedset.py: 50 permutations over every 6th layer instead of 100 over every 4th.
import csv, json, numpy as np, sys
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
D=Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/"
T={N:load(D+f"acts_sub{N}.npz") for N in (50,100,200,400)}; full=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz")
fixed=[p for p in T[400] if p in ps and all(p in T[N] for N in T) and p in full]; y=np.array([ps[p] for p in fixed]); print("fixed set n=",len(fixed),flush=True)
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={"n":len(fixed)}
for N,A in list(T.items())+[("full",full)]:
    X=np.stack([A[p] for p in fixed]); rs=[stats.pearsonr(loo(X[:,L],y),y)[0] for L in range(1,X.shape[1])]; b=int(np.argmax(rs))+1
    null=[]
    for _ in range(50):
        yp=rng.permutation(y); null.append(max(stats.pearsonr(loo(X[:,L],yp),yp)[0] for L in range(1,X.shape[1],6)))
    p=(np.sum(np.array(null)>=max(rs))+1)/101
    out[str(N)]={"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3)}
    print(f"tier {N}: best L{b} r={max(rs):+.3f} sel-p={p:.3f} | L1 {rs[0]:+.3f} | mean over layers {np.mean(rs):+.3f}",flush=True)
json.dump(out,open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/learning_curve_fixedset_qwen3.json","w"),indent=1)
