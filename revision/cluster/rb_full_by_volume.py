import csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# Full-corpus Qwen3 adapters decoded separately for heavy users (>=400 cleaned msgs; present in acts_sub400) and the rest.
# PCA-20 ridge LOOCV per subset; max-over-layers with 50 lean perms (every 6th layer); mean-over-layers; SI sd per subset.
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
full=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz")
heavy=set(load(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/acts_sub400.npz"))
allp=[p for p in full if p in ps]
subsets={"all":allp,"heavy_ge400":[p for p in allp if p in heavy],"light_lt400":[p for p in allp if p not in heavy]}
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(min(20,len(tr)-1)).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={}
for name,pids in subsets.items():
    X=np.stack([full[p] for p in pids]); y=np.array([ps[p] for p in pids]); L=X.shape[1]
    rs=[stats.pearsonr(loo(X[:,l],y),y)[0] for l in range(1,L)]; b=int(np.argmax(rs))+1
    null=[max(stats.pearsonr(loo(X[:,l],yp),yp)[0] for l in range(1,L,6)) for yp in (rng.permutation(y) for _ in range(50))]
    p=(np.sum(np.array(null)>=max(rs))+1)/51
    out[name]={"n":len(pids),"si_mean":round(float(y.mean()),3),"si_sd":round(float(y.std()),3),"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3),"r_by_layer":[round(float(r),3) for r in rs]}
    print(f"{name}: n={len(pids)} SI sd {y.std():.2f} | best L{b} r={max(rs):+.3f} sel-p={p:.3f} | L1 {rs[0]:+.3f} | mean over layers {np.mean(rs):+.3f}",flush=True)
    json.dump(out,open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/full_by_volume_qwen3.json","w"),indent=1)
