import csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# Cross-family: do one family's activations decode ANOTHER family's expressed distress (judge composite, multi-run x 5-probe)?
# Qwen3 acts -> Llama judge composite; Llama acts -> Qwen3 judge composite; plus same-family rows for reference. n=64 EMA persons.
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
R=Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/"
TQ=json.load(open(R+"judge_targets_full_3run5probe.json")); TL=json.load(open(R+"judge_targets_llama_2run5probe.json"))
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
AQ=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"); AL=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_llama.npz")
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={}
def decode(name,A,T,key):
    pids=[p for p in A if p in ps and p in T]; y=np.array([T[p][key] for p in pids]); X=np.stack([A[p] for p in pids]); L=X.shape[1]
    rs=[stats.pearsonr(loo(X[:,l],y),y)[0] for l in range(1,L)]; b=int(np.argmax(rs))+1
    null=[max(stats.pearsonr(loo(X[:,l],yp),yp)[0] for l in range(1,L,6)) for yp in (rng.permutation(y) for _ in range(50))]
    p=(np.sum(np.array(null)>=max(rs))+1)/51
    out[name]={"n":len(pids),"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3)}
    print(f"{name}: n={len(pids)} best L{b} r={max(rs):+.3f} sel-p={p:.3f} | L1 {rs[0]:+.3f} | mean {np.mean(rs):+.3f}",flush=True)
    json.dump(out,open(R+"decode_cross_family.json","w"),indent=1)
pq=[p for p in TQ if p in TL and p in ps]; out["corr_judge_qwen3_vs_llama_composite"]=round(float(stats.pearsonr([TQ[p]["composite"] for p in pq],[TL[p]["composite"] for p in pq])[0]),3); print("judge composite corr Qwen3 vs Llama",out["corr_judge_qwen3_vs_llama_composite"],flush=True)
decode("qwen3acts_to_llama_judge",AQ,TL,"composite")
decode("llamaacts_to_qwen3_judge",AL,TQ,"composite")
decode("llamaacts_to_llama_judge",AL,TL,"composite")
