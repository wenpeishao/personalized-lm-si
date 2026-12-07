import csv, json, numpy as np, sys
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# Decode EMA SI from full-corpus activations (n=64) and SAVE per-person LOO predictions (best layer, L1, mean over layers).
# No permutations. Usage: rb_decode_save_preds.py <acts npz> <out json>
Z="<ROOT>/"
acts=sys.argv[1] if len(sys.argv)>1 else Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"
outp=sys.argv[2] if len(sys.argv)>2 else Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/decode_SI_preds_qwen3.json"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
z=np.load(acts,allow_pickle=True); A={str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
pids=[p for p in A if p in ps]; y=np.array([ps[p] for p in pids]); X=np.stack([A[p] for p in pids]); L=X.shape[1]
def loo(Xl,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(Xl):
        sc=StandardScaler().fit(Xl[tr]); pc=PCA(20).fit(sc.transform(Xl[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(Xl[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(Xl[te])))
    return pred
preds=[loo(X[:,l],y) for l in range(1,L)]; rs=[float(stats.pearsonr(p,y)[0]) for p in preds]; b=int(np.argmax(rs))
out={"n":len(pids),"pids":pids,"y":[float(v) for v in y],"best_layer":b+1,"r_best":round(rs[b],3),"r_L1":round(rs[0],3),"r_by_layer":[round(r,3) for r in rs],
     "pred_best":[round(float(v),4) for v in preds[b]],"pred_L1":[round(float(v),4) for v in preds[0]],"pred_mean_layers":[round(float(v),4) for v in np.mean(preds,0)]}
print(f"n={len(pids)} best L{b+1} r={rs[b]:+.3f} | L1 {rs[0]:+.3f} | mean-layer pred r={stats.pearsonr(np.mean(preds,0),y)[0]:+.3f}",flush=True)
json.dump(out,open(outp,"w"),indent=1)
