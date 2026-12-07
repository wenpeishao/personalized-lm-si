# Variant of rb_decode_judge_target.py: Llama-3.1-8B activations and Llama judge targets (2 runs x 5 probes); composite and NA targets only.
import csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# Does the activation (representation) readout decode the agents' own judged distress register (3-run x 5-probe judge
# scales) as well as / better than EMA SI? Full-corpus Qwen3 adapters, n=64 with EMA (71 for judge-only targets).
# PCA-20 ridge LOOCV, max-over-layers with 50 lean perms, plus partials SI|judge and judge|SI on the best-layer predictions.
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
T=json.load(open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/judge_targets_llama_2run5probe.json"))
z=np.load(Z+"wpworkspace/cluster_sync/agent_acts_layers_llama.npz",allow_pickle=True); A={str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={}
def decode(name,pids,y):
    X=np.stack([A[p] for p in pids]); L=X.shape[1]
    preds=[loo(X[:,l],y) for l in range(1,L)]; rs=[stats.pearsonr(pr,y)[0] for pr in preds]; b=int(np.argmax(rs))+1
    null=[max(stats.pearsonr(loo(X[:,l],yp),yp)[0] for l in range(1,L,6)) for yp in (rng.permutation(y) for _ in range(50))]
    p=(np.sum(np.array(null)>=max(rs))+1)/51
    out[name]={"n":len(pids),"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3)}
    print(f"{name}: n={len(pids)} best L{b} r={max(rs):+.3f} sel-p={p:.3f} | L1 {rs[0]:+.3f} | mean {np.mean(rs):+.3f}",flush=True)
    return preds[b-1], np.mean(preds,0)
pe=[p for p in A if p in ps and p in T]; ySI=np.array([ps[p] for p in pe])
pb_si,pm_si=decode("EMA_SI",pe,ySI)
res={}
for s in ("composite","na"):
    yj=np.array([T[p][s] for p in pe]); pb,pm=decode(f"judge_{s}_n64",pe,yj); res[s]=(pb,yj)
pa=[p for p in A if p in T]; decode("judge_composite_n71",pa,np.array([T[p]["composite"] for p in pa]))
def partial(x,y,z):
    rx=x-np.polyval(np.polyfit(z,x,1),z); ry=y-np.polyval(np.polyfit(z,y,1),z); return stats.pearsonr(rx,ry)
yj=res["composite"][1]
out["partials"]={"SIdecode_vs_SI_given_judgecomp":round(float(partial(pb_si,ySI,yj)[0]),3),"SIdecode_vs_judgecomp":round(float(stats.pearsonr(pb_si,yj)[0]),3),
                 "judgedecode_vs_judgecomp_given_SI":round(float(partial(res["composite"][0],yj,ySI)[0]),3),"judgedecode_vs_SI":round(float(stats.pearsonr(res["composite"][0],ySI)[0]),3),
                 "corr_SI_judgecomp":round(float(stats.pearsonr(ySI,yj)[0]),3)}
print(out["partials"],flush=True)
json.dump(out,open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/decode_judge_targets_llama.json","w"),indent=1)
