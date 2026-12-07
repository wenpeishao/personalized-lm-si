import csv, json, numpy as np, sys, os
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
# E5 fixed-person learning curve, seed 0 vs seed 1 draws (same persons, same tiers). Lean perms (50, every 6th layer).
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
D=Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/"
tiers=[int(t) for t in sys.argv[1].split(",")] if len(sys.argv)>1 else [100,200,400]
A={}
for N in tiers:
    for s in (0,1,2):
        f=D+(f"acts_sub{N}.npz" if s==0 else f"acts_sub{N}_seed{s}.npz")
        if os.path.exists(f): A[(N,s)]=load(f)
full=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz")
ref=load(D+"acts_sub400.npz")
fixed=[p for p in full if p in ps and p in ref and all(p in A[k] for k in A)]; y=np.array([ps[p] for p in fixed])
print("keys",sorted(A.keys()),"fixed set n=",len(fixed),"SI sd",round(float(y.std()),3),flush=True)
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rng=np.random.RandomState(0); out={"n":len(fixed),"si_sd":float(y.std()),"pids":fixed,"y":[float(v) for v in y]}
def run(tag,X):
    preds=[loo(X[:,L],y) for L in range(1,X.shape[1])]; rs=[stats.pearsonr(pr,y)[0] for pr in preds]; b=int(np.argmax(rs))+1
    null=[]
    for _ in range(50):
        yp=rng.permutation(y); null.append(max(stats.pearsonr(loo(X[:,L],yp),yp)[0] for L in range(1,X.shape[1],6)))
    p=(np.sum(np.array(null)>=max(rs))+1)/51
    out[tag]={"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3),"r_by_layer":[round(float(r),3) for r in rs],"pred_best":[round(float(v),4) for v in preds[b-1]],"pred_mean_layers":[round(float(v),4) for v in np.mean(preds,0)]}
    print(f"{tag}: best L{b} r={max(rs):+.3f} sel-p={p:.3f} | L1 {rs[0]:+.3f} | mean over layers {np.mean(rs):+.3f}",flush=True)
for N in tiers:
    Xs={}
    for s in (0,1,2):
        if (N,s) in A:
            Xs[s]=np.stack([A[(N,s)][p] for p in fixed]); run(f"tier{N}_seed{s}",Xs[s])
    if len(Xs)>=2:
        run(f"tier{N}_meanseeds",sum(Xs.values())/len(Xs))
        ks=sorted(Xs)
        for i in range(len(ks)):
            for j in range(i+1,len(ks)):
                r0=np.array(out[f"tier{N}_seed{ks[i]}"]["r_by_layer"]); r1=np.array(out[f"tier{N}_seed{ks[j]}"]["r_by_layer"])
                a=round(float(stats.pearsonr(r0,r1)[0]),3); out[f"tier{N}_layer_r_agreement_{ks[i]}{ks[j]}"]=a
                print(f"tier{N}: layer-wise r agreement seeds {ks[i]} vs {ks[j]} = {a:+.3f}",flush=True)
if "full" in sys.argv[2:]: run("full",np.stack([full[p] for p in fixed]))
tag="_".join(str(t) for t in tiers)
json.dump(out,open(Z+f"wpworkspace/Screenshot-Conversational-Agent/revision/results/learning_curve_fixedset_seeds_pred_qwen3_t{tag}.json","w"),indent=1)
