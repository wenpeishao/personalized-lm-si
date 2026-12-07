# Re-run copy of rb_lc_pooled_all.py; identical except that it writes learning_curve_pooled_all_qwen3_v2.json.
import csv, json, numpy as np, sys, os
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
# E5: pool ALL draws of ALL listed tiers as training rows (person x draw x tier), leave-one-PERSON-out,
# per-person prediction = mean over all their rows. Fixed 36-person cohort (persons present in every draw).
# Lean perms (50, every 6th layer). Usage: rb_lc_pooled_all.py 50,100,200,400
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
def load(f):
    z=np.load(f,allow_pickle=True); return {str(p):z["acts"][i] for i,p in enumerate(z["pids"])}
D=Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/"
tiers=[int(t) for t in sys.argv[1].split(",")]
full=load(Z+"wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz")
draws=[]
for N in tiers:
    for s in (0,1,2):
        f=D+(f"acts_sub{N}.npz" if s==0 else f"acts_sub{N}_seed{s}.npz")
        if os.path.exists(f): draws.append((N,s,load(f)))
fixed=[p for p in full if p in ps and all(p in d for _,_,d in draws)]; y=np.array([ps[p] for p in fixed])
print(f"draws={len(draws)} tiers={tiers} n={len(fixed)}",flush=True)
Xs=[np.stack([d[p] for p in fixed]) for _,_,d in draws]; L=Xs[0].shape[1]
def lopo(Xl,y):
    n=len(y); k=len(Xl); pred=np.zeros(n)
    Xall=np.concatenate(Xl,0); yall=np.tile(y,k); grp=np.tile(np.arange(n),k)
    for i in range(n):
        tr=grp!=i; te=grp==i
        sc=StandardScaler().fit(Xall[tr]); pc=PCA(20).fit(sc.transform(Xall[tr]))
        m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(Xall[tr])),yall[tr])
        pred[i]=m.predict(pc.transform(sc.transform(Xall[te]))).mean()
    return pred
rng=np.random.RandomState(0)
rs=[stats.pearsonr(lopo([X[:,l] for X in Xs],y),y)[0] for l in range(1,L)]; b=int(np.argmax(rs))+1
print(f"pooled all: best L{b} r={max(rs):+.3f} | L1 {rs[0]:+.3f} | mean over layers {np.mean(rs):+.3f}",flush=True)
null=[]
for _ in range(50):
    yp=rng.permutation(y); null.append(max(stats.pearsonr(lopo([X[:,l] for X in Xs],yp),yp)[0] for l in range(1,L,6)))
p=(np.sum(np.array(null)>=max(rs))+1)/51
out={"tiers":tiers,"draws":[(N,s) for N,s,_ in draws],"n":len(fixed),"best_layer":b,"r":round(float(max(rs)),3),"sel_perm_p":round(float(p),3),"r_L1":round(float(rs[0]),3),"mean_r_all_layers":round(float(np.mean(rs)),3),"r_by_layer":[round(float(r),3) for r in rs]}
print(f"pooled all ({len(draws)} draws): best L{b} r={max(rs):+.3f} sel-p={p:.3f}",flush=True)
json.dump(out,open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/learning_curve_pooled_all_qwen3_v2.json","w"),indent=1)
