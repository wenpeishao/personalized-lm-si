# Variant of rb_decode_acts.py: drops layers with non-finite, constant or overflowing activations (recorded in the output) and takes the permutation-null maximum over every 6th layer instead of every 3rd.
# Generic representation decode: per-layer PCA-20 ridge LOOCV vs SI, best layer, selection-corrected permutation, Fisher CI.
import csv, json, sys, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
NPZ=sys.argv[1]; TAG=sys.argv[2]; NPERM=int(sys.argv[3]) if len(sys.argv)>3 else 300
Z="<ROOT>/"
ps={r["ID"]:float(r["si_mean"]) for r in csv.DictReader(open(Z+"screen_data/agent/participant_summary.csv")) if r.get("si_mean","")!=""}
z=np.load(NPZ,allow_pickle=True); pids=[str(p) for p in z["pids"]]; keep=[i for i,p in enumerate(pids) if p in ps]
A=z["acts"][keep].astype(np.float64); y=np.array([ps[pids[i]] for i in keep]); n=len(y)
bad=[L for L in range(A.shape[1]) if (not np.isfinite(A[:,L]).all()) or np.nanstd(A[:,L],axis=0).max()==0 or np.abs(A[:,L]).max()>1e6]
print("dropping layers (non-finite / zero-var / overflow):",bad,flush=True)
keepL=[L for L in range(A.shape[1]) if L not in bad]; A=A[:,keepL]; A=np.nan_to_num(A); nL=A.shape[1]; LMAP=keepL
print(f"{TAG}: n_adapters={len(pids)} n={n} layers={nL} hidden={A.shape[2]}",flush=True)
def loo(X,y):
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); pc=PCA(20).fit(sc.transform(X[tr])); m=RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(X[tr])),y[tr]); pred[te]=m.predict(pc.transform(sc.transform(X[te])))
    return pred
rs=[stats.pearsonr(loo(A[:,L],y),y)[0] for L in range(1,nL)]; b=int(np.argmax(rs))+1; rb=max(rs)
rng=np.random.RandomState(0); null=[]
for i in range(NPERM):
    yp=rng.permutation(y); null.append(max(stats.pearsonr(loo(A[:,L],yp),yp)[0] for L in range(1,nL,6)))
p=(np.sum(np.array(null)>=rb)+1)/(NPERM+1); zz=np.arctanh(rb); se=1/np.sqrt(n-3); ci=[float(np.tanh(zz-1.96*se)),float(np.tanh(zz+1.96*se))]
out={"tag":TAG,"dropped_layers":bad,"layer_map":LMAP,"n":n,"layers":nL,"best_layer":b,"r":round(float(rb),3),"ci":[round(c,3) for c in ci],"sel_perm_p":round(float(p),3),"n_layers_r_gt_.2":int(np.sum(np.array(rs)>.2)),"profile":[round(float(v),3) for v in rs]}
print(f"{TAG}: best L{b}/{nL-1} LOOCV r={rb:+.3f} CI={out['ci']} sel-p={p:.3f} | layers>.2: {out['n_layers_r_gt_.2']}/{nL-1} | profile every 4th: "+" ".join(f"{rs[L]:+.2f}" for L in range(0,nL-1,4)),flush=True)
json.dump(out,open(Z+f"wpworkspace/Screenshot-Conversational-Agent/revision/results/decode_{TAG}.json","w"),indent=1)
