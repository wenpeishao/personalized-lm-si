import io, contextlib, sys, os, json, numpy as np, pandas as pd
from scipy import stats
Z="<ROOT>/"; AR=Z+"screen_data/agent/agent_arena"
os.chdir(AR); sys.path.insert(0,AR)
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    import temporal_split_analysis as T
first=T.first_person['risk_composite']; second=T.second_person['risk_composite']
e=pd.read_csv(AR+"/combined_feb2725_with_sm_app_emotions_and_leia.csv",usecols=["ID","time","si1","si2","si3","si4"],low_memory=False).dropna(subset=["time"]).drop_duplicates(["ID","time"])
e["t"]=pd.to_datetime(e["time"],errors="coerce"); e=e.dropna(subset=["t"])
for c in("si1","si2","si3","si4"): e[c]=pd.to_numeric(e[c],errors="coerce")
e=e.dropna(subset=["si1","si2","si3","si4"]); e["si"]=e[["si1","si2","si3","si4"]].sum(1)-4
half={}
for pid,g in e.groupby("ID"):
    g=g.sort_values("t"); k=len(g)//2
    if k>=3: half[pid]=(g["si"].iloc[:k].mean(),g["si"].iloc[k:].mean())
pids=[p for p in first.index if p in second.index and p in half]; n=len(pids)
f=np.array([first[p] for p in pids]); s=np.array([second[p] for p in pids]); y1=np.array([half[p][0] for p in pids]); y2=np.array([half[p][1] for p in pids])
def partial(x,y,c):
    Zm=np.column_stack([np.ones(len(x)),c]); rx=x-Zm@np.linalg.lstsq(Zm,x,rcond=None)[0]; ry=y-Zm@np.linalg.lstsq(Zm,y,rcond=None)[0]; return stats.pearsonr(rx,ry)
out=dict(n=n,first_to_second=stats.pearsonr(f,y2),first_to_first=stats.pearsonr(f,y1),second_to_second=stats.pearsonr(s,y2),second_to_first=stats.pearsonr(s,y1),prospective_partial_given_first_SI=partial(f,y2,y1),delta=stats.pearsonr(s-f,y2-y1))
for k,v in out.items(): print(k, v if k=="n" else f"r={v[0]:+.3f} p={v[1]:.3f}", flush=True)
json.dump({k:(v if k=="n" else [float(v[0]),float(v[1])]) for k,v in out.items()},open(Z+"wpworkspace/Screenshot-Conversational-Agent/revision/results/temporal_prospective_expression.json","w"),indent=1)
