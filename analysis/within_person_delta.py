# -*- coding: utf-8 -*-
# Within-person test: does CHANGE in agent risk-language (1st half -> 2nd half of messages)
# track CHANGE in EMA suicidal ideation across the same two study halves?
# Reuses the existing temporal-split scorer. CPU-only.
import sys, io, contextlib
import numpy as np, pandas as pd
from scipy import stats

ARENA = r"<RESULTS_DIR>"
sys.path.insert(0, ARENA)

# import the existing scorer (executes its scoring; capture its noise)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import temporal_split_analysis as T
first = T.first_person['risk_composite']    # per-pid, 1st half of messages
second = T.second_person['risk_composite']  # per-pid, 2nd half of messages
print("scorer loaded. pids: first=%d second=%d" % (len(first), len(second)))

# ---- per-person per-half SI from timestamped EMA ----
EMA = r"<EMA_DIR>/filtered_2h_images_7030_reclassified.csv"
e = pd.read_csv(EMA, usecols=["ID","ema_notif_time","activeSI","passiveSI"])
# one row per EMA window
e = e.dropna(subset=["ema_notif_time"]).copy()
e["t"] = pd.to_datetime(e["ema_notif_time"], errors="coerce")
e = e.dropna(subset=["t"])
# combined SI = active + passive (fallback to whichever present)
e["SI"] = e[["activeSI","passiveSI"]].mean(axis=1)
e = e.dropna(subset=["SI"])
# collapse to EMA-window level (first value per ID+time)
ew = e.groupby(["ID","ema_notif_time"]).agg(t=("t","first"), SI=("SI","first")).reset_index()

def half_means(g):
    g = g.sort_values("t")
    n = len(g)
    if n < 4: return None
    mid = n//2
    return g["SI"].iloc[:mid].mean(), g["SI"].iloc[mid:].mean(), n

rows=[]
for pid, g in ew.groupby("ID"):
    hm = half_means(g)
    if hm is None: continue
    if pid in first.index and pid in second.index:
        rows.append(dict(pid=pid, s1=first[pid], s2=second[pid],
                         si1=hm[0], si2=hm[1], n_ema=hm[2]))
df = pd.DataFrame(rows)
print("matched pids with both scores + >=4 EMA:", len(df))

df["d_score"] = df["s2"] - df["s1"]
df["d_si"]    = df["si2"] - df["si1"]

def rep(name, x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]
    if len(x)<5: print(f"  {name}: n={len(x)} too few"); return
    r,p = stats.pearsonr(x,y)
    rho,pp = stats.spearmanr(x,y)
    # permutation on y
    rng=np.random.RandomState(0); null=[]
    for _ in range(5000):
        null.append(stats.pearsonr(x, rng.permutation(y))[0])
    perm_p = (np.sum(np.abs(null)>=abs(r))+1)/(len(null)+1)
    print(f"  {name}: n={len(x)}  Pearson r={r:+.3f} p={p:.3f}  Spearman rho={rho:+.3f} p={pp:.3f}  perm_p={perm_p:.3f}")

print("\n=== WITHIN-PERSON CHANGE: delta(agent risk score) vs delta(EMA SI) ===")
rep("d_score vs d_si", df["d_score"], df["d_si"])

print("\n=== controls / context ===")
rep("s1 vs si1 (1st-half cross-sectional)", df["s1"], df["si1"])
rep("s2 vs si2 (2nd-half cross-sectional)", df["s2"], df["si2"])
# person-mean-centered stacked within-person corr (equivalent, robustness)
long=[]
for _,r in df.iterrows():
    mS=(r.s1+r.s2)/2; mI=(r.si1+r.si2)/2
    long.append((r.s1-mS, r.si1-mI)); long.append((r.s2-mS, r.si2-mI))
long=np.array(long)
rep("within-person centered (stacked)", long[:,0], long[:,1])

print("\ndelta stats: d_score sd=%.4f  d_si mean=%.3f sd=%.3f  (n=%d)" %
      (df["d_score"].std(), df["d_si"].mean(), df["d_si"].std(), len(df)))
df.to_csv(r"<OUTPUT_DIR>/within_person_delta.csv", index=False)
print("saved within_person_delta.csv")
