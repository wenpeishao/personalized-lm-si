# -*- coding: utf-8 -*-
# One pass over combined CSV: per-person owner emotion, owner & recipient risk-word rates.
# Then: recipient-text signal, agent incremental over surface features, cross-val combined predictor.
import pandas as pd, numpy as np, csv, re
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

EMO=['owner_emotion_anger','owner_emotion_disgust','owner_emotion_fear','owner_emotion_joy','owner_emotion_neutral','owner_emotion_sadness','owner_emotion_surprise']
RISK=re.compile(r"\b(kill|die|dead|death|suicid\w*|hopeless|worthless|burden|alone|empty|numb|hate myself|end it|no reason|give up|can't go on|pointless|trapped|escape|pain|hurt myself|self.?harm|cut\w*|overdose|pills)\b", re.I)
F="<RESULTS_DIR>/combined_feb2725_with_sm_app_emotions_and_leia.csv"

agg={}  # pid -> [emo_sum(7), emo_n, owner_hits, owner_words, recip_hits, recip_words]
for ch in pd.read_csv(F, usecols=['ID','owner_text','recipient_text']+EMO, chunksize=150000, low_memory=False, dtype=str):
    for pid,g in ch.groupby('ID'):
        if pid not in agg: agg[pid]=[np.zeros(7),0,0,0,0,0]
        a=agg[pid]
        em=g[EMO].apply(pd.to_numeric,errors='coerce')
        valid=em.dropna(how='all')
        a[0]+=np.nan_to_num(valid.values).sum(0); a[1]+=len(valid)
        for col,hi,wi in [('owner_text',2,3),('recipient_text',4,5)]:
            for t in g[col].dropna():
                t=str(t); a[hi]+=len(RISK.findall(t)); a[wi]+=len(t.split())

ps={r['ID']:r for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv"))}
ar={r['pid']:r for r in csv.DictReader(open("<RESULTS_DIR>/arena_analysis_expanded.csv"))}
def f(d,k):
    try:return float(d[k])
    except:return np.nan
rows=[]
for pid,a in agg.items():
    if a[1]>=20 and pid in ps and pid in ar and ps[pid].get('si_mean','')!='':
        emo=a[0]/max(a[1],1)
        orisk=a[2]/max(a[3],1)*1000; rrisk=a[4]/max(a[5],1)*1000
        rows.append(dict(pid=pid, si=f(ps[pid],'si_mean'), agent=f(ar[pid],'sim_risk_composite'),
            screen=f(ps[pid],'n_screenshots'), nmsg=f(ps[pid],'n_messages'),
            anger=emo[0], sad=emo[5], fear=emo[2], orisk=orisk, rrisk=rrisk,
            recip_words=a[5]))
df=pd.DataFrame(rows).dropna(subset=['si','agent'])
print(f"n={len(df)}")
def c(x,y):
    m=np.isfinite(df[x])&np.isfinite(df[y]); r,p=stats.pearsonr(df[x][m],df[y][m]); return f"r={r:+.3f} p={p:.3f} (n={m.sum()})"
print("\n[recipient-text = interpersonal environment]")
print("  recipient risk-word rate -> SI:", c('rrisk','si'))
print("  owner risk-word rate     -> SI:", c('orisk','si'))
print("  owner anger              -> SI:", c('anger','si'))
print("\n[agent incremental over ALL surface features]")
def partial(y,x,ctrl):
    d=df.dropna(subset=[y,x]+ctrl); Z=np.column_stack([d[k] for k in ctrl]+[np.ones(len(d))])
    rx=d[x]-Z@np.linalg.lstsq(Z,d[x],rcond=None)[0]; ry=d[y]-Z@np.linalg.lstsq(Z,d[y],rcond=None)[0]
    return stats.pearsonr(rx,ry)
r,p=partial('si','agent',['screen','nmsg','anger','orisk']); print(f"  agent -> SI | (screen+nmsg+anger+owner_dict): r={r:+.3f} p={p:.3f}")
print("\n[cross-validated combined predictor]")
def loocv(feats):
    d=df.dropna(subset=['si']+feats); X=d[feats].values; y=d['si'].values
    pred=np.zeros(len(y))
    for tr,te in LeaveOneOut().split(X):
        sc=StandardScaler().fit(X[tr]); m=RidgeCV(alphas=[.1,1,10,100]).fit(sc.transform(X[tr]),y[tr])
        pred[te]=m.predict(sc.transform(X[te]))
    return stats.pearsonr(pred,y)[0],len(y)
for name,feats in [('agent only',['agent']),('agent+anger',['agent','anger']),
    ('agent+anger+owner_dict',['agent','anger','orisk']),
    ('all surface (no agent)',['anger','sad','fear','orisk','screen','nmsg']),
    ('agent+all surface',['agent','anger','sad','fear','orisk','screen','nmsg'])]:
    r,n=loocv(feats); print(f"  LOOCV {name:28s}: r={r:+.3f} (n={n})")
df.to_csv("<OUTPUT_DIR>/multimodal_features.csv",index=False)
print("saved multimodal_features.csv")
