# -*- coding: utf-8 -*-
# Variant of rb_lc_tok_summary.py: summarises the *_v2.json outputs of rb_decode_lc_tok_v2.py.
# Summarise the equal-token learning curve over seeds: per tier, per-seed r, mean-of-draws (Fisher-z mean of
# best-layer r and of the layer-averaged r), pairwise layer-profile agreement (Pearson r between profiles).
import json, glob, re, itertools, numpy as np
R="<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/"
out={}
for f in sorted(glob.glob(R+"learning_curve_tokens_qwen3_T*_seed*_v2.json")):
    T,s=re.search(r"_T(\d+)_seed(\d)",f).groups(); d=json.load(open(f)); k=next(iter(d))
    out.setdefault(T,{})[s]=d[k]
summ={}
for T,seeds in sorted(out.items(),key=lambda x:int(x[0])):
    rs=[v["subsampled"]["r"] for v in seeds.values()]; ns=[v["n"] for v in seeds.values()]
    profs=[v["subsampled"].get("profile") for v in seeds.values()]
    agree=[round(float(np.corrcoef(a,b)[0,1]),2) for a,b in itertools.combinations([p for p in profs if p],2)]
    f36=[v["fixed36_subset"]["r"] for v in seeds.values() if "fixed36_subset" in v]
    summ[T]={"seeds":sorted(seeds),"n":ns,"r_per_seed":rs,"mean_r_fisher":round(float(np.tanh(np.mean(np.arctanh(rs)))),3),
             "fixed36_r_per_seed":f36,"fixed36_mean_r":round(float(np.tanh(np.mean(np.arctanh(f36)))),3) if f36 else None,
             "layer_profile_agreement":agree,"full_same_persons":[v["full_adapters_same_persons"]["r"] for v in seeds.values()]}
    print(T,summ[T])
json.dump(summ,open(R+"learning_curve_tokens_qwen3_summary_v2.json","w"),indent=1)
