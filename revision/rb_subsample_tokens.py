# -*- coding: utf-8 -*-
# Equal-TOKEN learning-curve tiers (revision follow-up). Same cleaning as rb_subsample.py,
# but each person's training file holds a uniform random subset of messages whose cumulative Qwen3
# token count is the first to reach T tokens; only persons with >= T cleaned tokens are kept.
# usage: rb_subsample_tokens.py 20000,40000,80000 OUTROOT SEED TOKENIZER_PATH
import os, sys, glob, json, random
from transformers import AutoTokenizer
SRC = "<WORK>/agent/arena/training_text"
JUNK = ['not visible in the image','image shows','the image','capture is running',
        'no text','cannot determine','unable to','appears to be','screenshot',
        'i cannot','i am unable','no visible text','text is not','not enough',
        'the keyboard','a keyboard','messaging app']
def clean(lines):
    out=[]; seen=set()
    for l in lines:
        m=l.strip()
        if len(m)<5: continue
        if any(p in m.lower() for p in JUNK): continue
        if m in seen: continue
        seen.add(m); out.append(m)
    return out
tiers=[int(t) for t in sys.argv[1].split(",")]; outroot=sys.argv[2]; seed=int(sys.argv[3]); tokp=sys.argv[4]
tok=AutoTokenizer.from_pretrained(tokp)
persons={}
for f in sorted(glob.glob(os.path.join(SRC,"*.txt"))):
    pid=os.path.basename(f)[:-4]
    msgs=clean(open(f,encoding="utf-8",errors="ignore").read().splitlines())
    lens=[len(x) for x in tok(msgs, add_special_tokens=False)["input_ids"]] if msgs else []
    persons[pid]=(msgs,lens,sum(lens))
summary={"tokens_per_person":{p:v[2] for p,v in persons.items()},"msgs_per_person":{p:len(v[0]) for p,v in persons.items()}}
for T in tiers:
    od=os.path.join(outroot,f"training_text_tok{T}"); os.makedirs(od,exist_ok=True); kept={}
    for pid,(msgs,lens,tot) in persons.items():
        if tot<T: continue
        rng=random.Random(f"tok-{seed}-{pid}-{T}"); order=list(range(len(msgs))); rng.shuffle(order)
        sub=[]; acc=0
        for i in order:
            sub.append(msgs[i]); acc+=lens[i]
            if acc>=T: break
        open(os.path.join(od,pid+".txt"),"w",encoding="utf-8").write("\n".join(sub)+"\n")
        kept[pid]={"n_msgs":len(sub),"n_tokens":acc}
    summary[str(T)]={"n_persons":len(kept),"persons":kept}
    print(f"tier {T} tokens: {len(kept)} persons; median msgs {sorted(v['n_msgs'] for v in kept.values())[len(kept)//2] if kept else 0}",flush=True)
json.dump(summary,open(os.path.join(outroot,"subsample_tokens_summary.json"),"w"),indent=1)
