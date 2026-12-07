# -*- coding: utf-8 -*-
# E5 (revision): equal-count learning curve. Build per-tier training_text dirs with exactly N
# cleaned messages per person (uniform random sample, fixed seed), only for persons with >= N cleaned
# messages. The cleaning rule is identical to align_batch_finetune.py so counts match the trainer.
import os, sys, glob, json, random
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
tiers = [int(t) for t in sys.argv[1].split(",")]; outroot = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
summary = {}
for N in tiers:
    od = os.path.join(outroot, f"training_text_sub{N}"); os.makedirs(od, exist_ok=True); kept = []
    for f in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        pid = os.path.basename(f)[:-4]
        msgs = clean(open(f, encoding="utf-8", errors="ignore").read().splitlines())
        if len(msgs) < N: continue
        rng = random.Random(f"{seed}-{pid}-{N}")
        sub = rng.sample(msgs, N)
        open(os.path.join(od, pid + ".txt"), "w", encoding="utf-8").write("\n".join(sub) + "\n"); kept.append(pid)
    summary[N] = {"n_persons": len(kept), "pids": kept}
    print(f"tier {N}: {len(kept)} persons", flush=True)
json.dump(summary, open(os.path.join(outroot, "subsample_summary.json"), "w"), indent=1)
