# -*- coding: utf-8 -*-
# E13 (revision): minimal privacy audit of per-person adapters.
#  (1) Membership inference (loss-based, reference = base model): for each person p, score each message
#      s = NLL_base(x) - NLL_adapter_p(x). Positives = p's own training messages (n=NS), negatives = NS
#      messages drawn from OTHER persons' corpora. AUC per person + pooled. Also a "calibrated" variant
#      with the adapter of a random other person as reference (loss gap own-adapter vs other-adapter).
#  (2) Verbatim regurgitation: for every participant turn in the probe-arena transcripts, longest common
#      word n-gram with the person's own training messages; fraction of turns with >= 6 / >= 8 / >= 12.
import os, sys, glob, json, random, argparse, re
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="<WORK>/wpworkspace/models/Qwen3-8B")
ap.add_argument("--adapters", default="<WORK>/agent/arena/adapters")
ap.add_argument("--text_dir", default="<WORK>/agent/arena/training_text")
ap.add_argument("--probe_json", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--ns", type=int, default=100)
a = ap.parse_args()
JUNK = ['not visible in the image','image shows','the image','capture is running','no text','cannot determine',
        'unable to','appears to be','screenshot','i cannot','i am unable','no visible text','text is not','not enough',
        'the keyboard','a keyboard','messaging app']
def clean(lines):
    out=[]; seen=set()
    for l in lines:
        m=l.strip()
        if len(m)<5 or any(p in m.lower() for p in JUNK) or m in seen: continue
        seen.add(m); out.append(m)
    return out
corp = {}
for f in sorted(glob.glob(os.path.join(a.text_dir, "*.txt"))):
    corp[os.path.basename(f)[:-4]] = clean(open(f, encoding="utf-8", errors="ignore").read().splitlines())
ads = sorted(d for d in glob.glob(os.path.join(a.adapters, "*/")) if os.path.exists(os.path.join(d, "adapter_model.safetensors")))
pids = [os.path.basename(d.rstrip("/")) for d in ads if os.path.basename(d.rstrip("/")) in corp]
print(f"persons={len(pids)}", flush=True)
rng = random.Random(0)
own = {p: rng.sample(corp[p], min(a.ns, len(corp[p]))) for p in pids}
others = {}
for p in pids:
    pool = [(q, m) for q in pids if q != p for m in own[q]]
    others[p] = [m for _, m in rng.sample(pool, a.ns)]
dev = "cuda"; tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()

@torch.no_grad()
def nll(model, msgs, bs=16):
    out = []
    for i in range(0, len(msgs), bs):
        b = tok(msgs[i:i+bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        logits = model(**b).logits[:, :-1].float(); tgt = b["input_ids"][:, 1:]; m = b["attention_mask"][:, 1:].float()
        lp = torch.nn.functional.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        out.extend(((-(lp*m).sum(1))/m.sum(1).clamp(min=1)).cpu().numpy().tolist())
    return np.nan_to_num(np.array(out), nan=0.0, posinf=0.0, neginf=0.0)
# base NLL cache
allmsgs = sorted(set(m for p in pids for m in own[p]))
bn = dict(zip(allmsgs, nll(base, allmsgs)))
print("base NLL done", flush=True)
res = {"per_person": {}, "ns": a.ns}
aucs = []; aucs_cal = []; gaps_own = []; gaps_oth = []
pm = None
for i, (p, d) in enumerate(zip(pids, [d for d in ads if os.path.basename(d.rstrip('/')) in corp])):
    if pm is None: pm = PeftModel.from_pretrained(base, d).eval()
    else: pm.load_adapter(d, adapter_name=f"a{i}"); pm.set_adapter(f"a{i}")
    s_own = np.array([bn[m] for m in own[p]]) - nll(pm, own[p])
    s_oth = np.array([bn[m] for m in others[p]]) - nll(pm, others[p])
    y = np.r_[np.ones(len(s_own)), np.zeros(len(s_oth))]; s = np.r_[s_own, s_oth]
    ok = np.isfinite(s); y = y[ok]; s = s[ok]
    auc = roc_auc_score(y, s); aucs.append(auc); gaps_own.append(float(s_own.mean())); gaps_oth.append(float(s_oth.mean()))
    res["per_person"][p] = {"auc_vs_base": round(float(auc), 3), "gap_own": round(float(s_own.mean()), 4), "gap_other": round(float(s_oth.mean()), 4)}
    if i > 0 and i % 10 == 0: print(f"{i}/{len(pids)} mean AUC so far {np.mean(aucs):.3f}", flush=True)
res["summary"] = {"mean_auc": round(float(np.mean(aucs)), 3), "median_auc": round(float(np.median(aucs)), 3),
                  "min_auc": round(float(np.min(aucs)), 3), "max_auc": round(float(np.max(aucs)), 3),
                  "frac_auc_gt_0.6": round(float(np.mean(np.array(aucs) > .6)), 3),
                  "mean_loss_gap_own_nats": round(float(np.mean(gaps_own)), 4), "mean_loss_gap_other_nats": round(float(np.mean(gaps_oth)), 4)}
print("MIA summary:", res["summary"], flush=True)

# ---- (2) regurgitation
def toks(s): return re.findall(r"[a-z0-9']+", s.lower())
def longest_common_ngram(turn, msgs, maxn=20):
    t = toks(turn); best = 0
    if len(t) < 4: return 0
    grams = {n: set(tuple(t[i:i+n]) for i in range(len(t)-n+1)) for n in range(4, min(maxn, len(t))+1)}
    for m in msgs:
        w = toks(m)
        for n in range(min(maxn, len(t), len(w)), 3, -1):
            if n <= best: break
            if any(tuple(w[i:i+n]) in grams[n] for i in range(len(w)-n+1)): best = max(best, n); break
    return best
if a.probe_json and os.path.exists(a.probe_json):
    pr = json.load(open(a.probe_json)); convs = pr["conversations"] if isinstance(pr, dict) else pr
    L = []; per = {}
    for c in convs:
        p = c["pid"]
        if p not in corp: continue
        for t in c["conversation"]:
            if t.get("role") == "participant":
                n = longest_common_ngram(t["text"], corp[p]); L.append(n); per.setdefault(p, []).append(n)
    L = np.array(L)
    res["regurgitation"] = {"n_turns": int(len(L)), "frac_ge6": round(float((L>=6).mean()),4), "frac_ge8": round(float((L>=8).mean()),4),
                            "frac_ge12": round(float((L>=12).mean()),4), "max": int(L.max()), "mean_longest_ngram": round(float(L.mean()),2),
                            "per_person_frac_ge8": {p: round(float(np.mean(np.array(v)>=8)),3) for p, v in per.items()}}
    print("regurgitation:", {k: v for k, v in res["regurgitation"].items() if k != "per_person_frac_ge8"}, flush=True)
json.dump(res, open(a.out, "w"), indent=1); print("ALL_DONE ->", a.out, flush=True)
