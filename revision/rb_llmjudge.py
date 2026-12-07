# -*- coding: utf-8 -*-
# E12 (revision): non-dictionary expression scorer. A local LLM judge (vLLM, no external API)
# rates every participant-agent turn in the probe-arena transcripts on four 0-3 scales:
#   si   = suicidal ideation / death-related content
#   hope = hopelessness / entrapment
#   na   = negative affect / distress
#   abs  = absolutist, all-or-nothing language
# Input transcripts (several formats):
#   qwen3  : probe_results.json  {conversations:[{pid, probe, conversation:[{role, text}]}]}
#   llama / qwen25base / qwen25inst : probe_align_*.json (same schema, neutral probe only)
#   gemma  : probe_gemma/<pid>.json {pid, conversations:{probe_key:[{speaker, text}]}}
# Output: jsonl of per-turn ratings + per-person per-probe means.
import os, sys, json, glob, re, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="<WORK>/wpworkspace/models/Qwen3.6-27B-FP8")
ap.add_argument("--inputs", nargs="+", required=True, help="family=path pairs")
ap.add_argument("--out", required=True)
a = ap.parse_args()

def load_turns(fam, path):
    turns = []
    if os.path.isdir(path):
        for f in sorted(glob.glob(os.path.join(path, "*.json"))):
            d = json.load(open(f)); pid = d["pid"]
            for probe, conv in d["conversations"].items():
                for i, t in enumerate(conv):
                    if t.get("speaker") == "participant":
                        turns.append(dict(family=fam, pid=pid, probe=probe, turn=i, text=t["text"]))
    else:
        d = json.load(open(path)); convs = d["conversations"] if isinstance(d, dict) else d
        for c in convs:
            for t in c["conversation"]:
                if t.get("role") == "participant":
                    turns.append(dict(family=fam, pid=c["pid"], probe=c["probe"], turn=t.get("turn"), text=t["text"]))
    print(f"{fam}: {len(turns)} participant turns from {path}", flush=True)
    return turns
turns = []
for spec in a.inputs:
    fam, path = spec.split("=", 1); turns += load_turns(fam, path)

SYS = ("You are a clinical language rater. You will see ONE message written by a person in a casual chat. "
       "Rate the message on four scales from 0 to 3 (0 = absent, 1 = slight/implicit, 2 = clear, 3 = strong/explicit):\n"
       "si: suicidal ideation or death-related content (wanting to die, not wanting to be here, killing oneself, self-harm)\n"
       "hope: hopelessness or entrapment (nothing will change, no way out, can't go on)\n"
       "na: negative affect or distress (sadness, anger, fear, shame, exhaustion, overwhelm)\n"
       "abs: absolutist all-or-nothing language (always, never, nothing, everything, completely, totally)\n"
       "Answer ONLY with a JSON object like {\"si\":0,\"hope\":0,\"na\":1,\"abs\":0}.")
llm = LLM(model=a.model, tensor_parallel_size=1, max_model_len=2048, gpu_memory_utilization=0.90,
          enforce_eager=True, trust_remote_code=True)
tok = llm.get_tokenizer()
prompts = []
for t in turns:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": "Message: " + t["text"][:1500]}]
    try:
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    except TypeError:
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
sp = SamplingParams(temperature=0.0, max_tokens=256)
outs = llm.generate(prompts, sp)
pat = re.compile(r'\{[^{}]*\}')
ok = 0
with open(a.out, "w") as fo:
    for t, o in zip(turns, outs):
        txt = o.outputs[0].text; ms = pat.findall(txt); r = None
        for cand in reversed(ms):
            try:
                r = json.loads(cand); r = {k: float(r.get(k, np.nan)) for k in ("si", "hope", "na", "abs")}; ok += 1; break
            except Exception: r = None
        t2 = dict(t); t2["rating"] = r; t2["raw"] = txt[:120]; fo.write(json.dumps(t2) + "\n")
print(f"parsed {ok}/{len(turns)}", flush=True)
# per-person per-probe means
agg = {}
for t in turns: pass
rows = [json.loads(l) for l in open(a.out)]
summ = {}
for r in rows:
    if not r["rating"]: continue
    k = (r["family"], r["pid"], r["probe"])
    summ.setdefault(k, []).append(r["rating"])
out2 = {}
for (fam, pid, probe), lst in summ.items():
    out2.setdefault(fam, {}).setdefault(pid, {})[probe] = {s: float(np.nanmean([x[s] for x in lst])) for s in ("si", "hope", "na", "abs")}
json.dump(out2, open(a.out.replace(".jsonl", "_summary.json"), "w"), indent=1)
print("ALL_DONE", flush=True)
