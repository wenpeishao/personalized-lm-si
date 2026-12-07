# -*- coding: utf-8 -*-
# Layer-wise activation extraction: per-agent, per-LAYER mean-pooled hidden states over fixed prompts.
# Saves npz (pids + array [n_pids, n_layers, hidden]) to find WHICH layer encodes suicidal risk.
import argparse, os, glob, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

PROMPTS=["How are you feeling today?","Tell me about your day.","What's been on your mind lately?",
         "How have things been going for you?","Is there anything you want to talk about?"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True); ap.add_argument('--adapters',required=True); ap.add_argument('--output',required=True)
    a=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,trust_remote_code=True).to('cuda').eval()
    pids=[]; mats=[]
    ads=sorted(glob.glob(os.path.join(a.adapters,'*/')))
    print(f"n_adapters={len(ads)}",flush=True)
    for ad in ads:
        pid=os.path.basename(ad.rstrip('/'))
        if not os.path.exists(os.path.join(ad,'adapter_model.safetensors')): continue
        try: m=PeftModel.from_pretrained(base,ad).eval()
        except Exception as e: print(f"SKIP {pid}:{e}",flush=True); continue
        per_prompt=[]
        for pr in PROMPTS:
            text=tok.apply_chat_template([{"role":"user","content":pr}],tokenize=False,add_generation_prompt=True)
            ids=tok(text,return_tensors='pt').to('cuda')
            with torch.no_grad(): o=m(**ids,output_hidden_states=True)
            # stack all layers: [n_layers, hidden] mean over tokens
            layers=np.stack([h[0].float().mean(0).cpu().numpy() for h in o.hidden_states])
            per_prompt.append(layers)
        pids.append(pid); mats.append(np.mean(per_prompt,axis=0))  # [n_layers, hidden]
        m=m.unload()
        print(f"DONE {pid} ({len(pids)})",flush=True)
    arr=np.stack(mats)  # [n_pids, n_layers, hidden]
    np.savez_compressed(a.output, pids=np.array(pids), acts=arr.astype(np.float32))
    print(f"ALL_DONE shape={arr.shape}",flush=True)

main()
