# -*- coding: utf-8 -*-
# Scale-test trainer: per-person LoRA on a large base model, loading the base ONCE
# and reusing it across pids via PeftModel.unload() (avoids reloading a 14B/32B base
# 64x from NFS). Identical LoRA config to align_batch_finetune.py (r=8, a=16, q/v, 3ep).
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse, glob, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader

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

class DS(Dataset):
    def __init__(self, msgs, tok, maxlen=256):
        self.e=[]
        for m in msgs:
            t=tok(m, truncation=True, max_length=maxlen, padding='max_length', return_tensors='pt')
            ids=t['input_ids'][0]; am=t['attention_mask'][0]; lb=ids.clone(); lb[am==0]=-100
            self.e.append((ids,am,lb))
    def __len__(self): return len(self.e)
    def __getitem__(self,i):
        ids,am,lb=self.e[i]; return {'input_ids':ids,'attention_mask':am,'labels':lb}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--text_dir',default='<DATA_DIR>/training_text')
    ap.add_argument('--epochs',type=int,default=3); ap.add_argument('--lr',type=float,default=5e-5)
    ap.add_argument('--bs',type=int,default=2); ap.add_argument('--pids',default='')
    a=ap.parse_args()
    dev='cuda'
    tok=AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    files=sorted(glob.glob(os.path.join(a.text_dir,'*.txt')))
    if a.pids:
        want=set(a.pids.split(',')); files=[f for f in files if os.path.basename(f)[:-4] in want]
    print(f"MODEL={a.model}  n_files={len(files)}  out={a.output}  (load-once + unload reuse)", flush=True)
    base=AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev)
    print("base loaded once", flush=True)
    done=0
    for f in files:
        pid=os.path.basename(f)[:-4]
        if os.path.exists(os.path.join(a.output,pid,'adapter_model.safetensors')):
            print(f"EXISTS {pid}",flush=True); done+=1; continue
        msgs=clean(open(f,encoding='utf-8',errors='ignore').read().splitlines())
        if len(msgs)<20:
            print(f"SKIP {pid} n={len(msgs)}",flush=True); continue
        cfg=LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj','v_proj'], lora_dropout=0.05, task_type='CAUSAL_LM')
        pm=get_peft_model(base,cfg); pm.train()
        loader=DataLoader(DS(msgs,tok), batch_size=a.bs, shuffle=True, drop_last=True)
        opt=torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
        for ep in range(a.epochs):
            tl=0.0; nb=0
            for b in loader:
                out=pm(input_ids=b['input_ids'].to(dev), attention_mask=b['attention_mask'].to(dev), labels=b['labels'].to(dev))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(); tl+=out.loss.item(); nb+=1
            print(f"{pid} ep{ep+1}/{a.epochs} loss={tl/max(nb,1):.4f} nmsg={len(msgs)}",flush=True)
        sp=os.path.join(a.output,pid); os.makedirs(sp,exist_ok=True); pm.save_pretrained(sp)
        # revert base to clean state for reuse (unload removes LoRA modules, no merge)
        base=pm.unload()
        del pm, opt, loader; torch.cuda.empty_cache()
        done+=1; print(f"DONE {pid} ({done}/{len(files)})",flush=True)
    print(f"ALL_DONE trained/exist={done}",flush=True)

main()
