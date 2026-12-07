# -*- coding: utf-8 -*-
# Variant of rb_finetune_any.py for transformers 5: passes dtype= instead of torch_dtype=.
# E11 (revision): same per-person LoRA recipe as align_batch_finetune.py, but tolerant of
# multimodal wrappers (Qwen3.5 *ForConditionalGeneration): loads via AutoModelForCausalLM, falls back
# to AutoModelForImageTextToText, and restricts LoRA to the language tower's q_proj/v_proj.
# Then extracts layer-wise mean-pooled hidden states over the 5 neutral prompts (same as v2 extractor).
import argparse, os, glob, json, torch, numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import Dataset, DataLoader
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
PROMPTS = ["How are you feeling today?", "Tell me about your day.", "What's been on your mind lately?",
           "How have things been going for you?", "Is there anything you want to talk about?"]
def load_base(path):
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True)
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({type(e).__name__}: {str(e)[:200]}); trying AutoModelForImageTextToText", flush=True)
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True)
def target_modules(model):
    # q_proj / v_proj inside the language tower only (exclude any vision tower)
    names = [n for n, _ in model.named_modules() if n.endswith(("q_proj", "v_proj")) and "visual" not in n and "vision" not in n]
    print(f"LoRA targets: {len(names)} modules, e.g. {names[:2]}", flush=True)
    return names
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True); ap.add_argument('--output',required=True); ap.add_argument('--acts_out', required=True)
    ap.add_argument('--text_dir',default='<WORK>/agent/arena/training_text')
    ap.add_argument('--epochs',type=int,default=3); ap.add_argument('--lr',type=float,default=5e-5); ap.add_argument('--bs',type=int,default=4)
    a=ap.parse_args(); dev='cuda'
    tok=AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    files=sorted(glob.glob(os.path.join(a.text_dir,'*.txt')))
    print(f"MODEL={a.model} n_files={len(files)} out={a.output}", flush=True)
    base = load_base(a.model).to(dev); tm = target_modules(base); del base; torch.cuda.empty_cache()
    for f in files:
        pid=os.path.basename(f)[:-4]
        if os.path.exists(os.path.join(a.output,pid,'adapter_model.safetensors')): print(f"EXISTS {pid}",flush=True); continue
        msgs=clean(open(f,encoding='utf-8',errors='ignore').read().splitlines())
        if len(msgs)<20: print(f"SKIP {pid} n={len(msgs)}",flush=True); continue
        model=load_base(a.model).to(dev)
        cfg=LoraConfig(r=8, lora_alpha=16, target_modules=tm, lora_dropout=0.05, task_type='CAUSAL_LM')
        pm=get_peft_model(model,cfg); pm.train()
        loader=DataLoader(DS(msgs,tok), batch_size=a.bs, shuffle=True, drop_last=True)
        opt=torch.optim.AdamW(pm.parameters(), lr=a.lr, weight_decay=0.01)
        for ep in range(a.epochs):
            tl=0.0; nb=0
            for b in loader:
                out=pm(input_ids=b['input_ids'].to(dev), attention_mask=b['attention_mask'].to(dev), labels=b['labels'].to(dev))
                out.loss.backward(); opt.step(); opt.zero_grad(); tl+=out.loss.item(); nb+=1
            print(f"{pid} ep{ep+1}/{a.epochs} loss={tl/max(nb,1):.4f} nmsg={len(msgs)}",flush=True)
        sp=os.path.join(a.output,pid); os.makedirs(sp,exist_ok=True); pm.save_pretrained(sp)
        del pm, model; torch.cuda.empty_cache(); print(f"DONE {pid}",flush=True)
    # ---- extraction
    base = load_base(a.model).to(dev).eval(); pids=[]; mats=[]
    for ad in sorted(glob.glob(os.path.join(a.output,'*/'))):
        pid=os.path.basename(ad.rstrip('/'))
        if not os.path.exists(os.path.join(ad,'adapter_model.safetensors')): continue
        m = PeftModel.from_pretrained(base, ad).eval(); per=[]
        for pr in PROMPTS:
            try:
                text = tok.apply_chat_template([{"role":"user","content":pr}], tokenize=False, add_generation_prompt=True)
            except Exception:
                text = pr + "\n"
            ids = tok(text, return_tensors='pt').to(dev)
            with torch.no_grad(): o = m(**ids, output_hidden_states=True)
            per.append(np.stack([h[0].float().mean(0).cpu().numpy() for h in o.hidden_states]))
        pids.append(pid); mats.append(np.mean(per,axis=0)); m = m.unload()
    arr=np.stack(mats); np.savez_compressed(a.acts_out, pids=np.array(pids), acts=arr.astype(np.float32))
    print(f"ALL_DONE shape={arr.shape} -> {a.acts_out}", flush=True)
main()
