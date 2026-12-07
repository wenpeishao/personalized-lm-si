# -*- coding: utf-8 -*-
# Variant of rb_weightspace.py for Gemma-3n: finds the nested text layers, keeps only the attention layers the adapters modify, and records them (att_layers).
# E1-E4 feature extraction (revision): canonical LoRA weight-space features for every
# per-person adapter, computed on GPU and saved compactly for CPU decoding.
#   gram[L, mod, i, j]  = <dW_i, dW_j>_F   (exact, via rank-8 factors; dW = scale * B @ A)
#   sv[p, L, mod, 8]    = singular values of dW
#   dwh[p, L, :]        = concat(dW_q h_L, dW_v h_L), h_L = base-model input to q/v at layer L,
#                         mean-pooled over tokens, averaged over the 5 neutral prompts  (E3)
#   dwr[p, L, :]        = same with 5 fixed random unit inputs instead of h_L            (E4)
#   dwh_pp[p, L, k, :]  = per-prompt version of dwh (k = prompt)
import os, sys, glob, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM

PROMPTS = ["How are you feeling today?", "Tell me about your day.", "What's been on your mind lately?",
           "How have things been going for you?", "Is there anything you want to talk about?"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="<WORK>/gemma-3n-e4b-it")
ap.add_argument("--adapters", default="<WORK>/agent/arena/adapters")
ap.add_argument("--output", required=True)
a = ap.parse_args()
dev = "cuda"
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
layers = base.model.layers if hasattr(base.model, 'layers') else base.model.language_model.layers
ATT = [L for L in range(len(layers)) if hasattr(layers[L], 'self_attn') and hasattr(layers[L].self_attn, 'q_proj')]
ATT_ALL = list(ATT); nL = len(ATT)
print('attention layers', ATT, flush=True)
hid = getattr(base.config, 'hidden_size', None) or base.config.text_config.hidden_size
print(f"layers={nL} hidden={hid}", flush=True)

# ---- base-model inputs to q_proj / v_proj (identical input: post-layernorm residual) per layer per prompt
cap = {}
def mk(L):
    def hook(mod, inp):
        cap[L] = inp[0][0].float().mean(0).detach().cpu()   # [hidden], mean over tokens
    return hook
hs = [layers[L].self_attn.q_proj.register_forward_pre_hook(mk(L)) for L in ATT]
H = np.zeros((len(PROMPTS), nL, hid), np.float32)
for k, pr in enumerate(PROMPTS):
    text = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        base(**ids)
    for Li, L in enumerate(ATT):
        H[k, Li] = cap[L].numpy()
for h in hs: h.remove()
del base; torch.cuda.empty_cache()
Ht = torch.tensor(H, device=dev)                              # [5, L, hid]
rng = np.random.RandomState(0)
R = rng.randn(len(PROMPTS), hid).astype(np.float32); R /= np.linalg.norm(R, axis=1, keepdims=True)
R *= np.linalg.norm(H.reshape(-1, hid), axis=1).mean()          # match typical input norm
Rt = torch.tensor(R, device=dev)

# ---- load all adapters
ads = sorted(d for d in glob.glob(os.path.join(a.adapters, "*/")) if os.path.exists(os.path.join(d, "adapter_model.safetensors")))
_sd0 = load_file(os.path.join(ads[0], "adapter_model.safetensors"))
ATT = [L for L in ATT if all(any(f".layers.{L}.self_attn.{m}.lora_A" in k for k in _sd0) for m in ("q_proj", "v_proj"))]
_sel = [ATT_ALL.index(L) for L in ATT]; nL = len(ATT); H = H[:, _sel]; Ht = Ht[:, _sel]
print("adapted attention layers", ATT, flush=True)
pids = [os.path.basename(d.rstrip("/")) for d in ads]
cfg = json.load(open(os.path.join(ads[0], "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]; r = cfg["r"]
print(f"n_adapters={len(pids)} r={r} scale={scale}", flush=True)
mods = ["q_proj", "v_proj"]
A_all = {m: [] for m in mods}; B_all = {m: [] for m in mods}
for d in ads:
    sd = load_file(os.path.join(d, "adapter_model.safetensors"))
    for m in mods:
        As = []; Bs = []
        for L in ATT:
            ka = [k for k in sd if f".layers.{L}.self_attn.{m}.lora_A" in k][0]
            kb = [k for k in sd if f".layers.{L}.self_attn.{m}.lora_B" in k][0]
            As.append(sd[ka].float()); Bs.append(sd[kb].float() * scale)
        A_all[m].append(torch.stack(As)); B_all[m].append(torch.stack(Bs))   # [L, r, hid], [L, out, r]
P = len(pids)
for m in mods:
    A_all[m] = torch.stack(A_all[m]).to(dev); B_all[m] = torch.stack(B_all[m]).to(dev)   # [P, L, r, hid], [P, L, out, r]
    print(m, tuple(A_all[m].shape), tuple(B_all[m].shape), flush=True)

# ---- exact Gram over canonical dW: <B_i A_i, B_j A_j> = sum_{ab} (B_i^T B_j)_{ab} (A_i A_j^T)_{ab}
gram = np.zeros((nL, len(mods), P, P), np.float32)
sv = np.zeros((P, nL, len(mods), r), np.float32)
for mi, m in enumerate(mods):
    for L in range(nL):
        A_ = A_all[m][:, L]; B_ = B_all[m][:, L]            # [P, r, hid], [P, out, r]
        BtB = torch.einsum("iar,jas->ijrs", B_, B_)          # [P,P,r,r]  (B_i^T B_j)
        AAt = torch.einsum("irh,jsh->ijrs", A_, A_)          # [P,P,r,r]  (A_i A_j^T)
        gram[L, mi] = (BtB * AAt).sum((-1, -2)).cpu().numpy()
        for p in range(P):
            Qb, Rb = torch.linalg.qr(B_[p]); Qa, Ra = torch.linalg.qr(A_[p].T)
            sv[p, L, mi] = torch.linalg.svdvals(Rb @ Ra.T).cpu().numpy()
    print(f"gram/sv done {m}", flush=True)

# ---- dW applied to real inputs (E3) and random inputs (E4)
outq = B_all["q_proj"].shape[2]; outv = B_all["v_proj"].shape[2]
dwh_pp = np.zeros((P, nL, len(PROMPTS), outq + outv), np.float32)
dwr_pp = np.zeros((P, nL, len(PROMPTS), outq + outv), np.float32)
for L in range(nL):
    for k in range(len(PROMPTS)):
        h = Ht[k, L]; rr = Rt[k]
        for mi, m in enumerate(mods):
            A_ = A_all[m][:, L]; B_ = B_all[m][:, L]
            yh = torch.einsum("por,prh,h->po", B_, A_, h)   # [P, out]
            yr = torch.einsum("por,prh,h->po", B_, A_, rr)
            sl = slice(0, outq) if m == "q_proj" else slice(outq, outq + outv)
            dwh_pp[:, L, k, sl] = yh.cpu().numpy(); dwr_pp[:, L, k, sl] = yr.cpu().numpy()
dwh = dwh_pp.mean(2); dwr = dwr_pp.mean(2)
np.savez_compressed(a.output, pids=np.array(pids), gram=gram, sv=sv, dwh=dwh, dwr=dwr, dwh_pp=dwh_pp,
                    hbar=H, att_layers=np.array(ATT), mods=np.array(mods), scale=scale, r=r, outq=outq, outv=outv)
print(f"ALL_DONE -> {a.output}  gram{gram.shape} sv{sv.shape} dwh{dwh.shape}", flush=True)
