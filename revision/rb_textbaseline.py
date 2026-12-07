# -*- coding: utf-8 -*-
# E10 (revision): strong direct text-analysis baselines on the SAME raw authored messages,
# predicting person-level EMA SI, evaluated out-of-sample at the person level.
#  (a) frozen mental-bert mean-pooled embeddings -> person mean -> StandardScaler/PCA-20/RidgeCV LOOCV
#  (b) fine-tuned mental-bert regression head (message-level target = person SI), GroupKFold(8) by
#      person, 2 epochs, person-level prediction = mean over the person's held-out messages
#  (c) same as (b) but classification head on median-split SI (AUC + point-biserial)
# Per-person messages capped at CAP (random, fixed seed) so that verbose persons do not dominate.
import os, sys, glob, json, random, csv, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, GroupKFold
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="<WORK>/wpworkspace/models/mental-bert-base-uncased")
ap.add_argument("--text_dir", default="<WORK>/agent/arena/training_text")
ap.add_argument("--si_csv", default="<WORK>/agent/arena/participant_message_counts.csv")
ap.add_argument("--out", required=True)
ap.add_argument("--cap", type=int, default=400)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--folds", type=int, default=8)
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
si = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open(a.si_csv)) if r.get("si_mean", "") not in ("", "NA", "nan")}
persons = []; texts = []; groups = []; ys = []
for f in sorted(glob.glob(os.path.join(a.text_dir, "*.txt"))):
    pid = os.path.basename(f)[:-4]
    if pid not in si: continue
    msgs = clean(open(f, encoding="utf-8", errors="ignore").read().splitlines())
    if len(msgs) < 50: continue
    rng = random.Random(f"cap-{pid}"); msgs = rng.sample(msgs, min(a.cap, len(msgs)))
    gi = len(persons); persons.append(pid)
    for m in msgs: texts.append(m); groups.append(gi); ys.append(si[pid])
groups = np.array(groups); ys = np.array(ys); ysi = np.array([si[p] for p in persons])
print(f"persons={len(persons)} messages={len(texts)}", flush=True)
dev = "cuda"; tok = AutoTokenizer.from_pretrained(a.model)
def fisher_ci(r, n):
    z = np.arctanh(r); se = 1/np.sqrt(n-3); return float(np.tanh(z-1.96*se)), float(np.tanh(z+1.96*se))
res = {"n_persons": len(persons), "n_messages": len(texts), "cap": a.cap}

# ---------- (a) frozen embeddings
enc = AutoModel.from_pretrained(a.model).to(dev).eval()
E = np.zeros((len(texts), enc.config.hidden_size), np.float32)
with torch.no_grad():
    for i in range(0, len(texts), 128):
        b = tok(texts[i:i+128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
        E[i:i+128] = ((h*m).sum(1)/m.sum(1)).cpu().numpy()
Xp = np.stack([E[groups == g].mean(0) for g in range(len(persons))])
pred = np.zeros(len(persons))
for tr, te in LeaveOneOut().split(Xp):
    sc = StandardScaler().fit(Xp[tr]); pc = PCA(20).fit(sc.transform(Xp[tr]))
    m = RidgeCV(alphas=[1,10,100,1000,10000]).fit(pc.transform(sc.transform(Xp[tr])), ysi[tr]); pred[te] = m.predict(pc.transform(sc.transform(Xp[te])))
r, p = stats.pearsonr(pred, ysi); res["frozen_mentalbert_loocv"] = {"r": round(float(r),3), "p": float(f"{p:.3g}"), "ci": fisher_ci(r, len(ysi)), "pred": pred.tolist()}
print(f"(a) frozen mental-bert person-mean LOOCV r={r:+.3f} p={p:.4f}", flush=True)
del enc; torch.cuda.empty_cache()

# ---------- (b)/(c) fine-tuned
class DS(torch.utils.data.Dataset):
    def __init__(self, idx, target): self.idx = idx; self.t = target
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]; return texts[j], float(self.t[j])
def collate(batch):
    t, y = zip(*batch); b = tok(list(t), padding=True, truncation=True, max_length=128, return_tensors="pt"); b["labels"] = torch.tensor(y); return b
def run(mode):
    gkf = GroupKFold(n_splits=a.folds); per_msg = np.zeros(len(texts))
    tgt = ys if mode == "reg" else (ys > np.median(ysi)).astype(float)
    for fi, (tr, te) in enumerate(gkf.split(np.zeros(len(texts)), tgt, groups)):
        torch.manual_seed(fi)
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        dl = DataLoader(DS(tr, tgt), batch_size=32, shuffle=True, collate_fn=collate)
        model.train()
        for ep in range(a.epochs):
            for b in dl:
                b = {k: v.to(dev) for k, v in b.items()}; lab = b.pop("labels")
                logit = model(**b).logits.squeeze(-1)
                loss = torch.nn.functional.mse_loss(logit, lab) if mode == "reg" else torch.nn.functional.binary_cross_entropy_with_logits(logit, lab)
                loss.backward(); opt.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te), 128):
                ids = te[i:i+128]; b = tok([texts[j] for j in ids], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                per_msg[ids] = model(**b).logits.squeeze(-1).cpu().numpy()
        print(f"  [{mode}] fold {fi+1}/{a.folds} done", flush=True)
        del model; torch.cuda.empty_cache()
    pp = np.array([per_msg[groups == g].mean() for g in range(len(persons))])
    out = {"pred": pp.tolist()}
    r, p = stats.pearsonr(pp, ysi); out.update(r=round(float(r),3), p=float(f"{p:.3g}"), ci=fisher_ci(r, len(ysi)))
    rho = stats.spearmanr(pp, ysi); out.update(rho=round(float(rho[0]),3), rho_p=float(f"{rho[1]:.3g}"))
    if mode == "clf":
        out["auc"] = round(float(roc_auc_score(ysi > np.median(ysi), pp)), 3)
    print(f"({mode}) fine-tuned mental-bert GroupKFold person-level r={r:+.3f} p={p:.4f} " + (f"AUC={out['auc']}" if mode=="clf" else ""), flush=True)
    return out
res["finetuned_mentalbert_reg"] = run("reg")
res["finetuned_mentalbert_clf"] = run("clf")
res["persons"] = persons; res["si"] = ysi.tolist()
json.dump(res, open(a.out, "w"), indent=1); print("ALL_DONE ->", a.out, flush=True)
