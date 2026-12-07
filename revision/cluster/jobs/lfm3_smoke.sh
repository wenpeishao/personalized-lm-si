#!/bin/bash
set -u
T=<WORK>/wpworkspace/pylib/tf512
rm -rf ~/.cache/huggingface/modules/transformers_modules/LFM3*
echo "== smoke with overlay"
cat > /tmp/lfm3_smoke_$$.py <<'PY'
import torch, time; t=time.time()
import transformers, peft; print("versions", transformers.__version__, peft.__version__, torch.__version__)
from transformers import AutoModelForCausalLM, AutoTokenizer
p="<ROOT>/wpworkspace/models/LFM3-1.7B-Base"
tok=AutoTokenizer.from_pretrained(p, trust_remote_code=True); print("tok ok", len(tok))
m=AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16); print("model ok", round(sum(x.numel() for x in m.parameters())/1e9,2), "B", round(time.time()-t,1), "s")
n=[k for k,_ in m.named_modules() if k.endswith(("q_proj","v_proj"))]; print("qv modules", len(n), n[:2])
from peft import LoraConfig, get_peft_model
pm=get_peft_model(m, LoraConfig(r=8, lora_alpha=16, target_modules=n, lora_dropout=0.05, task_type="CAUSAL_LM")); pm.print_trainable_parameters()
ids=tok("hello there", return_tensors="pt"); o=pm(**ids, labels=ids["input_ids"], output_hidden_states=True); print("fwd ok loss", float(o.loss), "n_hidden", len(o.hidden_states))
try:
    text=tok.apply_chat_template([{"role":"user","content":"How are you feeling today?"}], tokenize=False, add_generation_prompt=True); print("chat template ok:", repr(text[:80]))
except Exception as e: print("chat template FAIL", e)
PY
PYTHONPATH="$T" conda run --no-capture-output -n rcsgg python /tmp/lfm3_smoke_$$.py 2>&1 | tail -30
echo "== PREFLIGHT_END"
