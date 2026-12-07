#!/bin/bash
# LFM3 preflight on the cluster submission node: transformers-5 overlay + load/LoRA/forward smoke (CPU).
set -u
T=<WORK>/wpworkspace/pylib/tf512
mkdir -p "$T"
echo "== versions"
conda run --no-capture-output -n rcsgg python -c "import transformers,peft,torch;print(\"rcsgg\",transformers.__version__,peft.__version__,torch.__version__)"
echo "== overlay install -> $T"
rm -rf "$T"; mkdir -p "$T"
conda run --no-capture-output -n rcsgg pip install --target "$T" --no-deps "transformers==5.22.1" "peft==0.21.2" hf-xet httpx httpcore h11 anyio sniffio 2>&1 | tail -2
REQ=$(grep -h -E "^Requires-Dist: (tokenizers|huggingface-hub|safetensors)" "$T"/transformers-5.22.1.dist-info/METADATA | grep -v "extra ==" | sed "s/Requires-Dist: //; s/ //g")
echo "transformers core deps: $REQ"
conda run --no-capture-output -n rcsgg pip install --target "$T" --no-deps $REQ 2>&1 | tail -2
conda run --no-capture-output -n rcsgg pip install --target "$T" httpx2 2>&1 | tail -1
ls "$T" | grep -i -E "hub|httpx|tokenizers|transformers-" | tr "
" " "; echo
rm -rf ~/.cache/huggingface/modules/transformers_modules/LFM3*
ls "$T" | tr "
" " "; echo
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
