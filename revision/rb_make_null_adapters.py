"""Make K copies of a zero-delta LoRA adapter (lora_B := 0) per family so arena_probes.py can generate
base-model-only conversations with the identical code path. Output: <out>/<fam>/null{k}/."""
import os, sys, json, shutil, torch
from safetensors.torch import load_file, save_file
fams = {"qwen3": "<WORK>/agent/arena/adapters", "llama": "<WORK>/agent/arena/adapters_align_llama",
        "qwen25inst": "<WORK>/agent/arena/adapters_align_qwen25inst", "qwen25_14b": "<WORK>/agent/arena/adapters_qwen25_14b",
        "gemma": "<WORK>/agent/arena/adapters_gemma", "lfm3": "<WORK>/agent/arena/revision/adapters_lfm3"}
out = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
for fam, src in fams.items():
    a = sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d)) and os.path.exists(os.path.join(src, d, "adapter_config.json")))[0]
    sd = load_file(os.path.join(src, a, "adapter_model.safetensors"))
    nb = 0
    for k in sd:
        if "lora_B" in k: sd[k] = torch.zeros_like(sd[k]); nb += 1
    for i in range(K):
        d = os.path.join(out, fam, f"null{i:02d}"); os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, a, "adapter_config.json"), d); save_file(sd, os.path.join(d, "adapter_model.safetensors"))
    print(fam, "from", a, "zeroed", nb, "lora_B tensors ->", K, "copies", flush=True)
