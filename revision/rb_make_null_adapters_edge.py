"""Zero-delta (lora_B := 0) adapters for the edge families, K copies each. Usage: <out> <K> fam=srcdir [fam=srcdir ...]"""
import os, sys, shutil, torch
from safetensors.torch import load_file, save_file
out = sys.argv[1]; K = int(sys.argv[2])
for spec in sys.argv[3:]:
    fam, src = spec.split("=", 1)
    a = sorted(d for d in os.listdir(src) if os.path.exists(os.path.join(src, d, "adapter_config.json")))[0]
    sd = load_file(os.path.join(src, a, "adapter_model.safetensors")); nb = 0
    for k in sd:
        if "lora_B" in k: sd[k] = torch.zeros_like(sd[k]); nb += 1
    for i in range(K):
        d = os.path.join(out, fam, f"null{i:02d}"); os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, a, "adapter_config.json"), d); save_file(sd, os.path.join(d, "adapter_model.safetensors"))
    print(fam, "from", a, "zeroed", nb, "->", K, "copies", flush=True)
