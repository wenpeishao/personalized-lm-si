"""Six-panel appendix figure: per-layer LOO r of SI decoded from dW*h_bar (E3) vs dW*random (E4).
LFM3 adapters live only on its 11 attention layers (model layers 2,4,...,22); the x-axis uses model layer ids
so the activation best layer (hidden-state index) sits at the right place."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "revision/results"
FAM = [("qwen3", "Qwen3-8B"), ("llama", "Llama-3.1-8B"), ("qwen25inst", "Qwen2.5-7B-Inst"),
       ("qwen25_14b", "Qwen2.5-14B"), ("gemma3n" if False else "gemma", "Gemma-3n"), ("lfm3", "LFM3-1.7B")]
LFM3_ATT = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]   # from config.json layer_types != conv
fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharey=True)
for ax, (key, name) in zip(axes.ravel(), FAM):
    d = json.load(open(f"{R}/weightspace_decode_{key}.json"))
    e3 = d["E3_dW_times_hbar"]["profile"]; e4 = d["E4_dW_times_random"]["profile"]
    x = LFM3_ATT if key == "lfm3" else list(range(len(e3)))
    ax.axhline(0, color="0.7", lw=.8)
    ax.plot(x, e3, "o-", ms=3, color="#1f4e79", label="ΔW·h̄ (base-model input)")
    ax.plot(x, e4, "s--", ms=3, color="#b0413e", label="ΔW·random (matched norm)")
    La = d["activations_ref"]["best_layer"]
    ax.axvline(La, color="0.3", ls=":", lw=1)
    ax.text(La, .62, f"act. layer {La}\nr={d['activations_ref']['r']:.2f}", fontsize=7, ha="center", va="top", color="0.3")
    ax.set_title(f"{name} (n={d['n']})", fontsize=10)
    ax.set_xlabel("model layer" + (" (attention layers only)" if key == "lfm3" else ""), fontsize=8)
    ax.set_ylim(-.65, .65); ax.tick_params(labelsize=8)
axes[0, 0].set_ylabel("LOO r with EMA SI", fontsize=9); axes[1, 0].set_ylabel("LOO r with EMA SI", fontsize=9)
axes[0, 0].legend(fontsize=7, loc="lower left")
fig.suptitle("Weight-space decode per layer: ΔW applied to the base model's own prompt representation vs. a random input", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .96])
out = sys.argv[1] if len(sys.argv) > 1 else f"{R}/fig_dwh_vs_random_layers.png"
fig.savefig(out, dpi=200); print("saved", out)
