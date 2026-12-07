import numpy as np, sys, re
src, dst = sys.argv[1], sys.argv[2]
z = np.load(src, allow_pickle=True); keys = list(z.keys()); print(keys[:6])
lk = sorted([k for k in keys if re.fullmatch(r"layer_\d+", k)], key=lambda k: int(k.split("_")[1]))
pk = [k for k in keys if k not in lk and z[k].ndim == 1][0]; print("pid key", pk, "layers", len(lk))
acts = np.stack([z[k] for k in lk], 1).astype(np.float32); print("acts", acts.shape)
np.savez_compressed(dst, pids=np.array([str(p) for p in z[pk]]), acts=acts); print("saved", dst)
