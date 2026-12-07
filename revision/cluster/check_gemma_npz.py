import numpy as np, json
z=np.load("<WORK>/agent/arena/gemma_perlayer.npz",allow_pickle=True)
for k in z.keys(): print(k, getattr(z[k],"shape",None), z[k].dtype)
print(json.load(open("<WORK>/gemma-3n-e4b-it/config.json")).get("architectures"))
