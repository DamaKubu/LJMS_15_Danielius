import json, os, numpy as np
R = json.load(open("pythia.json")); old = np.load("points.npz"); OUT = ["llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b", "falcon3-mamba-7b", "xlstm-7b", "zamba2-7b", "falcon-h1-7b", "granite4-h-micro", "granite4-micro"]
iu = np.triu_indices(120, 1); ins = (iu[0] // 12) == (iu[1] // 12); rank = lambda v: np.argsort(np.argsort(v)).astype(float); cor = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
def tab(x, drop=0):
    x = x.astype(float); x = x - x.mean(0); x = np.delete(x, np.argsort(-x.var(0))[:drop], 1); x = x / np.linalg.norm(x, axis=1, keepdims=True); return x @ x.T
O = [tab(old[o]) for o in OUT]; res = {}
def show(k, f):
    z = np.load(f); row = [np.mean([cor(tab(z[d])[iu], o[iu]) for o in O]) for d in z.files]; x = z["0.45"].astype(float); v = x.var(0)
    i = np.mean([cor(tab(x)[iu][ins], o[iu][ins]) for o in O]); e = np.mean([cor(tab(x, 5)[iu], o[iu]) for o in O]); res[k] = [row[2], i, e]
    print(f"{k:22s} whole by depth " + " ".join("%.2f" % r for r in row) + f" | inside {i:.2f} | 5 biggest coordinates off {e:.2f} | biggest {v.max()/v.sum():.2f}")
for k in R: show(k, f"conv_{k}.npz")
for f in ("conv32_pythia-70m@40000.npz", "conv32_pythia-70m@143000.npz"):
    if os.path.exists(f): show(f[4:-4], f)
json.dump(res, open("judge_pythia.json", "w"))
