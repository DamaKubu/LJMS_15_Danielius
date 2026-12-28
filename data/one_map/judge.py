import json, glob, numpy as np
R = json.load(open("converge.json")); old = np.load("points.npz"); new = {k: np.load("conv_" + k.replace("|", "_") + ".npz") for k in R}
OUT = ["llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b", "falcon3-mamba-7b", "xlstm-7b", "zamba2-7b", "falcon-h1-7b", "granite4-h-micro", "granite4-micro"]
fam = lambda k: "qwen" if "qwen" in k else "gemma" if "gemma" in k else "llama" if "llama" in k else k
iu = np.triu_indices(120, 1); ins = (iu[0] // 12) == (iu[1] // 12); rank = lambda v: np.argsort(np.argsort(v)).astype(float)
cor = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
def tab(x, how="plain"):
    x = x.astype(float); x = x - x.mean(0)
    if how == "drop": x = np.delete(x, np.argsort(-x.var(0))[:5], 1)
    if how == "even": x = x / (x.std(0) + 1e-6 * x.std())
    x = x / np.linalg.norm(x, axis=1, keepdims=True); return x @ x.T
def knn(A, B, k=10):
    a, b = A - 9 * np.eye(120), B - 9 * np.eye(120); a, b = np.argsort(-a, 1)[:, :k], np.argsort(-b, 1)[:, :k]
    return float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))
res = {}
print("agreement with 9 fixed outsiders (own family left out); chance of shared neighbours %.2f" % (10 / 119))
for how in ("plain", "drop", "even"):
    O = {o: tab(old[o], how) for o in OUT}; print("==", how, "| best single coordinate's share of variance shown for plain")
    for k in R:
        row = []
        for d in ("0.15", "0.3", "0.45", "0.6", "0.8"):
            T = tab(new[k][d], how); o_ = [o for o in OUT if fam(o) != fam(k)]
            row.append((np.mean([cor(T[iu], O[o][iu]) for o in o_]), np.mean([cor(T[iu][ins], O[o][iu][ins]) for o in o_]), np.mean([knn(T, O[o]) for o in o_])))
        res[how + "/" + k] = row; v = new[k]["0.45"].astype(float).var(0)
        print(f"{k:24s} loss {R[k]['loss_per_char']:.3f} | whole " + " ".join("%.2f" % r[0] for r in row) + " | inside " + " ".join("%.2f" % r[1] for r in row) + " | kNN " + " ".join("%.2f" % r[2] for r in row) + (f" | {v.max()/v.sum():.2f}" if how == "plain" else ""))
    t = [k for k in R if "|" not in k]
    for i, n in ((0, "whole"), (1, "inside"), (2, "kNN")): print("  P3 loss vs", n, "rank corr %.2f" % cor(np.array([R[k]["loss_per_char"] for k in t]), np.array([res[how + "/" + k][2][i] for k in t])), "n", len(t))
# P2: resample words
q = [k for k in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b") if k in R]; rng = np.random.default_rng(0); O = {o: tab(old[o]) for o in OUT}; T = {k: tab(new[k]["0.45"]) for k in q}; B = []
for _ in range(300):
    s = np.unique(rng.integers(0, 120, 120)); u = np.triu_indices(len(s), 1); ix = np.ix_(s, s); B.append([np.mean([cor(T[k][ix][u], O[o][ix][u]) for o in OUT]) for k in q])
B = np.array(B); print("P2", q, "share of resamples where last beats first %.3f" % (B[:, -1] > B[:, 0]).mean(), "gain 95%", np.round(np.percentile(B[:, -1] - B[:, 0], [2.5, 97.5]), 3))
json.dump(res, open("judge.json", "w"))
