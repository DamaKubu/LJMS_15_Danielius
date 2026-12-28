"""One map? 14 models, the same 120 words. CPU only. Reads the saved states, writes result.json and points.npz.
A: Spanish translation nearest, layer by layer, before and after forgetting the language.
B: rotate one model's English words onto another's (fitted on 60 words, tested on the 60 others): is the nearest the same word?
C: the same rotation (English only), but the second model gets the Spanish words."""
import glob, json, os, sys, time
import numpy as np, torch
torch.set_num_threads(8)
D = "../shapes/runs/langs"
names = sorted(os.path.basename(p)[:-8] for p in glob.glob(D + r"\*.main.pt") if "0.5b" not in p)
rng = np.random.default_rng(28)
SPLITS = [rng.permutation(120) for _ in range(20)]
unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)
def curve(en, es, splits):
    out = []
    for s in splits:
        f, t = s[:60], s[60:]
        m = (en[f].mean(0) + es[f].mean(0)) / 2
        u = unit(en[f].mean(0) - es[f].mean(0))
        x = torch.cat([en[t], es[t]]) - m
        def hit(x, other):
            c = unit(x) @ unit(x).T; c.fill_diagonal_(-9)
            if other: c[:60, :60] = -9; c[60:, 60:] = -9
            j = torch.arange(120); return (c.argmax(1) == (j + 60) % 120).float().mean().item()
        y = x - (x @ u)[:, None] * u
        out.append([hit(x, 0), hit(y, 0), hit(x, 1)])
    return np.mean(out, 0).tolist()
res, EN, ES, groups, t0 = dict(curves={}), {}, {}, {}, time.time()
for n in names:
    z = torch.load(os.path.join(D, n + ".main.pt"), weights_only=True)
    x, k = z["x"], int(z["five"][2]); i = z["langs"].index("Spanish")
    res["curves"][n] = [curve(x[0][:, l].float(), x[i][:, l].float(), SPLITS[:6]) for l in range(x.shape[2])]
    EN[n], ES[n], groups[n] = x[0][:, k].float().clone(), x[i][:, k].float().clone(), z["group"]
    print(n, z["langs"][0], x.shape, "layer", k, np.round(res["curves"][n][k], 2), round(time.time() - t0), flush=True)
    del z, x
def fit(a, b, f, shuffle=None):
    ma, mb = a[f].mean(0), b[f].mean(0)
    A, B = unit(a - ma), unit(b - mb)
    g = f if shuffle is None else f[shuffle]
    Ua, _, Va = torch.linalg.svd(A[f], full_matrices=False); Ub, _, Vb = torch.linalg.svd(B[f], full_matrices=False)
    a2, b2 = A @ Va.T, B @ Vb.T
    U, _, V = torch.linalg.svd(a2[f].T @ b2[g]); return a2 @ (U @ V), b2, Vb
def same(p, q):
    c = unit(p) @ unit(q).T; return (c.argmax(1) == torch.arange(len(p))).float().mean().item()
res["groups"], res["pair"], res["shuffled"], res["spanish"], res["rsa"], res["rsa_inside"] = groups, {}, {}, {}, {}, {}
def cosm(a): a = unit(a - a.mean(0)); return (a @ a.T).numpy()
iu = np.triu_indices(120, 1); inside = (iu[0] // 12) == (iu[1] // 12)
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
C = {n: cosm(EN[n])[iu] for n in names}
for a in names:
    for b in names:
        if a == b: continue
        k = a + ">" + b; r = []
        for s in SPLITS[:10]:
            f, t = torch.tensor(s[:60]), torch.tensor(s[60:])
            p, q, _ = fit(EN[a], EN[b], f); w, q2, _ = fit(EN[a], EN[b], f, torch.randperm(60))
            # Spanish words of b in b's frame, own language mean off, b's English axes
            mb, me = EN[b][f].mean(0), ES[b][f].mean(0)
            _, _, Vb = torch.linalg.svd(unit(EN[b] - mb)[f], full_matrices=False)
            sp = unit(ES[b] - me) @ Vb.T
            r.append([same(p[t], q[t]), same(w[t], q2[t]), same(p[t], sp[t])])
        res["pair"][k], res["shuffled"][k], res["spanish"][k] = np.mean(r, 0).tolist()
        if a < b:
            res["rsa"][k] = float(np.corrcoef(rank(C[a]), rank(C[b]))[0, 1]); res["rsa_inside"][k] = float(np.corrcoef(rank(C[a][inside]), rank(C[b][inside]))[0, 1])
for q in ("pair", "shuffled", "spanish", "rsa", "rsa_inside"):
    v = np.array(list(res[q].values())); print(q, "mean %.3f min %.3f max %.3f" % (v.mean(), v.min(), v.max()), flush=True)
json.dump(res, open("result.json", "w"))
np.savez_compressed("points.npz", **{n: EN[n].half().numpy() for n in names}, **{n + "|es": ES[n].half().numpy() for n in names})
print("done", round(time.time() - t0))
