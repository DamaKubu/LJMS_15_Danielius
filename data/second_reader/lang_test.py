import sys, json
import numpy as np
sys.path.insert(0, "../shapes/scripts")
import words as W
name, at = sys.argv[1], int(sys.argv[2])
SCR = sys.argv[3]
S = 500
X8 = np.load(f"{SCR}/{name}.npy").astype(np.float64)
G = np.repeat(np.arange(10), 12)
def lev(a, b):
    r = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(r[j] + 1, n[-1] + 1, r[j - 1] + (x != y)))
        r = n
    return r[-1] / max(len(a), len(b))
def split(rng, kind="words"):
    if kind == "groups":
        g = rng.permutation(10)[:5]
        f = np.where(np.isin(G, g))[0]
    else:
        f = np.concatenate([rng.permutation(np.where(G == g)[0])[:6] for g in range(10)])
    return f, np.setdiff1d(np.arange(120), f)
def hits(q, c, same, metric):
    """q, c: states [n,d] of the two languages. returns per word [2n] hit among all / other language only / whether nearest is in own language"""
    n = len(q); Z = np.r_[q, c]
    K = Z @ Z.T; d = np.diag(K)
    sim = K / np.sqrt(d[:, None] * d[None]) if metric == "cos" else 2 * K - d[:, None] - d[None]
    np.fill_diagonal(sim, -np.inf)
    want = np.r_[np.arange(n, 2 * n), np.arange(n)]
    top = sim.argmax(1)
    own = np.r_[np.zeros(n), np.ones(n)]; o = own[:, None] == own[None]
    cross = np.where(o, -np.inf, sim).argmax(1)
    return top == want, cross == want, own[top] == own
def unit(v): return v / np.linalg.norm(v)
def study(X, E, L, S=S, kind="words", keep=None, metric="cos", nfit=None):
    R = {}
    rng = np.random.default_rng(12345)
    for s in range(S):
        fit, test = split(rng, kind)
        if nfit: fit = rng.permutation(fit)[:nfit]
        if keep is not None: test = test[keep[test]]; fit = fit[keep[fit]]
        a, b = X[:120], X[L]
        m = np.r_[a[fit], b[fit]].mean(0)
        a, b = a - m, b - m
        D = a[fit] - b[fit]
        md = unit(D.mean(0))
        _, _, V = np.linalg.svd(D, full_matrices=False)
        dirs = {"none": None, "pc1": V[0], "mean": md}
        if len(fit) > 3:
            Vc = np.linalg.svd(D - D.mean(0), full_matrices=False)[2]
            dirs["centred_pc1"] = Vc[0]
            wr = rng.permutation(fit); dirs["wrong"] = np.linalg.svd(a[fit] - b[wr], full_matrices=False)[2][0]
            P = np.r_[a[fit], b[fit]]; Vp = np.linalg.svd(P, full_matrices=False)[2]
            dirs["pooled_pc1"] = Vp[0]
            dirs["rand_whole"] = unit(rng.standard_normal(X.shape[1]))
            dirs["rand_span"] = unit(rng.standard_normal(len(Vp) - 1) @ Vp[:-1])
            R.setdefault("cos_pc1_mean", []).append(abs(V[0] @ md)); R.setdefault("cos_pc1_centredpc1", []).append(abs(V[0] @ Vc[0])); R.setdefault("cos_pc1_pooledpc1", []).append(abs(V[0] @ Vp[0]))
            R.setdefault("share_D_on_pc1", []).append(((D @ V[0]) ** 2).sum() / (D ** 2).sum())
            R.setdefault("share_pooled_var_on_pc1", []).append(((P @ V[0]) ** 2).sum() / (P ** 2).sum())
        for k, v in dirs.items():
            p, q = a[test], b[test]
            if v is not None: p, q = p - np.outer(p @ v, v), q - np.outer(q @ v, v)
            t, c, o = hits(p, q, None, metric)
            n = len(test)
            for kk, vv in (("all", t.mean()), ("other", c.mean()), ("ownlang", o.mean()), ("en2x", t[:n].mean()), ("x2en", t[n:].mean())):
                R.setdefault(f"{k}.{kk}", []).append(vv)
        p, q = a[test] - a[fit].mean(0), b[test] - b[fit].mean(0)
        t, c, o = hits(p, q, None, metric); R.setdefault("each_lang_centred.all", []).append(t.mean()); R.setdefault("each_lang_centred.other", []).append(c.mean())
        R.setdefault("gain", []).append(R["pc1.all"][-1] - R["none.all"][-1])
    return {k: [round(float(x), 3) for x in (np.mean(v), *np.percentile(v, [2.5, 97.5]))] for k, v in R.items()}
X = X8.mean(0)[:, at]
ES, LT = slice(120, 240), slice(240, 360)
out = {}
d = np.array([lev(a, b) for a, b in zip(W.EN, W.ES)])
print("identical/close spellings:", [(a, b) for a, b, z in zip(W.EN, W.ES, d) if z <= .5])
keep = d > 0.5
out["main"] = study(X, None, ES)
out["euclid"] = study(X, None, ES, metric="euc")
out["no_cognates"] = study(X, None, ES, keep=keep)
out["unseen_groups"] = study(X, None, ES, kind="groups")
out["lithuanian"] = study(X, None, LT, S=100)
for n in (1, 2, 5, 10, 20): out[f"fit{n}"] = study(X, None, ES, S=200, nfit=n)
show = lambda r, ks: " | ".join(f"{k} {r[k]}" for k in ks if k in r)
for k, r in out.items():
    print("\n##", k, len(r)); print(show(r, r if k == "main" else ["none.all", "pc1.all", "mean.all", "none.other", "pc1.other", "none.ownlang", "pc1.ownlang", "wrong.all", "rand_whole.all", "gain"]))
Ds = np.array([[lev(a, b) if i != j else 9 for j, b in enumerate(W.EN + W.ES)] for i, a in enumerate(W.EN + W.ES)])
print("spelling, nearest of all 240:", np.mean(Ds.argmin(1) == np.r_[np.arange(120, 240), np.arange(120)]))
out["layers"] = {}
for l in range(X8.shape[2]):
    r = study(X8.mean(0)[:, l], None, ES, S=40); out["layers"][l] = {k: r[k] for k in ("none.all", "pc1.all", "none.other", "pc1.other")}
    print("layer", l, r["none.all"][0], r["pc1.all"][0], "other only", r["none.other"][0], r["pc1.other"][0])
# words drawn with replacement is not possible for a nearest-word test; leave-20%-of-words-out jackknife interval instead: per-word hit rates
per = np.zeros(240); cnt = np.zeros(240); per0 = np.zeros(240); rng = np.random.default_rng(5)
for s in range(500):
    fit, test = split(rng); a, b = X[:120], X[ES]; m = np.r_[a[fit], b[fit]].mean(0); a, b = a - m, b - m
    v = unit((a[fit] - b[fit]).mean(0)); i = np.r_[test, test + 120]
    per0[i] += hits(a[test], b[test], None, "cos")[0]; per[i] += hits(a[test] - np.outer(a[test] @ v, v), b[test] - np.outer(b[test] @ v, v), None, "cos")[0]; cnt[i] += 1
h, h0 = (per / cnt).reshape(2, 120).mean(0), (per0 / cnt).reshape(2, 120).mean(0)
bs = np.array([[x[i].mean() for x in (h0, h, h - h0)] for i in (rng.integers(0, 120, 120) for _ in range(4000))])
print("over WORDS (bootstrap of pairs): before, after, gain", np.round([h0.mean(), h.mean(), (h - h0).mean()], 3), np.round(np.percentile(bs, [2.5, 97.5], 0), 3).tolist())
out["word_bootstrap"] = dict(mean=[h0.mean(), h.mean(), (h - h0).mean()], ci=np.percentile(bs, [2.5, 97.5], 0).tolist())
print("by group after:", {g: round(h[i * 12:i * 12 + 12].mean(), 2) for i, g in enumerate(W.GROUPS)})
json.dump(out, open(f"lang_{name}.json", "w"), indent=1)
