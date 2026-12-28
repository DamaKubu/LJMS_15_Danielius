import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
import numpy as np

Z = np.load("points.npz")
C = np.load("counts.npz")
WORDS = [str(w) for w in C["words"]]
MODELS = [k for k in Z.files if "|" not in k]
P = {k: Z[k].astype(np.float64) for k in Z.files}
GROUP = np.repeat(np.arange(10), 12)
SRC, DST, ODD = "falcon3-mamba-7b", "qwen2.5-7b", "gemma3-4b"
# RENORM: rescale words to unit length again after projecting on the span of the fit words (what run.py does).
# First pass of this check ran without it; both are kept.
RENORM = True


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def fit(x, y):
    # best orthogonal map x -> y, restricted to the span of the fit words
    qx, rx = np.linalg.qr(x.T)
    qy, ry = np.linalg.qr(y.T)
    u, s, vt = np.linalg.svd(rx @ ry.T)
    r = int((s > 1e-9 * s[0]).sum())
    return qx @ u[:, :r], qy @ vt[:r].T


def split(seed):
    p = np.random.default_rng(seed).permutation(120)
    return p[:60], p[60:]


def scores(X, Y, tr, te, order=None, Yt=None):
    mx, my = X[tr].mean(0), Y[tr].mean(0)
    ytr = tr if order is None else order
    a, b = fit(unit(X[tr] - mx), unit(Y[ytr] - my))
    T = Y[te] - my if Yt is None else Yt[te] - Yt[tr].mean(0)
    p, q = unit(X[te] - mx) @ a, unit(T) @ b
    return unit(p) @ unit(q).T if RENORM else p @ q.T


def stats(S, te):
    best = S.argmax(1)
    n = np.arange(len(te))
    same = GROUP[te][:, None] == GROUP[te][None]
    within = np.where(same, S, -9).argmax(1)
    return [(best == n).mean(), (GROUP[te][best] == GROUP[te]).mean(),
            (within == n).mean(), np.bincount(best, minlength=len(te)).max()]


def run(name, X, Y, seeds=50, null=None, Yt=None):
    out = []
    for s in range(seeds):
        tr, te = split(s)
        rng = np.random.default_rng(1000 + s)
        order = None
        if null == "all":
            order = rng.permutation(tr)
        if null == "group":
            order = tr.copy()
            for g in range(10):
                m = GROUP[tr] == g
                order[m] = rng.permutation(tr[m])
        out.append(stats(scores(X, Y, tr, te, order, Yt), te))
    o = np.array(out)
    print(f"{name:46s} acc {o[:,0].mean():.3f} [{o[:,0].min():.2f}-{o[:,0].max():.2f}] group {o[:,1].mean():.2f} "
          f"within-group {o[:,2].mean():.2f} hub {o[:,3].mean():.1f}", flush=True)
    return o[:, 0].mean()


def ppmi(w, drop=False):
    c = w.astype(float)
    col = C["uni"].sum(0).astype(float)
    pmi = np.log(np.maximum(c, 1e-12) * col.sum() / (c.sum(1, keepdims=True) * col[None] + 1e-12))
    m = np.where(c > 0, np.maximum(pmi, 0), 0)
    return m[:, 120:] if drop else m


print("== 1")
A, B = P[SRC], P[DST]
run("mamba->qwen7", A, B)
run("mismatched pairs", A, B, null="all")
run("mismatched inside groups only", A, B, null="group")

def residual(X, seed):
    tr, te = split(seed)
    f = np.log(C["uni"].sum(0)[:120].astype(float))
    L = np.array([len(w) for w in WORDS], float)
    D = np.c_[np.eye(10)[GROUP], (f - f.mean()) / f.std(), (L - L.mean()) / L.std()]
    return X - D @ np.linalg.lstsq(D[tr], X[tr], rcond=1e-6)[0]


q = []
for s in range(30):
    tr, te = split(s)
    q.append(stats(scores(residual(A, s), residual(B, s), tr, te), te))
print("group means, frequency, length regressed out", np.mean(q, 0).round(3))
RENORM = False
run("mamba->qwen7, no renormalising", A, B)
run("mamba->qwen7 ES, no renormalising", A, B, Yt=P[DST + "|es"])
run("ppmi->mamba, no renormalising", ppmi(C["w8"].sum(0)), A)
RENORM = True

print("== 2")
res = {}
for i in MODELS:
    for j in MODELS:
        if i != j:
            res[i, j] = np.mean([stats(scores(P[i], P[j], *split(s)), split(s)[1])[0] for s in range(5)])
g = {k: v for k, v in res.items() if ODD in k}
o = {k: v for k, v in res.items() if ODD not in k}
for n, d in (("without gemma", o), ("with gemma", g)):
    print(n, len(d), "5 splits", f"min {min(d.values()):.3f} max {max(d.values()):.3f} mean {np.mean(list(d.values())):.3f}", min(d, key=d.get))
X = P[ODD]
v = X.var(0)
print("gemma top-1/top-5 share of variance", np.sort(v)[::-1][:5] / v.sum(), "abs max", abs(X).max())
c = int(v.argmax())
print("gemma coordinate", c, "distinct values", np.unique(X[:, c])[:12], "words with largest", [WORDS[k] for k in np.argsort(-abs(X[:, c]))[:5]])
print("others top-1 share", {m: round(float(P[m].var(0).max() / P[m].var(0).sum()), 3) for m in MODELS})
keep = np.argsort(v)[::-1][20:]
run("gemma->qwen7 raw", X, B, 20)
run("gemma->qwen7 without the single largest coord", np.delete(X, c, 1), B, 20)
R = [np.mean([stats(scores(np.delete(X, c, 1), P[m], *split(s)), split(s)[1])[0] for s in range(5)]) for m in MODELS if m != ODD]
print("gemma without it -> 13 others", round(min(R), 3), round(max(R), 3))
run("gemma->qwen7 without 20 largest coords", X[:, keep], B, 20)
run("gemma->qwen7 coords standardised", X / (X.std(0) + 1e-6), B, 20)

print("== 3")
ES = P[DST + "|es"]
run("mamba EN -> qwen7 ES, EN-only map", A, B, Yt=ES)
run("same, mismatched fit", A, B, null="all", Yt=ES)
run("ceiling: qwen7 EN -> qwen7 ES", B, B, Yt=ES)
r = []
for s in range(50):
    tr, te = split(s)
    a, b = fit(unit(A[tr] - A[tr].mean(0)), unit(B[tr] - B[tr].mean(0)))
    S = (unit(A[te] - A[tr].mean(0)) @ a) @ unit(unit(ES[te] - B[tr].mean(0)) @ b).T
    r.append((S.argmax(1) == np.arange(60)).mean())
print("no Spanish mean used", np.mean(r))

print("== 4")
W = C["w8"].sum(0)
M = ppmi(W)
acc = {m: run("ppmi->" + m, M, P[m], 20) for m in MODELS}
print("range", min(acc.values()), max(acc.values()))
run("ppmi->mamba 50 seeds", M, A)
run("ppmi->mamba mismatched", M, A, null="all")
run("ppmi->mamba mismatched in groups", M, A, null="group")
run("ppmi->mamba without the 120 columns", ppmi(W, True), A)
run("ppmi half1->half2", ppmi(C["w8"][0]), ppmi(C["w8"][1]))

print("== trivial features")
f = np.log(C["uni"].sum(0)[:120].astype(float))
L = np.array([len(w) for w in WORDS], float)
F = np.c_[f, L]
F = (F - F.mean(0)) / F.std(0)
letters = np.array([[w.count(chr(97 + k)) for k in range(26)] + [w[0] == chr(97 + k) for k in range(26)] for w in WORDS], float)
G = np.eye(10)[GROUP]
run("freq+length->qwen7", F, B)
run("letters->qwen7", letters, B)
run("group label->qwen7", G + 1e-6 * F[:, :1], B)
run("group+freq+length->qwen7", np.c_[2 * G, F], B)
run("group+freq+length+letters->qwen7", np.c_[2 * G, F, letters], B)
run("group+freq+length->mamba", np.c_[2 * G, F], A)

print("== 5")
i, j = WORDS.index("dog"), WORDS.index("cat")
u = C["uni"].sum(0).astype(float)
print("count", W[i, j], W[j, i], "halves", C["w8"][:, i, j], "over chance: row total", W[i, j] * u.sum() / (W[i].sum() * u[j]),
      "16 slots", W[i, j] * u.sum() / (16 * u[i] * u[j]))
print("last columns", u[-3:], "row sum / uni", W[i].sum() / u[i])
