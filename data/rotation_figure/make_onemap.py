"""onemap.json: 60 words not used for the rotation, Mamba and Qwen2.5 7B, true rotation in 60 dimensions seen along two of Qwen's axes."""
import json, os, sys, numpy as np
from scipy.linalg import orthogonal_procrustes, schur
H = os.path.dirname(os.path.abspath(__file__))
P = np.load(H + "/points_two_models.npz"); EN = [str(w) for w in P["words"]]
A0, B0 = P["falcon3-mamba-7b"].astype(float), P["qwen2.5-7b"].astype(float)
SHOW = ["dog", "cat", "bread", "cheese", "sun", "moon", "hammer", "knife", "doctor", "joy", "fear"]
def fit(f):
    def low(X):
        X = X - X[f].mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True); return X @ np.linalg.svd(X[f], full_matrices=False)[2].T
    a, b = low(A0), low(B0); R = orthogonal_procrustes(a[f], b[f])[0]; return a, b, R
def right(a, b, R, t):
    p = a[t] @ R; p /= np.linalg.norm(p, axis=1, keepdims=True); q = b[t] / np.linalg.norm(b[t], axis=1, keepdims=True); return np.argmax(p @ q.T, 1) == np.arange(len(t))
rng = np.random.default_rng(1); acc = []
for _ in range(200):
    s = rng.permutation(120); a, b, R = fit(s[:60]); acc.append(right(a, b, R, s[60:]).mean())
print("200 splits: mean %.3f, 5..95 %% %.2f..%.2f" % (np.mean(acc), *np.quantile(acc, [.05, .95])))
must = [EN.index(w) for w in SHOW if w in EN]; print([w for w in SHOW if w not in EN])
rest = np.array([i for i in range(120) if i not in must]); rest = np.random.default_rng(28).permutation(rest); t = np.array(must + list(rest[:60 - len(must)])); f = rest[60 - len(must):]
a, b, R = fit(f); ok = right(a, b, R, t); print("this split", ok.sum(), "of 60")
if np.linalg.det(R) < 0: a[:, -1] *= -1; R[-1] *= -1
T, Z = schur(R, output="real"); n = len(R); ang = []; i = 0
while i < n:
    if i + 1 < n and abs(T[i + 1, i]) > 1e-9: ang.append((i, i + 1, np.arctan2(T[i, i + 1], T[i, i]))); i += 2
    else: ang.append((i, None, 0 if T[i, i] > 0 else np.pi)); i += 1
flip = [q[0] for q in ang if q[1] is None and q[2]]; ang = [q for q in ang if not (q[1] is None and q[2])] + [(flip[k], flip[k + 1], np.pi) for k in range(0, len(flip) - 1, 2)]; assert len(flip) % 2 == 0
def turn(s):
    M = np.eye(n)
    for i, j, w in ang:
        if j is not None: M[i, i] = M[j, j] = np.cos(s * w); M[i, j] = np.sin(s * w); M[j, i] = -np.sin(s * w)
    return Z @ M @ Z.T
assert np.allclose(turn(1), R, atol=1e-6)
frames = [(a[t] @ turn(s))[:, :2] for s in np.linspace(0, 1, 41)]
sh = lambda X: float((X[t][:, :2] ** 2).sum() / (X[t] ** 2).sum())
json.dump(dict(words=[EN[i] for i in t], group=[int(i // 12) for i in t], show=[EN[i] for i in must], frames=[np.round(x, 3).tolist() for x in frames], q=np.round(b[t][:, :2], 3).tolist(), share=round(sh(b), 2), here=int(ok.sum()), mean=round(float(np.mean(acc)), 3)), open(H + "/" + (sys.argv[1] if len(sys.argv) > 1 else "onemap.json"), "w"), separators=(",", ":"))
print("share of the squared length in the picture", sh(b)); print(np.abs(b[t][:, :2]).max(0), np.abs(np.array(frames)).max((0, 1)))
for k, i in enumerate(must): print(EN[i], np.round(frames[-1][k], 2), np.round(b[i][:2], 2))
