"""python langs_analyse.py FOLDER MODEL   All numbers of the language study for one model, from the stored states -> FOLDER/MODEL.json. Processor only."""
import json
import os
import sys
import time
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "4"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import geometry as G
import langs_words as LW

torch.set_num_threads(4)
H = 60
KS = G.KS
SHORT = (0, 1, 2, 4, 8)
NEAR = 0.5
EYE = 9 * np.eye(2 * H)
TRUE = np.r_[np.arange(H, 2 * H), np.arange(H)]


def plain(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if not unicodedata.combining(c))


def hits(k):
    """k: inner products of [60 English, 60 other]. For each of the 120: is the nearest of all others the translation; the same among the other language only"""
    c = G.cosines(k)
    everyone = (c - EYE).argmax(1) == TRUE
    cross = c[:H, H:]
    other = np.r_[cross.argmax(1) == np.arange(H), cross.argmax(0) == np.arange(H)]
    return everyone, other


def without(x, basis):
    return x - (x @ basis) @ basis.T


def principal(d, count):
    """orthonormal columns: principal directions of the rows of d, not centred"""
    return np.linalg.svd(d, full_matrices=False)[2][:count].T


class Tally:
    """hit per word pair (mean of both ways), averaged over the divisions in which the pair was left out"""

    def __init__(self):
        self.sum, self.n = {}, {}

    def add(self, name, test, hit):
        if name not in self.sum:
            self.sum[name], self.n[name] = np.zeros(120), np.zeros(120)
        self.sum[name][test] += (hit[:H] + hit[H:].astype(float)) / 2
        self.n[name][test] += 1

    def words(self, name):
        return self.sum[name] / np.maximum(self.n[name], 1e-9)

    def share(self, name, keep=None):
        keep = np.ones(120, bool) if keep is None else keep
        n = self.n[name][keep].sum()
        return float(self.sum[name][keep].sum() / n) if n else None


def split(E, X, s):
    fit, test = G.halves(s)
    m = np.r_[E[fit], X[fit]].mean(0)
    return fit, test, E - m, X - m


def spelling(lang):
    a, b = [plain(w) for w in LW.WORDS["English"]], [plain(w) for w in LW.WORDS[lang]]
    every = a + b
    d = np.array([[G.letters(p, q) for q in every] for p in every])
    noise = 1e-6 * np.random.default_rng(0).random(d.shape)
    t = Tally()
    for s in range(G.SPLITS):
        test = G.halves(s)[1]
        probe = np.r_[test, test + 120]
        c = -(d + noise)[np.ix_(probe, probe)]
        t.add("all", test, (c - EYE).argmax(1) == TRUE)
        t.add("other", test, np.r_[c[:H, H:].argmax(1) == np.arange(H), c[:H, H:].argmax(0) == np.arange(H)])
    near = np.diag(d[:120, 120:]) < NEAR
    return t.share("all"), t.share("other"), near


def curves(E, X, width, t):
    """the k curve and its controls, the same random numbers as in the first study"""
    z = np.r_[E, X]
    g = z @ z.T
    N = 120
    for s in range(G.SPLITS):
        fit, test = G.halves(s)
        rng = np.random.default_rng(200 + s)
        both, probe = np.r_[fit, fit + N], np.r_[test, test + N]
        k0 = G.centre(g, both, both)
        white = {}
        for m, other in (("fitted", fit + N), ("wrong", rng.permutation(fit) + N)):
            sign = np.zeros((2 * N, H))
            sign[fit, np.arange(H)] = 1
            sign[other, np.arange(H)] -= 1
            white[m] = sign @ G.directions(sign.T @ k0 @ sign, H)[1]
        w = G.directions(k0[np.ix_(both, both)], 119)[1]
        everything = np.zeros((2 * N, w.shape[1]))
        everything[both] = w
        for k in KS:
            left = dict(fitted=G.forget(k0, white["fitted"][:, :k]), wrong=G.forget(k0, white["wrong"][:, :k]))
            left["span"] = G.forget(k0, G.in_span(everything, k, rng)) if k else k0
            left["whole"] = G.random_whole(k0, k, width, rng)
            for m, v in left.items():
                a, o = hits(v[np.ix_(probe, probe)])
                t.add(f"{m}{k}", test, a)
                if m == "fitted":
                    t.add(f"other{k}", test, o)


def simple(E, X, t):
    """raw states; mean of each language off; one direction (difference of the means) off"""
    for s in range(G.SPLITS):
        fit, test, e, x = split(E, X, s)
        for name, a, b in (("raw", E, X), ("means", E - E[fit].mean(0), X - X[fit].mean(0))):
            z = np.r_[a[test], b[test]]
            every, other = hits(z @ z.T)
            t.add(name, test, every)
            t.add(name + "_other", test, other)
        d = e[fit].mean(0) - x[fit].mean(0)
        z = without(np.r_[e[test], x[test]], (d / np.linalg.norm(d))[:, None])
        t.add("meandir", test, hits(z @ z.T)[0])


def explanation(E, X, t):
    """x = m + l, y = m' - l. |l|^2 from the fitting words; meaning parts of the left-out words without the direction of l; from both a predicted hit rate at k = 0"""
    row = []
    for s in range(G.SPLITS):
        fit, test, e, x = split(E, X, s)
        l = (e[fit].mean(0) - x[fit].mean(0)) / 2
        size = float(l @ l)
        u = (l / np.linalg.norm(l))[:, None]
        z = np.r_[e[test], x[test]]
        a = without(z, u)
        spread = float((a ** 2).sum(1).mean())
        sign = np.r_[np.ones(H), -np.ones(H)]
        k = a @ a.T
        t.add("predicted", test, hits(k + size * np.outer(sign, sign))[0])
        same = np.r_[k[:H, :H][~np.eye(H, dtype=bool)], k[H:, H:][~np.eye(H, dtype=bool)]].mean()
        along = (z @ u)[:, 0]
        c = k - 1e9 * np.eye(2 * H)
        rival = np.r_[c[:H, :H].max(1), c[H:, H:].max(1)]
        margin = k[np.arange(2 * H), TRUE] - rival
        row.append([size, spread, size / spread, float(np.diag(k[:H, H:]).mean()) / spread, float(same) / spread, float(np.median(margin)) / (2 * size), float((margin > 2 * size).mean()),
                    float(np.r_[along[:H], -along[H:]].std() / np.sqrt(size))])
    names = ("l2", "spread", "ratio", "right_pair", "same_language", "median_margin_over_2l2", "share_margin_above_2l2", "wobble_along_l")
    return dict(zip(names, np.mean(row, 0).tolist()))


def fitted_directions(x, l, s, count=H):
    fit = G.halves(s)[0]
    return {name: principal(x[0, fit, l] - x[i, fit, l], count) for i, name in enumerate(LW.LANGS) if i}


def transfer(x, l):
    """W of English-Spanish, and W of all other languages together, used on each language; cosines between the first directions"""
    tallies = {name: Tally() for name in LW.OTHERS}
    angle = np.zeros((11, 11))
    halves_angle = np.zeros(11)
    for s in range(G.SPLITS):
        fit, test = G.halves(s)
        w = fitted_directions(x, l, s, 16)
        first = np.stack([w[name][:, 0] for name in LW.OTHERS])
        angle += np.abs(first @ first.T) / G.SPLITS
        for i, name in enumerate(LW.OTHERS):
            _, _, e, y = split(x[0, :, l], x[i + 1, :, l], s)
            z = np.r_[e[test], y[test]]
            other_half = principal(x[0, test, l] - x[i + 1, test, l], 1)[:, 0]
            halves_angle[i] += abs(float(other_half @ first[i])) / G.SPLITS
            rest = np.concatenate([x[0, fit, l] - x[j + 1, fit, l] for j, o in enumerate(LW.OTHERS) if o != name])
            pool = principal(rest, 16)
            for k in (1, 2, 4, 8, 16):
                for label, basis in (("spanish", w["Spanish"][:, :k]), ("pool", pool[:, :k])):
                    a = without(z, basis)
                    tallies[name].add(f"{label}{k}", test, hits(a @ a.T)[0])
    return tallies, angle, halves_angle


def everybody(x, l):
    """all 12 languages at once: is the nearest of the 719 other left-out words the same word in some language (chance 11/719)"""
    out = {}
    n = 12
    for s in range(G.SPLITS):
        fit, test = G.halves(s)
        z = x[:, :, l]
        z = z - z[:, fit].mean((0, 1))
        means = z[:, fit].mean(1)
        rng = np.random.default_rng(900 + s)
        flat = z[:, fit].reshape(-1, z.shape[-1])
        random = np.linalg.qr((rng.standard_normal((11, len(flat))) @ flat).T)[0]
        for name, y in (("before", z), ("means", z - means[:, None]), ("eleven", without(z, principal(means, 11))), ("random", without(z, random))):
            y = y[:, test].reshape(n * H, -1)
            y = y / np.linalg.norm(y, axis=1, keepdims=True)
            near = (y @ y.T - 9 * np.eye(n * H)).argmax(1)
            here = np.arange(n * H)
            out.setdefault(name, []).append(float((near % H == here % H).mean()))
            out.setdefault(name + "_same_language", []).append(float((near // H == here // H).mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def every_pair(x, l):
    """hit rate for each pair of languages, before / after the first direction of that pair"""
    out = np.zeros((2, 12, 12))
    for i in range(12):
        for j in range(i):
            for s in range(3):
                fit, test, a, b = split(x[i, :, l], x[j, :, l], s)
                z = np.r_[a[test], b[test]]
                y = without(z, principal(a[fit] - b[fit], 1))
                out[0, i, j] += hits(z @ z.T)[0].mean() / 3
                out[1, i, j] += hits(y @ y.T)[0].mean() / 3
    return out.tolist()


def bootstrap(a, b, keep):
    rng = np.random.default_rng(1)
    d = (a - b)[keep]
    m = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(z) for z in np.percentile(m, (2.5, 97.5))]


def pair(E, X, near):
    t = Tally()
    curves(E, X, E.shape[1], t)
    simple(E, X, t)
    why = explanation(E, X, t)
    clean = ~near
    out = {name: t.share(name) for name in t.sum}
    out.update(clean0=t.share("fitted0", clean), clean1=t.share("fitted1", clean), clean=int(clean.sum()), gain_range=bootstrap(t.words("fitted1"), t.words("fitted0"), np.ones(120, bool)), **why)
    return out


def layer(z, l):
    """states after layer l+1, [12, 120, d]"""
    return z["x"][:, :, l].double().numpy()


def depth_of_pair(states, i):
    rows = []
    for l in range(states.shape[2]):
        E, X = states[0, :, l].double().numpy(), states[i, :, l].double().numpy()
        t = Tally()
        for s in range(G.SPLITS):
            fit, test, e, y = split(E, X, s)
            w = principal(e[fit] - y[fit], max(SHORT))
            z = np.r_[e[test], y[test]]
            for k in SHORT:
                a = without(z, w[:, :k])
                every, other = hits(a @ a.T)
                t.add(f"all{k}", test, every)
                t.add(f"other{k}", test, other)
        rows.append({name: t.share(name) for name in t.sum})
    return {name: [r[name] for r in rows] for name in rows[0]}


def main():
    folder, model = sys.argv[1], sys.argv[2]
    start = time.time()
    z = torch.load(os.path.join(folder, model + ".main.pt"), weights_only=True)
    count, fixed = z["x"].shape[2], z["five"][2]
    x = layer(z, fixed)
    out = dict(model=model, group=z["group"], layers=count, width=z["x"].shape[3], fixed=fixed + 1, pieces={n: float(np.mean(p)) for n, p in zip(LW.LANGS, z["pieces"])}, main={}, own={}, spelling={}, depth={})
    nears = {}
    for i, name in enumerate(LW.OTHERS):
        a, b, nears[name] = spelling(name)
        out["spelling"][name] = dict(all=a, other=b, near=int(nears[name].sum()))
        out["main"][name] = pair(x[0], x[i + 1], nears[name])
    five = x[:, :, None]
    tallies, angle, stable = transfer(five, 0)
    for name in LW.OTHERS:
        out["main"][name]["transfer"] = {k: tallies[name].share(k) for k in tallies[name].sum}
    out["angles"], out["angle_between_halves"] = angle.tolist(), stable.tolist()
    out["everybody"], out["every_pair"] = everybody(five, 0), every_pair(five, 0)
    own_path = os.path.join(folder, model + ".own.pt")
    if os.path.exists(own_path):
        y = layer(torch.load(own_path, weights_only=True), fixed)
        for i, name in enumerate(LW.OTHERS):
            out["own"][name] = pair(y[0], y[i + 1], nears[name])
        out["everybody_own"] = everybody(y[:, :, None], 0)
    keep = os.path.join(folder, model + ".json")
    json.dump(out, open(keep, "w"))
    print(model, "fixed depth done", round(time.time() - start), "s", flush=True)
    for name in LW.OTHERS:
        i = LW.LANGS.index(name)
        out["depth"][name] = depth_of_pair(z["x"], i)
    json.dump(out, open(keep, "w"))
    print(model, "all done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
