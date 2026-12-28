"""measure.py STATES_DIR OUT_DIR MODEL ...   Own analysis. 200 divisions, 6 of the 12 words of each group to fit, 6 to test."""
import json
import os
import sys
import unicodedata

os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import numpy as np

import langs_words as LW

SPLITS, SEED, RANDOMS = 200, 90210, 3
MAIN_DEPTH = 2
LATIN = ("Spanish", "French", "German", "Polish", "Latvian", "Lithuanian", "Finnish")
ALIKE = 0.5
KEYS = ("raw", "svd", "meandiff", "random", "biggest")


def plain(word):
    return "".join(c for c in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(c)).replace("ß", "ss").replace("ł", "l").replace("œ", "oe")


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def lookalikes(lang):
    if lang not in LATIN:
        return np.zeros(120, bool)
    out = []
    for a, b in zip(LW.WORDS["English"], LW.WORDS[lang]):
        a, b = plain(a), plain(b)
        out.append(1 - edits(a, b) / max(len(a), len(b)) >= ALIKE)
    return np.array(out)


def divisions():
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(SPLITS):
        fit = np.zeros(120, bool)
        for g in range(10):
            fit[g * 12 + rng.permutation(12)[:6]] = True
        out.append(fit)
    return out


def forget(z, u):
    u = u / np.linalg.norm(u)
    return z - np.outer(z @ u, u)


def hits(z):
    """z: English test words, then the other language's, same order. For each word: is the nearest of all others, and of the other language only, its translation"""
    n = len(z) // 2
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    c = z @ z.T
    np.fill_diagonal(c, -9)
    partner = np.concatenate([np.arange(n) + n, np.arange(n)])
    everywhere = c.argmax(1) == partner
    other = np.concatenate([c[:n, n:].argmax(1) + n, c[n:, :n].argmax(1)]) == partner
    return everywhere, other


def cell(e, o, splits, alike, full):
    """per word hit sums; e, o: [120, d]"""
    both = np.concatenate([e, o]).astype(np.float64)
    both = both - both.mean(0)
    q, r = np.linalg.qr(both.T)
    small = r.T
    e, o = small[:120], small[120:]
    rng = np.random.default_rng(SEED + 1)
    names = [k + s for k in KEYS for s in ("", ":other")] + ["raw:new", "svd:new", "random:new"]
    total = {k: np.zeros(240) for k in names}
    seen = np.zeros(240)
    per_split = {"raw": [], "svd": [], "random": []}
    for fit in splits:
        test = np.flatnonzero(~fit)
        where = np.concatenate([test, test + 120])
        seen[where] += 1

        def prepare(fit):
            f = np.concatenate([e[fit], o[fit]])
            c = f.mean(0)
            return f - c, np.concatenate([e[test], o[test]]) - c, np.linalg.svd(e[fit] - o[fit], full_matrices=False)[2][0]

        def add(name, z, weight=1.0):
            a, b = hits(z)
            total[name][where] += a * weight
            total[name + ":other"][where] += b * weight
            return a.mean() * weight

        f, z, u = prepare(fit)
        per_split["raw"].append(add("raw", z))
        per_split["svd"].append(add("svd", forget(z, u)))
        part = 0
        for _ in range(RANDOMS):
            part += add("random", forget(z, rng.standard_normal(len(f)) @ f), 1 / RANDOMS)
        per_split["random"].append(part)
        if full:
            add("meandiff", forget(z, e[fit].mean(0) - o[fit].mean(0)))
            add("biggest", forget(z, np.linalg.svd(f, full_matrices=False)[2][0]))
        if alike.any():
            f, z, u = prepare(fit & ~alike)
            total["raw:new"][where] += hits(z)[0]
            total["svd:new"][where] += hits(forget(z, u))[0]
            total["random:new"][where] += hits(forget(z, rng.standard_normal(len(f)) @ f))[0]
    if not alike.any():
        for k in ("raw", "svd", "random"):
            total[k + ":new"] = total[k]
    return {k: v / seen for k, v in total.items()}, per_split


def main():
    states, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    splits = divisions()
    os.makedirs(out, exist_ok=True)
    for name in names:
        d = np.load(os.path.join(states, name + ".npz"))
        x = d["x"]
        result = dict(model=name, layers=int(d["layers"]), after=d["after"].tolist(), cells={}, checks={})
        words = {}
        for l, lang in enumerate(LW.LANGS[1:], 1):
            alike = lookalikes(lang)
            for s in range(2):
                for k in range(x.shape[1]):
                    main_cell = s == 0 and k == MAIN_DEPTH
                    if not main_cell and s == 1 and k != MAIN_DEPTH:
                        continue
                    h, per = cell(x[s, k, 0], x[s, k, l], splits, alike, main_cell)
                    keep = np.concatenate([~alike, ~alike])
                    row = {key: float(v[keep].mean() if key.endswith(":new") else v.mean()) for key, v in h.items()}
                    if main_cell:
                        row["alike"] = int(alike.sum())
                        row["split_sd"] = {q: float(np.std(v)) for q, v in per.items()}
                        row["splits"] = {q: np.round(v, 4).tolist() for q, v in per.items()}
                        result["cells"][lang] = row
                        for key in ("raw", "svd", "random", "raw:new", "svd:new", "random:new", "svd:other"):
                            words[f"{lang}|{key}"] = np.where(keep, h[key], np.nan) if key.endswith(":new") else h[key]
                    else:
                        result["checks"][f"{lang}|set{s}|depth{k}"] = row
        json.dump(result, open(os.path.join(out, name + ".json"), "w"))
        np.savez_compressed(os.path.join(out, name + ".words.npz"), **{k: v.astype(np.float32) for k, v in words.items()})
        c = result["cells"]
        print(name, " ".join(f"{q[:2]} {100 * r['raw']:.0f}->{100 * r['svd']:.0f}" for q, r in c.items()), flush=True)


if __name__ == "__main__":
    main()
