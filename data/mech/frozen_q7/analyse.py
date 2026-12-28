"""analyse.py KEY TAG [CHOICE_TAG]: all numbers of the study from the saved files. Writes runs/KEY/TAG_summary.json and prints it."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent.parent
ORDER = ["x", "x2", "t", "t2"]
BOOTS = 4000
rng = np.random.default_rng(7)


def interval(f, n):
    draws = [f(rng.integers(0, n, n)) for _ in range(BOOTS)]
    return [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]


def flip(d, times=20000):
    """two-sided sign-flip test of mean 0"""
    d = np.asarray(d, float)
    signs = rng.choice([-1, 1], (times, len(d)))
    return float((1 + (np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (times + 1))


def mcnemar(a, b):
    from math import comb
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    n = up + down
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, worst = {}, 0
    for k, name in enumerate(order):
        worst = max(worst, min(1, ps[name] * (len(ps) - k)))
        out[name] = worst
    return out


class Data:
    def __init__(self, key, tag):
        self.dir = HERE / "runs" / key
        self.main = np.load(self.dir / f"{tag}_main.npz")
        self.tag = tag
        self.n = len(self.main["ST|top"])

    def pick(self, name):
        return self.main[name + "|pick"]

    def D(self, a, b):
        p, q = self.pick(a), self.pick(b)
        return ((p[:, 0] - p[:, 1]) - (q[:, 0] - q[:, 1])) / 2

    def T(self, a, b):
        p, q = self.pick(a), self.pick(b)
        return ((p[:, 2] - p[:, 3]) - (q[:, 2] - q[:, 3])) / 2

    def share(self, name, label, part="top"):
        return self.main[f"{name}|{part}"] == ORDER.index(label)


def curve(d, kind, donor, label, part="rest"):
    layers = sorted(int(k.split("|")[2]) for k in d.main.files if k.startswith(f"{kind}|{donor}|") and k.endswith("|top"))
    return [float(d.share(f"{kind}|{donor}|{L}", label, part).mean()) for L in layers]


def first_layer(key):
    d = Data(key, "disc")
    c = curve(d, "alone", "S2Th", "x2")
    return next((L for L, v in enumerate(c) if v >= .8), int(np.argmax(c)))


def main(key, tag):
    d = Data(key, tag)
    choice = json.loads((d.dir / "choice.json").read_text())
    copy = [tuple(p) for p in choice["copy"]]
    out = dict(n=d.n, copy_heads=copy, k=len(copy))
    D1, D0 = d.D("ST", "S2T"), d.D("STh", "S2Th")
    out["D copying"], out["D hidden"] = float(D1.mean()), float(D0.mean())
    out["R"] = float(D1.mean() / D0.mean())
    out["R interval"] = interval(lambda i: D1[i].mean() / D0[i].mean(), d.n)
    out["D copying, share of items above 0"] = float((D1 > 0).mean())
    T1 = d.T("ST", "ST2")
    out["T copying"] = float(T1.mean())
    out["x best besides t, copying"] = float(d.share("ST", "x", "rest").mean())
    out["t best, copying"] = float(d.share("ST", "t").mean())
    out["x best, hidden"] = float(d.share("STh", "x").mean())
    ps = {"1 sum in the output": flip(D1)}
    parts = {}
    for how in ("both", "direct", "later"):
        e = d.D(f"ST_{how}", f"S2T_{how}")
        parts[how] = dict(D=float(e.mean()), D_interval=interval(lambda i: e[i].mean(), d.n), x=float(d.share(f"ST_{how}", "x").mean()), t=float(d.share(f"ST_{how}", "t").mean()), x_besides_t=float(d.share(f"ST_{how}", "x", "rest").mean()))
    out["copy heads out of"] = parts
    out["resample: x, t"] = [float(d.share("ST_resample", "x").mean()), float(d.share("ST_resample", "t").mean())]
    gain = parts["both"]["D"] - out["D copying"]
    out["share of gain in D through later parts"] = (parts["later"]["D"] - out["D copying"]) / gain if abs(gain) > 1e-6 else None
    out["right tool still repeated, heads out"] = [float(d.share("SX", "x").mean()), float(d.share("SX_cut", "x").mean())]

    L = first_layer(key)
    before = min(l for l, h in copy) - 1
    out["L*"], out["layer before first copy head"] = L, before
    curves = {}
    for kind, donors in (("alone", ("S2T", "S2Th", "ST2", "ST", "STh")), ("swap", ("S2T", "S2Th", "ST2"))):
        for donor in donors:
            curves[f"{kind} {donor} x2"] = curve(d, kind, donor, "x2")
            curves[f"{kind} {donor} x"] = curve(d, kind, donor, "x")
            curves[f"{kind} {donor} t"] = curve(d, kind, donor, "t", "top")
    out["curves"] = curves
    a, b, c = d.share(f"alone|S2T|{L}", "x2", "rest"), d.share(f"alone|ST2|{L}", "x2", "rest"), d.share(f"alone|S2Th|{L}", "x2", "rest")
    out["state at L*: copying donor, same-sum donor, hidden donor"] = [float(v.mean()) for v in (a, b, c)]
    out["state ratio"] = float(a.mean() / c.mean())
    out["state ratio interval"] = interval(lambda i: a[i].mean() / max(c[i].mean(), .01), d.n)
    signal = {}
    layers = len(curves["alone S2T x2"])
    signal["copying"] = [float(-d.D(f"alone|S2T|{l}", f"alone|ST|{l}").mean()) for l in range(layers)]
    signal["hidden"] = [float(-d.D(f"alone|S2Th|{l}", f"alone|STh|{l}").mean()) for l in range(layers)]
    out["sum signal in the state alone"] = signal
    ps["2 computed there"] = mcnemar(a, b)

    # direct shares
    direct = {}
    for name, (p, q, u, v) in {"sum, copying": ("ST", "S2T", 0, 1), "sum, hidden": ("STh", "S2Th", 0, 1), "tool, copying": ("ST", "ST2", 2, 3), "tool, hidden": ("STh", "ST2h", 2, 3)}.items():
        h = ((d.main[p + "|heads"][..., u] - d.main[p + "|heads"][..., v]) - (d.main[q + "|heads"][..., u] - d.main[q + "|heads"][..., v])) / 2
        m = ((d.main[p + "|mlps"][..., u] - d.main[p + "|mlps"][..., v]) - (d.main[q + "|mlps"][..., u] - d.main[q + "|mlps"][..., v])) / 2
        full = d.D(p, q).mean() if u == 0 else d.T(p, q).mean()
        hm = h.mean(0)
        best = sorted(((float(hm[l, k]), l, k) for l in range(hm.shape[0]) for k in range(hm.shape[1])), reverse=True)
        inside = sum(hm[l, k] for l, k in copy)
        direct[name] = dict(total=float(full), heads_by_layer=hm.sum(1).round(3).tolist(), mlps_by_layer=m.mean(0).round(3).tolist(), copy_heads=float(inside), top_heads=[(l, k, round(v, 3)) for v, l, k in best[:12]], low_heads=[(l, k, round(v, 3)) for v, l, k in best[-6:]], explained=float((h.sum((1, 2)) + m.sum(1)).mean()))
    out["direct shares"] = direct
    out["lens D by layer"] = {name: (((d.main[p + "|lens"][..., 0] - d.main[p + "|lens"][..., 1]) - (d.main[q + "|lens"][..., 0] - d.main[q + "|lens"][..., 1])) / 2).mean(0).round(3).tolist() for name, p, q in (("copying", "ST", "S2T"), ("hidden", "STh", "S2Th"))}

    if (d.dir / f"{tag}_sets.npz").exists():
        s = np.load(d.dir / f"{tag}_sets.npz")
        cut = d.share("ST_both", "x").astype(float)
        for kind in ("same", "active"):
            w = np.stack([s[f"{kind}|{k}|ST|top"] == 0 for k in range(200) if f"{kind}|{k}|ST|top" in s.files]).astype(float)
            t = np.stack([s[f"{kind}|{k}|ST|top"] == 2 for k in range(len(w))]).astype(float)
            out[f"{kind} random sets: x, highest x, t"] = [float(w.mean()), float(w.mean(1).max()), float(t.mean())]
            if kind == "same":
                gap = cut - w.mean(0)
                ps["3 true sum appears"] = flip(gap)
                out["test 3 difference"] = [float(gap.mean()), interval(lambda i: gap[i].mean(), d.n)]
        full = lambda name: ((s[name + "|ST|pick"][:, 2] - s[name + "|ST|pick"][:, 3]) - (s[name + "|ST2|pick"][:, 2] - s[name + "|ST2|pick"][:, 3])) / 2
        whole, none = full("full"), full("only|none|0")
        ks = sorted({int(k.split("|")[2]) for k in s.files if k.startswith("only|rank")})
        small = {}
        for kind in ("rank", "random"):
            small[kind] = {k: dict(faithful=float((full(f"only|{kind}|{k}").mean() - none.mean()) / (whole.mean() - none.mean())),
                                   left=float((full(f"without|{kind}|{k}").mean() - none.mean()) / (whole.mean() - none.mean())),
                                   only_t=float((s[f"only|{kind}|{k}|ST|top"] == 2).mean()), without_t=float((s[f"without|{kind}|{k}|ST|top"] == 2).mean()), without_x=float((s[f"without|{kind}|{k}|ST|top"] == 0).mean())) for k in ks}
        out["least set"], out["T whole, T none"] = small, [float(whole.mean()), float(none.mean())]

        w = np.load(d.dir / f"{tag}_own.npz")
        rows = {}
        for name in sorted({k.rsplit("|", 1)[0] for k in w.files}):
            top = w[name + "|top"]
            rows[name] = {label: float((top == i).mean()) for i, label in enumerate(ORDER)}
            for at in ("att_tool", "att_own"):
                if f"{name}|{at}" in w.files:
                    rows[name][at] = float(np.mean([w[f"{name}|{at}"][:, l, h] for l, h in copy]))
        out["own line"] = {k: v for k, v in rows.items() if "/random" not in k and ", random" not in k}
        for layout in ("own_last", "note_last", "own_first"):
            if f"{layout}|t2|t/heads out" in rows:
                out["own line"][f"{layout}|t2|t/20 random sets"] = {label: float(np.mean([rows[f"{layout}|t2|t/random {k}"][label] for k in range(200) if f"{layout}|t2|t/random {k}" in rows])) for label in ORDER}
                out["own line"][f"{layout}|patch own line, 5 random sets"] = {label: float(np.mean([rows[f"{layout}|patch own line, random {k}"][label] for k in range(5) if f"{layout}|patch own line, random {k}" in rows])) for label in ORDER}
        base = "own_last|t2|t"
        drop = np.mean([w[f"{base}/random {k}|top"] == 3 for k in range(200) if f"{base}/random {k}|top" in w.files], 0) - (w[f"{base}/heads out|top"] == 3)
        ps["4 same heads read the own line"] = flip(drop)
        out["test 4 fall"] = [float(drop.mean()), interval(lambda i: drop[i].mean(), d.n)]
        L_, H_ = map(np.array, zip(*copy))
        look = lambda name, at: w[f"{base}{name}|{at}"][:, L_, H_].mean(1)
        out["attention of copy heads, both lines"] = dict(own=float(look("", "att_own").mean()), tool=float(look("", "att_tool").mean()),
            tool_when_own_hidden=float(look("/own hidden", "att_tool").mean()), tool_rescaled=float((w[f"{base}|att_tool"][:, L_, H_] / (1 - w[f"{base}|att_own"][:, L_, H_])).mean()),
            own_when_tool_hidden=float(look("/tool hidden", "att_own").mean()), own_rescaled=float((w[f"{base}|att_own"][:, L_, H_] / (1 - w[f"{base}|att_tool"][:, L_, H_])).mean()),
            tool_alone_on_page=float(w["plain|None|t|att_tool"][:, L_, H_].mean()))
        out["side tasks"] = side(d.dir / f"{tag}_side.json")
    out["p"], out["p Holm"] = ps, holm(ps)
    if (d.dir / "sweeps.npz").exists():
        out["which heads"] = sweeps(d.dir, copy)
    (d.dir / f"{tag}_summary.json").write_text(json.dumps(out, indent=1))
    return out


def side(path):
    raw = json.loads(path.read_text())
    out = {}
    for task in sorted({k.split("|")[0] for k in raw}):
        for name in ("nothing", "copy heads"):
            out[f"{task}, {name}"] = float(np.mean(raw[f"{task}|{name}"]))
        for kind in ("same layers", "equally active"):
            values = [np.mean(v) for k, v in raw.items() if k.startswith(f"{task}|{kind}")]
            out[f"{task}, {kind}: mean, lowest, highest"] = [float(np.mean(values)), float(np.min(values)), float(np.max(values))]
    return out


def sweeps(folder, copy):
    s = np.load(folder / "sweeps.npz")
    effect = {name: s[name + "|heads"].mean(0) / s[name + "|start"].mean() for name in ("tool", "sum_hidden", "sum_copying", "own_line", "own_tool") if name + "|heads" in s.files}
    out = {}
    for name, e in effect.items():
        order = np.argsort(-e.reshape(-1))[:15]
        m = s[name + "|mlps"].mean(0) / s[name + "|start"].mean()
        out[name] = dict(heads=[(int(i // e.shape[1]), int(i % e.shape[1]), round(float(e.reshape(-1)[i]), 3)) for i in order], mlps=m.round(3).tolist())
    names = list(effect)
    k = len(copy)
    tops = {n: set(np.argsort(-effect[n].reshape(-1))[:k].tolist()) for n in names}
    out["shared among the first k"] = {f"{a} & {b}": len(tops[a] & tops[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    out["expected by chance"] = round(k * k / effect["tool"].size, 2)
    return out


if __name__ == "__main__":
    result = main(sys.argv[1], sys.argv[2])
    print(json.dumps({k: v for k, v in result.items() if k not in ("curves",)}, indent=1))
