"""python3 claim_check.py   Recomputes the numbers of claim.tex from saved results and prints them with their source. Reads only."""
import glob
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np

from figure_calculator import falcon_counts, tool_run, true_counts

HERE = os.path.dirname(os.path.abspath(__file__))
DEEP = os.path.join(HERE, "..")
OUTSIDERS = ["llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b", "falcon3-mamba-7b", "xlstm-7b", "zamba2-7b", "falcon-h1-7b", "granite4-h-micro", "granite4-micro"]
GEMMA = "gemma3-4b"
ROTATION_SPLITS = 10


def load(*parts):
    with open(os.path.join(DEEP, *parts), encoding="utf-8") as f:
        return json.load(f)


def say(value, what, source):
    print(f"| {value} | {what} | {source} |")


def rank(v):
    return np.argsort(np.argsort(v)).astype(float)


def family(name):
    for key in ("qwen", "gemma", "llama"):
        if key in name:
            return key
    return name


def table(x, drop):
    x = x.astype(float)
    x = x - x.mean(0)
    x = np.delete(x, np.argsort(-x.var(0))[:drop], 1)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def frame(a, fit):
    centred = unit(a - a[fit].mean(0))
    axes = np.linalg.svd(centred[fit], full_matrices=False)[2]
    return centred @ axes.T


def same_word(a, b, fit, test):
    a2, b2 = frame(a, fit), frame(b, fit)
    u, _, v = np.linalg.svd(a2[fit].T @ b2[fit])
    cosines = unit((a2 @ (u @ v))[test]) @ unit(b2[test]).T
    return float((cosines.argmax(1) == np.arange(len(test))).mean())


def language():
    src = "second_reader/lang_q1.5B.json (500 divisions)"
    d = load("second_reader", "lang_q1.5B.json")
    m = d["main"]
    say("%.1f" % (100 * m["none.all"][0]), "Qwen2.5 1.5B Spanish, layer 13: nearest of all, nothing removed", src)
    say("%.1f" % (100 * m["pc1.all"][0]), "same, language direction removed", src)
    say("%.1f" % (100 * m["none.other"][0]), "same, Spanish candidates only, nothing removed", src)
    say("%.1f" % (100 * m["pc1.other"][0]), "same, Spanish candidates only, direction removed", src)
    say(str({k: v[0] for k, v in m.items() if k.startswith("rand")}), "random direction", src)
    layers = d["layers"]
    index = sorted(int(k) for k in layers)
    other = [layers[str(i)]["none.other"][0] for i in index]
    plain = [layers[str(i)]["none.all"][0] for i in index]
    after = [layers[str(i)]["pc1.all"][0] for i in index]
    say(str([i for i in index if other[i] >= 0.8]), "layers where Spanish-only rate is at least 80 %", src + ", key layers")
    say("layer %d: %.1f" % (int(np.argmax(plain)), 100 * max(plain)), "best layer of the plain test", src)
    say("%.1f at layer 19, %.1f at layer 13" % (100 * plain[19], 100 * plain[13]), "plain test later", src)
    say("%.1f to %.1f" % (100 * min(after[5:23]), 100 * max(after[5:23])), "after removal, layers 5 to 22", src)
    say("%.1f, %.1f, %.1f" % (100 * other[0], 100 * other[1], 100 * other[2]), "Spanish-only rate at layers 0, 1, 2", src)
    say("%.1f / %.1f" % (100 * other[28], 100 * plain[28]), "Spanish-only / plain at layer 28", src)
    cells = []
    for path in sorted(glob.glob(os.path.join(DEEP, "shapes", "runs", "langs", "*.json"))):
        name = os.path.basename(path)[:-5]
        if "0.5b" in name:
            continue
        with open(path, encoding="utf-8") as f:
            main = json.load(f)["main"]
        for lang, cell in main.items():
            cells.append((name, lang, cell))
    src = "shapes/runs/langs/*.json (6 divisions per cell, Qwen2.5 0.5B left out)"
    shared = [c for c in cells if c[2]["other1"] >= 0.25]
    say(f"{len(cells)} cells, {len(shared)} with shared map", "cells", src)
    for key, what in (("fitted0", "nearest of all, nothing removed"), ("fitted1", "nearest of all, one direction removed"), ("whole1", "random direction removed"),
                      ("other0", "other language only, nothing removed"), ("other1", "other language only, direction removed")):
        say("%.1f (132) / %.1f (154)" % (100 * np.mean([c[2][key] for c in shared]), 100 * np.mean([c[2][key] for c in cells])), "mean over cells: " + what, src)
    x = np.array([c[2]["other0"] for c in cells])
    y = np.array([c[2]["fitted1"] for c in cells])
    say("%.3f" % np.corrcoef(rank(x), rank(y))[0, 1], "rank correlation over 154 cells: other-only before against nearest-of-all after", src + ", computed for claim.tex")
    above = [(c[0], c[1]) for c in cells if c[2]["fitted1"] > c[2]["other0"]]
    say(str(len(above)) + " cells: " + str(sorted(set(a[0] for a in above))), "cells above the diagonal (after > other-only before)", src)
    say(str(sum(1 for a in above if a[0] == GEMMA)), "of them Gemma 3 4B", src)
    say("%.3f max excess outside Gemma" % max(c[2]["fitted1"] - c[2]["other0"] for c in cells if c[0] != GEMMA), "largest excess over the diagonal, other models", src)
    for name, lang in (("llama3.1-8b", "Lithuanian"), ("qwen2.5-0.5b", "Lithuanian"), ("qwen2.5-0.5b", "Spanish")):
        cell = load("shapes", "runs", "langs", name + ".json")["main"][lang]
        say(str({k: round(100 * cell[k], 1) for k in ("fitted0", "fitted1", "whole1", "other0", "other1")}), f"{name} {lang}", "shapes/runs/langs/" + name + ".json")
    lt = [max(c[2]["fitted1"] for c in cells if c[1] == "Lithuanian"), min(c[2]["other0"] for c in cells if c[1] == "Lithuanian"), max(c[2]["other0"] for c in cells if c[1] == "Lithuanian")]
    say("max after %.1f; other-only before %.1f to %.1f" % tuple(100 * v for v in lt), "Lithuanian over 14 models", src)
    for name in ("qwen2.5-0.5B", "qwen2.5-1.5b", "qwen2.5-7b", "llama3.1-8b", "gemma3-4b"):
        d = load("why_lt", name + ".json")
        cell = d["map"]["Lithuanian|last|0.45"]
        say("translates %.1f; other-only after %.1f; nearest of all after %.1f" % (100 * d["translate"]["Lithuanian>English"]["right"], 100 * cell["svd:other"], 100 * cell["svd"]),
            name + " Lithuanian", "why_lt/" + name + ".json (one program)")
    context = load("why_lt", "llama3.1-8b.context.json")["map"]
    say(str({k: round(100 * context[f"Lithuanian|{k}|0.45"]["svd"], 1) for k in ("English", "named", "own", "wrong name")}), "Llama 3.1 8B Lithuanian by sentence start", "why_lt/llama3.1-8b.context.json")
    n = load("notation", "result.json")["Qwen1.5B|number word / digits"]
    say(str(n), "number words and digits, Qwen2.5 1.5B", "notation/result.json")


def shared_map():
    judge = load("one_map", "judge.json")
    old = np.load(os.path.join(DEEP, "one_map", "points.npz"))
    iu = np.triu_indices(120, 1)
    outside = {o: table(old[o], 0)[iu] for o in OUTSIDERS}
    outside_drop = {o: table(old[o], 5)[iu] for o in OUTSIDERS}
    moves = []
    for key in load("one_map", "converge.json"):
        z = np.load(os.path.join(DEEP, "one_map", "conv_" + key.replace("|", "_") + ".npz"))["0.45"]
        others = [o for o in OUTSIDERS if family(o) != family(key)]
        plain = np.mean([np.corrcoef(rank(table(z, 0)[iu]), rank(outside[o]))[0, 1] for o in others])
        drop = np.mean([np.corrcoef(rank(table(z, 5)[iu]), rank(outside_drop[o]))[0, 1] for o in others])
        v = z.astype(float).var(0)
        say("%.3f -> %.3f (saved: %.3f -> %.3f); largest coordinate holds %.2f of variance" % (plain, drop, judge["plain/" + key][2][0], judge["drop/" + key][2][0], v.max() / v.sum()),
            "agreement at depth 0.45, all coordinates -> five largest removed: " + key, "recomputed from one_map/conv_*.npz and points.npz; saved in one_map/judge.json")
        if "gemma" not in key and "|" not in key:
            moves.append(abs(drop - plain))
    say("%.3f" % max(moves), "largest change among the seven other trained models", "same")
    pythia = load("one_map", "judge_pythia.json")
    early = [pythia[f"{size}@{step}"][i] for size in ("pythia-70m", "pythia-410m", "pythia-1.4b") for step in (0, 64) for i in (0, 2)]
    say("%.3f to %.3f" % (min(early), max(early)), "Pythia steps 0 and 64, with and without five largest coordinates", "one_map/judge_pythia.json (one training run per size)")
    late = [pythia[f"{size}@143000"][0] for size in ("pythia-70m", "pythia-410m", "pythia-1.4b")]
    say(str(np.round(late, 3)), "Pythia step 143000", "one_map/judge_pythia.json")
    names = [k for k in old.files if "|" not in k]
    states = {n: old[n].astype(np.float64) for n in names}
    variance = states[GEMMA].var(0)
    top = int(variance.argmax())
    say("coordinate %d, %.3f" % (top, variance[top] / variance.sum()), "Gemma 3 4B: share of variance of the largest coordinate", "one_map/points.npz")
    without = np.delete(states[GEMMA], top, axis=1)
    rng = np.random.default_rng(28)
    splits = [rng.permutation(120) for _ in range(ROTATION_SPLITS)]

    def pair(a, b):
        return 100 * np.mean([same_word(a, b, s[:60], s[60:]) for s in splits])

    others = [n for n in names if n != GEMMA]
    rows = {"13 other models among themselves": [pair(states[a], states[b]) for a in others for b in others if a != b],
            "pairs with Gemma": [pair(states[GEMMA], states[b]) for b in others] + [pair(states[b], states[GEMMA]) for b in others],
            "pairs with Gemma, largest coordinate removed": [pair(without, states[b]) for b in others] + [pair(states[b], without) for b in others]}
    for key, values in rows.items():
        say("%.1f to %.1f, mean %.1f (%d ordered pairs)" % (min(values), max(values), np.mean(values), len(values)), "rotation test: " + key,
            "recomputed from one_map/points.npz, 10 divisions; one_map/RESULTS.md and recheck.md give 88-100, 28-53, 88-100")


def calculator():
    seven = tool_run("q7")
    counts = true_counts(seven)
    code = {k: v["code"] for k, v in seven["settings"].items()}
    items = load("drill", "which_layers", "runs", "q7_items.json")["counts"]
    say(str(items), "sums made, known, copied, used", "drill/which_layers/runs/q7_items.json")
    say("%d of 150 copy with nothing blocked" % code["none"].count("copy"), "selected items", "drill/which_layers/runs/q7_tool.json")
    say("%d of 150, best start layer %d" % (max(counts), counts.index(max(counts))), "correct sum when the tool's number is blocked in four layers", "drill/which_layers/runs/q7_tool.json")
    say(str(max(counts[:13])), "most correct sums for any four layers ending before layer 16", "same")
    say("%d and %d" % (max(falcon_counts()), max(true_counts(tool_run("q15")))), "best four layers in Falcon3 7B and Qwen2.5 1.5B", "drill/which_layers logs and runs/q15_tool.json")
    for name in ("q7", "granite"):
        d = np.load(os.path.join(DEEP, "mech", "runs", name, "test_main.npz"))
        sets = np.load(os.path.join(DEEP, "mech", "runs", name, "test_sets.npz"))
        random = np.mean([(sets[f"same|{j}|ST|top"] == 0).mean() for j in range(20)])
        say("n %d; tool's digit on top %.1f; correct digit best of the rest %.1f; heads replaced: correct written %.1f, tool's %.1f; random head sets %.2f" % (
            len(d["id|"]), 100 * (d["ST|top"] == 2).mean(), 100 * (d["ST|rest"] == 0).mean(), 100 * (d["ST_both|top"] == 0).mean(), 100 * (d["ST_both|top"] == 2).mean(), 100 * random),
            "held-out chats, " + name, f"mech/runs/{name}/test_main.npz, test_sets.npz; mech/RESULTS.md")


print("| value | what | source |\n|---|---|---|")
language()
shared_map()
calculator()
