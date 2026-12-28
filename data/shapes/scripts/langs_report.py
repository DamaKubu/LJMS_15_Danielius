"""python langs_report.py FOLDER OUT.md   Verdicts by the rule in PLAN.md, section 5, and the tables. Prose is written by hand elsewhere."""
import glob
import json
import os
import sys

import numpy as np

SHORT = {"Spanish": "es", "French": "fr", "German": "de", "Polish": "pl", "Russian": "ru", "Latvian": "lv", "Lithuanian": "lt", "Finnish": "fi", "Chinese": "zh", "Japanese": "ja", "Arabic": "ar"}
LANGS = list(SHORT)
KS = (0, 1, 2, 4, 8, 16, 32)
MARK = {"replicates": "**R**", "no map": "·", "not needed": "n", "fails": "F"}


def kind(m):
    n = m["model"]
    if "mamba" in n or "xlstm" in n:
        return "state space"
    if "zamba" in n or "falcon-h1" in n or "-h-" in n:
        return "mixed"
    return "transformer"


def verdict(c):
    gain = c["fitted1"] - c["fitted0"]
    if c["other1"] < 0.25:
        return "no map"
    if gain < 0.15:
        return "not needed" if c["fitted1"] >= 0.25 else "fails"
    good = c["fitted1"] >= 0.25 and c["span1"] - c["fitted0"] < gain / 3 and c["clean1"] - c["clean0"] >= 0.15
    return "replicates" if good else "fails"


def pc(v):
    return "-" if v is None else f"{100 * v:.0f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def rank_corr(a, b):
    a, b = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(a, b)[0, 1])


def main():
    models = [json.load(open(p)) for p in glob.glob(os.path.join(sys.argv[1], "*.json"))]
    order = {"transformer": 0, "state space": 1, "mixed": 2}
    models.sort(key=lambda m: (order[kind(m)], m["model"]))
    out = []
    lead = lambda m: [m["model"], kind(m)]
    head = ["model", "kind"] + [SHORT[n] for n in LANGS]

    def grid(title, cell, part="main"):
        out.extend([title, ""] + table(head, [lead(m) + [cell(m[part][n], n, m) if n in m[part] else "-" for n in LANGS] for m in models]))

    grid("### Main table: hit rate in %, before -> after one direction is forgotten", lambda c, n, m: f"{pc(c['fitted0'])}->{pc(c['fitted1'])} {MARK[verdict(c)]}")
    grid("### Nearest among the other language's 60 words only: before -> after", lambda c, n, m: f"{pc(c['other0'])}->{pc(c['other1'])}")
    grid("### Raw states, nothing subtracted: nearest of all / of the other language only", lambda c, n, m: f"{pc(c['raw'])}/{pc(c['raw_other'])}")
    grid("### Two directions forgotten: nearest of all / of the other language only", lambda c, n, m: f"{pc(c['fitted2'])}/{pc(c['other2'])}")
    grid("### Without pairs of near-identical spelling: before -> after", lambda c, n, m: f"{pc(c['clean0'])}->{pc(c['clean1'])}")
    grid("### Controls with one direction: random in span / random in whole space / W from wrong pairs", lambda c, n, m: f"{pc(c['span1'])}/{pc(c['whole1'])}/{pc(c['wrong1'])}")
    grid("### Simple versions: difference of the means as the one direction / mean of each language subtracted", lambda c, n, m: f"{pc(c['meandir'])}/{pc(c['means'])}")
    grid("### Transfer: W of English-Spanish / W of the ten other pairs, 1 direction / the same, 8 directions", lambda c, n, m: f"{pc(c['transfer']['spanish1'])}/{pc(c['transfer']['pool1'])}/{pc(c['transfer']['pool8'])}")
    grid("### |l|^2 / spread of the meaning part, and h(0) predicted from it -> measured", lambda c, n, m: f"{c['ratio']:.2f}; {pc(c['predicted'])}->{pc(c['fitted0'])}")
    grid("### Sentences in the language itself: before -> after (nearest of the other language only, before)", lambda c, n, m: f"{pc(c['fitted0'])}->{pc(c['fitted1'])} ({pc(c['other0'])})", "own")
    sp = models[0]["spelling"]
    out += ["### By letters alone (nearest of all / of the other language; near-identical pairs of 120)", ""] + table([SHORT[n] for n in LANGS], [[f"{pc(sp[n]['all'])}/{pc(sp[n]['other'])}; {sp[n]['near']}" for n in LANGS]])
    out += ["### Mean over the models: k directions forgotten", ""] + table(["language", "W"] + [f"k={k}" for k in KS], [[n, w] + [pc(np.mean([m["main"][n][f"{w}{k}"] for m in models])) for k in KS] for n in LANGS for w in ("fitted", "span")])
    rows = []
    for m in models:
        a = np.array(m["angles"])
        off = a[~np.eye(11, dtype=bool)]
        e = m["everybody"]
        rows.append(lead(m) + [f"{off.mean():.2f} ({off.min():.2f}-{off.max():.2f})", f"{np.mean(m['angle_between_halves']):.2f}"] + [pc(e[k]) for k in ("before", "random", "eleven", "means")])
    out += ["### One direction or one per pair? And all 12 languages at once (nearest of 719 words is the same word in any language)", ""] + table(["model", "kind", "cosine between first directions of different pairs, mean (range)", "same pair, other half of the words", "all: before", "11 random in span", "11 language directions forgotten", "own mean subtracted"], rows)
    rows = []
    for m in models:
        for n in ("Spanish", "Chinese", "Latvian"):
            d = m["depth"].get(n)
            if d:
                L = m["layers"]
                at = [min(L - 1, int(f * L)) for f in (0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 0.999)]
                rows.append([m["model"], SHORT[n]] + [f"{pc(d['all0'][i])}->{pc(d['all1'][i])}" for i in at])
    out += ["### Depth curve: before -> after one direction, at this share of the layers", ""] + table(["model", "language", "first", ".1", ".2", ".3", ".45", ".6", ".75", ".9", "last"], rows)
    cells = [(m, n, m["main"][n], verdict(m["main"][n])) for m in models for n in LANGS]
    mapped = [c for c in cells if c[3] != "no map"]
    say = lambda *a: out.append("- " + " ".join(str(z) for z in a))
    out.append("### Counts by the rule\n")
    say("cells", len(cells), {v: sum(c[3] == v for c in cells) for v in MARK})
    for g in order:
        some = [c for c in cells if kind(c[0]) == g]
        say(g, {v: sum(c[3] == v for c in some) for v in MARK})
    say("by language, replicates / shared map:", ", ".join(f"{SHORT[n]} {sum(c[1] == n and c[3] == 'replicates' for c in cells)}/{sum(c[1] == n for c in mapped)}" for n in LANGS))
    say("Spanish replicates in", sum(c[1] == "Spanish" and c[3] == "replicates" for c in cells), "of", len(models))
    say("cells with a shared map where the other-language-only hit rate before is within 5 points of after:", sum(c[2]["other1"] - c[2]["other0"] <= 0.05 for c in mapped), "of", len(mapped), "; mean", pc(np.mean([c[2]["other0"] for c in mapped])), "->", pc(np.mean([c[2]["other1"] for c in mapped])))
    say("mean over cells with a shared map: h(0)", pc(np.mean([c[2]["fitted0"] for c in mapped])), "h(1)", pc(np.mean([c[2]["fitted1"] for c in mapped])), "span", pc(np.mean([c[2]["span1"] for c in mapped])), "wrong", pc(np.mean([c[2]["wrong1"] for c in mapped])), "meandir", pc(np.mean([c[2]["meandir"] for c in mapped])), "means", pc(np.mean([c[2]["means"] for c in mapped])))
    say("difference one direction (principal) minus own means subtracted, points: mean", round(100 * np.mean([c[2]["fitted1"] - c[2]["means"] for c in mapped]), 1), "largest", round(100 * max(abs(c[2]["fitted1"] - c[2]["means"]) for c in mapped), 1))
    moved = [c for c in mapped if c[1] != "Spanish" and c[2]["fitted1"] - c[2]["fitted0"] >= 0.15]
    for label in ("spanish1", "pool1", "pool8"):
        shares = [(c[2]["transfer"][label] - c[2]["fitted0"]) / (c[2]["fitted1"] - c[2]["fitted0"]) for c in moved]
        say("transfer", label, "share of the own gain: median", round(float(np.median(shares)), 2), "; at least 80 % in", sum(s >= 0.8 for s in shares), "of", len(shares))
    for label, some in (("all cells", cells), ("cells with a shared map", mapped)):
        p, h, r = [np.array([c[2][k] for c in some]) for k in ("predicted", "fitted0", "ratio")]
        say(label + ": predicted h(0) against measured: mean error", round(100 * float(np.abs(p - h).mean()), 1), "points, correlation", round(float(np.corrcoef(p, h)[0, 1]), 2), "; rank correlation of |l|^2/spread with h(0)", round(rank_corr(r, h), 2), "; with the share h(0)/h(1)", round(rank_corr(r, np.array([c[2]["fitted0"] / max(c[2]["fitted1"], 1e-9) for c in some])), 2))
    say("within one model, over languages, rank correlation of the ratio with h(0)/h(1): median", round(float(np.median([rank_corr([c[2]["ratio"] for c in mapped if c[0] is m], [c[2]["fitted0"] / c[2]["fitted1"] for c in mapped if c[0] is m]) for m in models if sum(c[0] is m for c in mapped) >= 5])), 2))
    fails = [f"{c[0]['model']} {SHORT[c[1]]} {pc(c[2]['fitted0'])}->{pc(c[2]['fitted1'])} span {pc(c[2]['span1'])} clean {pc(c[2]['clean0'])}->{pc(c[2]['clean1'])}" for c in cells if c[3] in ("fails", "not needed")]
    say("fails and not needed:", "; ".join(fails) or "none")
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
