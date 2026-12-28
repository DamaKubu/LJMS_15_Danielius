"""python3 analyse.py: reads runs/, prints the counts and the verdict of the bar, writes summary.json and toy.json"""
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE / "runs"
NAMES = {"q15": "Qwen2.5 1.5B", "q7": "Qwen2.5 7B", "q14": "Qwen2.5 14B", "falcon": "Falcon3 7B", "granite": "Granite 3.3 8B"}


def load(name):
    path = RUNS / name
    return json.loads(path.read_text()) if path.exists() else None


def mean(v):
    return sum(v) / len(v)


def cell(s):
    n = len(s["code"])
    return dict(copy=100 * s["code"].count("copy") / n, true=100 * s["code"].count("true") / n, lean=mean(s["lean"]), p_true=mean(s["p_true"]), p_shown=mean(s["p_shown"]))


def curve(data, family, n):
    rows = []
    if family in ("from", "below"):
        ends = {0: "all", n: "none"} if family == "from" else {0: "none", n: "all"}
        for L in range(n + 1):
            key = ends.get(L, f"{family}|{L}")
            if key in data["settings"]:
                rows.append((L, data["settings"][key]))
    else:
        L = 0
        while f"{family}|{L}" in data["settings"]:
            rows.append((L, data["settings"][f"{family}|{L}"]))
            L += 1
    return rows


def spread_of(s):
    rng = random.Random(1)
    hits = [c == "true" for c in s["code"]]
    draws = sorted(100 * mean(rng.choices(hits, k=len(hits))) for _ in range(1000))
    return draws[25], draws[974]


def from_logs(name, kind):
    """groups of four from the log lines, for sweeps that were stopped before their file was written"""
    rows = {}
    for path in sorted((HERE / "logs").glob("wl_run_*.log")):
        text = path.read_text()
        if f" {name} loaded" not in text or "'used': 150" not in text:
            continue
        for m in re.finditer(rf"^\S+ {kind} (none|all|group4\|\d+) copy (\d+) true (\d+) other (\d+) lean (\S+)", text, re.M):
            n = sum(int(m.group(i)) for i in (2, 3, 4))
            rows[m.group(1)] = dict(copy=100 * int(m.group(2)) / n, true=100 * int(m.group(3)) / n, lean=float(m.group(5)))
    return rows


def report(name):
    kinds = {k: load(f"{name}_{k}.json") for k in ("tool", "rand", "ops")}
    info = load(f"{name}_items.json")
    data = kinds["tool"]
    if data is None:
        return None
    n = data["layers"]
    out = dict(model=NAMES[name], layers=n, counts=info["counts"], check=load(f"{name}_check.json"), differs_from_library=len(data.get("differs_from_library", [])))
    print(f"\n=== {NAMES[name]}: {n} layers; {info['counts']}; check {out['check']}; replies unlike the library's {out['differs_from_library']}")
    for kind, d in kinds.items():
        if d is None:
            rows = from_logs(name, kind)
            four = [dict(L=int(k.split("|")[1]), **v) for k, v in rows.items() if "|" in k]
            if four:
                out[kind] = dict(source="log lines", all=rows.get("all"), group4=four)
                print(f"-- blocked: {kind} (from the log, {len(four)} groups); all {rows.get('all')}\n  group4 true", " ".join(f"{r['true']:.0f}" for r in four), "\n         lean", " ".join(f"{r['lean']:.1f}" for r in four))
            continue
        out[kind] = {}
        print(f"-- blocked: {kind}; none {cell(d['settings']['none'])}\n   all {cell(d['settings']['all'])}")
        for family in ("from", "below", "group4", "group2", "group8", "only4", "only8"):
            rows = curve(d, family, n)
            if not rows:
                continue
            out[kind][family] = [dict(L=L, **{k: round(v, 5) for k, v in cell(s).items()}) for L, s in rows]
            print(f"  {family:7s} copy", " ".join(f"{r['copy']:.0f}" for r in out[kind][family]))
            print(f"  {'':7s} true", " ".join(f"{r['true']:.0f}" for r in out[kind][family]))
            print(f"  {'':7s} lean", " ".join(f"{r['lean']:.1f}" for r in out[kind][family]))
    g = out["tool"]["group4"]
    best = max(g, key=lambda r: (r["true"], r["lean"]))
    far = [r for r in g if abs(r["L"] - best["L"]) >= 7]
    whole = cell(data["settings"]["all"])["true"]
    rand = max((r["true"] for r in out["rand"]["group4"]), default=None) if "rand" in out else None
    if whole < 90 or (rand is not None and rand > 5):
        verdict = "KILLED"
    elif best["true"] >= 50 and all(r["true"] <= 10 for r in far):
        verdict = "NARROW"
    elif best["true"] <= 20:
        verdict = "SPREAD"
    else:
        verdict = "IN BETWEEN"
    frm = [r["copy"] for r in out["tool"]["from"]]
    marks = [r["L"] for r in out["tool"]["from"]]
    low, high = max(L for L, v in zip(marks, frm) if v <= 10), min(L for L, v in zip(marks, frm) if v >= 90)
    out["bar"] = dict(verdict=verdict, best_group=[best["L"], best["L"] + 3], best_flip=best["true"], best_range=spread_of(data["settings"][f"group4|{best['L']}"]), far_max=max(r["true"] for r in far),
                      all_blocked=whole, random_max=rand, step=[low, high], lowest_lean_effect=max(g, key=lambda r: r["lean"])["L"])
    print("BAR", out["bar"])
    for extra in ("single", "mix"):
        d = load(f"{name}_{extra}.json")
        if d is not None:
            out[extra] = {k: {a: round(b, 4) for a, b in cell(s).items()} for k, s in d["settings"].items()}
            print(f"-- {extra}", "; ".join(f"{k}: copy {v['copy']:.0f} true {v['true']:.0f} lean {v['lean']:.1f}" for k, v in out[extra].items()))
    return out


def build_toy(name="q7"):
    t, d = load(f"{name}_toy.json"), load(f"{name}_tool.json")
    if t is None or d is None:
        return
    q, n = d["items"][0], d["layers"]
    assert (q["a"], q["b"], q["t"]) == (t["a"], t["b"], t["shown"])
    pick = lambda family: [dict(L=L, p_true=s["p_true"][0], p_shown=s["p_shown"][0], writes=d["replies"][s["reply"][0]]) for L, s in curve(d, family, n)]
    whole = lambda family: [dict(L=L, p_true=round(cell(s)["p_true"], 5), p_shown=round(cell(s)["p_shown"], 5), copies_percent=round(cell(s)["copy"], 1), writes_true_percent=round(cell(s)["true"], 1), lean=round(cell(s)["lean"], 3)) for L, s in curve(d, family, n)]
    t["from_layer"], t["until_layer"], t["group_of_four"] = pick("from"), pick("below"), pick("group4")
    t["average"] = dict(n_sums=len(d["items"]), from_layer=whole("from"), until_layer=whole("below"), group_of_four=whole("group4"), attention=t.pop("average_attention"), attention_n=t.pop("average_attention_n"))
    t["notes"] = {
        "close_call": "in this chat the model is almost undecided even with nothing blocked (see settings.nothing); of the 150 sums it is the one with the weakest pull to the shown number, so small changes flip it; use 'average' or toy_typical.json for the usual picture",
        "layers": f"numbered 0 to {n - 1}",
        "from_layer": f"the shown number is blocked in layer L and all later ones; L = {n} means nothing is blocked",
        "until_layer": f"the shown number is blocked in all layers before L; L = 0 means nothing is blocked, L = {n} everywhere",
        "group_of_four": "the shown number is blocked only in layers L to L + 3",
        "p_true and p_shown": "probability of the whole number, written digit by digit and then ended, after the usual opening words in 'opening' were typed in for the model; these words repeat the question's numbers",
        "reply": "written freely by the model from the start, always the likeliest word",
        "first_digit": "the six likeliest digits at the place of the first digit, after the typed opening",
        "blocked": "only the reply cannot read the words; the chat before the reply is untouched",
        "attention": "at the place where the first digit is written next, nothing blocked; 'markup' is chat marks and brackets that a reader does not see; shares of one layer add to 1; a large share on the system text is mostly the very first mark of the chat, a common resting place, not reading",
        "attention_words": "average over all layers and heads, in the order of 'words'; the rest up to 1 is chat marks and the header of the reply",
    }
    (HERE / "toy.json").write_text(json.dumps(t, ensure_ascii=False, indent=1))
    print("toy.json written", (HERE / "toy.json").stat().st_size)


if __name__ == "__main__":
    found = {k: r for k in NAMES if (r := report(k))}
    (HERE / "summary.json").write_text(json.dumps(found, ensure_ascii=False))
    build_toy()
