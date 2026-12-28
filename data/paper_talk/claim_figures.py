"""python3 claim_figures.py   Draws fig_claim_language.pdf, fig_claim_language_one.pdf (one panel, used in claim.tex) and fig_claim_map.pdf from saved results (second_reader, shapes/runs/langs, one_map)."""
import glob
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DEEP = os.path.join(HERE, "..")
INK, SOFT, FAINT, BLUE, ORANGE = "#191919", "#666666", "#b9b9b9", "#257de0", "#f47230"
FIXED_LAYER = 13
DEPTH_INDEX = 2
TRAINED = [("qwen2.5-0.5b", "Qwen2.5 0.5B"), ("qwen2.5-1.5b", "Qwen2.5 1.5B"), ("qwen2.5-3b", "Qwen2.5 3B"), ("qwen2.5-7b", "Qwen2.5 7B"),
           ("qwen2.5-14b", "Qwen2.5 14B"), ("qwen3-8b", "Qwen3 8B"), ("llama3.1-8b", "Llama 3.1 8B"), ("gemma3-4b", "Gemma 3 4B"), ("gemma3-12b", "Gemma 3 12B")]
UNTRAINED = [("qwen2.5-0.5b|untrained", "Qwen2.5 0.5B"), ("qwen2.5-1.5b|untrained", "Qwen2.5 1.5B"), ("qwen2.5-3b|untrained", "Qwen2.5 3B"),
             ("qwen2.5-7b|untrained", "Qwen2.5 7B"), ("gemma3-4b|untrained", "Gemma 3 4B")]
PYTHIA = [("pythia-70m", "70M", FAINT), ("pythia-410m", "410M", SOFT), ("pythia-1.4b", "1.4B", INK)]
STEPS = [0, 64, 512, 1000, 3000, 10000, 40000, 143000]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "text.color": INK, "axes.edgecolor": FAINT,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def load(*parts):
    with open(os.path.join(DEEP, *parts), encoding="utf-8") as f:
        return json.load(f)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def language():
    layers = load("second_reader", "lang_q1.5B.json")["layers"]
    index = sorted(int(k) for k in layers)
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.6, 1.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.34})
    lines = [("none.other", INK, "Spanish words only"), ("pc1.all", BLUE, "language removed"),
             ("none.all", ORANGE, "nothing removed")]
    places = {"none.other": (6.0, 97), "pc1.all": (8.5, 69), "none.all": (13.8, 47)}
    for key, colour, label in lines:
        left.plot(index, [100 * layers[str(i)][key][0] for i in index], color=colour, linewidth=1.3)
        left.text(places[key][0], places[key][1], label, color=colour, fontsize=7.5, ha="left", va="center")
    left.axvline(FIXED_LAYER, color=FAINT, linewidth=0.8, linestyle="--")
    left.set_xlabel("layer after which the state is read")
    left.set_ylabel("nearest word is the translation, %")
    left.set_ylim(0, 108)
    left.set_yticks([0, 20, 40, 60, 80, 100])
    left.set_xlim(0, 28)
    left.set_title("(a) one model, every layer", fontsize=8.5, loc="left", color=INK)
    clean(left)
    groups = {"other": [], "gemma": [], "baltic": []}
    for path in sorted(glob.glob(os.path.join(DEEP, "shapes", "runs", "langs", "*.json"))):
        name = os.path.basename(path)[:-5]
        if "0.5b" in name:
            continue
        with open(path, encoding="utf-8") as f:
            main = json.load(f)["main"]
        for lang, cell in main.items():
            point = (100 * cell["other0"], 100 * cell["fitted1"])
            if name == "gemma3-4b":
                groups["gemma"].append(point)
            elif lang in ("Lithuanian", "Latvian"):
                groups["baltic"].append(point)
            else:
                groups["other"].append(point)
    right.plot([0, 100], [0, 100], color=FAINT, linewidth=0.8)
    style = [("other", SOFT, "other pairs"), ("baltic", BLUE, "Lithuanian, Latvian"), ("gemma", ORANGE, "Gemma 3 4B")]
    for key, colour, label in style:
        xs = [p[0] for p in groups[key]]
        ys = [p[1] for p in groups[key]]
        right.scatter(xs, ys, s=6, color=colour, alpha=0.7, linewidths=0, label=label)
    right.set_xlabel("other language only, nothing removed, %")
    right.set_ylabel("all words, language removed, %")
    right.set_xlim(0, 102)
    right.set_ylim(0, 102)
    right.set_aspect("equal")
    right.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2, borderaxespad=0.1)
    right.set_title("(b) 14 models, 11 languages", fontsize=8.5, loc="left", color=INK)
    clean(right)
    fig.savefig(os.path.join(HERE, "fig_claim_language.pdf"), bbox_inches="tight", pad_inches=0.02)


def language_one():
    layers = load("second_reader", "lang_q1.5B.json")["layers"]
    index = sorted(int(k) for k in layers)
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    lines = [("none.other", INK, "Spanish words only, nothing forgotten", (5.2, 98)), ("pc1.all", BLUE, "all words, language forgotten", (6.5, 69)),
             ("none.all", ORANGE, "all words,\nnothing forgotten", (14.2, 50))]
    for key, colour, label, place in lines:
        ax.plot(index, [100 * layers[str(i)][key][0] for i in index], color=colour, linewidth=1.5)
        ax.text(place[0], place[1], label, color=colour, fontsize=8.5, ha="left", va="center", linespacing=1.0)
    ax.axvline(FIXED_LAYER, color=FAINT, linewidth=0.8, linestyle="--")
    ax.set_xlabel("layer after which the state is read")
    ax.set_ylabel("translation is nearest, %")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(0, 28)
    clean(ax)
    fig.savefig(os.path.join(HERE, "fig_claim_language_one.pdf"), bbox_inches="tight", pad_inches=0.02)


def shared_map():
    judge = load("one_map", "judge.json")
    pythia = load("one_map", "judge_pythia.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.6, 1.72), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.34})
    rows = TRAINED + UNTRAINED
    for i, (key, label) in enumerate(rows):
        plain = judge["plain/" + key][DEPTH_INDEX][0]
        drop = judge["drop/" + key][DEPTH_INDEX][0]
        moved = abs(drop - plain) > 0.1
        left.plot([plain, drop], [i, i], color=ORANGE if moved else FAINT, linewidth=1.2, zorder=1)
        left.scatter([plain], [i], s=14, facecolors="white", edgecolors=INK, linewidths=0.8, zorder=2, label="all coordinates" if i == 0 else None)
        left.scatter([drop], [i], s=8, color=BLUE, zorder=3, label="five largest removed" if i == 0 else None)
    left.set_yticks(range(len(rows)))
    left.set_yticklabels([label for _, label in rows], fontsize=6.3, color=INK)
    left.set_ylim(len(rows) - 0.4, -0.6)
    left.axhline(len(TRAINED) - 0.5, color=FAINT, linewidth=0.6)
    left.text(0.02, 0.4, "trained", fontsize=7.5, color=SOFT, va="center")
    left.text(0.3, len(TRAINED) + 2, "untrained", fontsize=7.5, color=SOFT, va="center")
    left.set_xlim(-0.05, 0.9)
    left.set_xlabel("agreement with models of other makers")
    left.tick_params(axis="y", length=0)
    left.legend(frameon=False, fontsize=7.5, loc="center", bbox_to_anchor=(0.33, 0.68), handletextpad=0.2)
    left.set_title("(a) fourteen networks", fontsize=8.5, loc="left", color=INK)
    clean(left)
    for key, label, colour in PYTHIA:
        plain = [pythia[f"{key}@{s}"][0] for s in STEPS]
        drop = [pythia[f"{key}@{s}"][2] for s in STEPS]
        right.plot(range(len(STEPS)), plain, color=colour, linewidth=1.5, label="Pythia " + label)
        right.scatter(range(len(STEPS)), drop, s=6, color=BLUE, zorder=3)
    right.set_xticks(range(len(STEPS)))
    right.set_xticklabels(["0", "64", "512", "1k", "3k", "10k", "40k", "143k"], fontsize=7.5)
    right.set_xlabel("training step")
    right.set_ylabel("agreement")
    right.set_ylim(-0.05, 0.9)
    right.legend(frameon=False, fontsize=7.5, loc="lower right")
    right.set_title("(b) during training", fontsize=8.5, loc="left", color=INK)
    clean(right)
    fig.savefig(os.path.join(HERE, "fig_claim_map.pdf"), bbox_inches="tight", pad_inches=0.02)


language()
language_one()
shared_map()
