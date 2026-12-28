"""python3 figure_calculator.py   Draws fig_calculator.pdf (26 + 45, and 150 sums) and fig_calculator_one.pdf (Qwen2.5 7B only, used in claim.tex) from the saved replies and logs of drill/which_layers."""
import json
import os
import re

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "drill", "which_layers")
FALCON_LOGS = ("wl_run_275917.log", "wl_run_275918.log")
INK, SOFT, FAINT, BLUE, ORANGE = "#191919", "#666666", "#b9b9b9", "#257de0", "#f47230"
STARTS = range(25)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "text.color": INK, "axes.edgecolor": FAINT,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def tool_run(name):
    with open(os.path.join(SOURCE, "runs", name + "_tool.json"), encoding="utf-8") as f:
        return json.load(f)


def one_sum(run, a, b):
    index = [i for i, item in enumerate(run["items"]) if (item["a"], item["b"]) == (a, b)][0]
    keys = ["none", "all"] + [f"group4|{start}" for start in STARTS]
    return {key: dict(lean=run["settings"][key]["lean"][index], p_true=run["settings"][key]["p_true"][index], p_shown=run["settings"][key]["p_shown"][index],
                      reply=run["replies"][run["settings"][key]["reply"][index]]) for key in keys}


def true_counts(run):
    return [run["settings"][f"group4|{start}"]["code"].count("true") for start in STARTS]


def falcon_counts():
    counts = {}
    for name in FALCON_LOGS:
        with open(os.path.join(SOURCE, "logs", name), encoding="utf-8") as f:
            for start, true in re.findall(r"tool group4\|(\d+) copy \d+ true (\d+)", f.read()):
                counts[int(start)] = int(true)
    return [counts[start] for start in STARTS]


def draw():
    seven = tool_run("q7")
    chat = one_sum(seven, 26, 45)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.45), gridspec_kw=dict(wspace=0.24))
    x = [start + 1.5 for start in STARTS]
    left.axhline(0, color=SOFT, lw=0.8)
    left.axvline(23.5, color=FAINT, lw=0.8, zorder=0)
    right.axvline(23.5, color=FAINT, lw=0.8, zorder=0)
    left.plot(x, [chat[f"group4|{start}"]["lean"] for start in STARTS], color=BLUE, lw=2, marker="o", ms=3.4)
    left.axhline(chat["none"]["lean"], color=SOFT, lw=0.8, ls=(0, (3, 3)))
    left.text(1, chat["none"]["lean"] - 0.5, "nothing hidden", fontsize=7.8, color=SOFT, va="top")
    left.text(1, 0.5, "above this line it writes 71", fontsize=8, va="bottom")
    left.text(1, -0.6, "below this line it writes 61", fontsize=8, va="top")
    left.set_ylim(-16.5, 6)
    left.set_title("(a) 26 + 45: score of “7” minus score of “6”", fontsize=9, color=INK)
    lines = [(true_counts(seven), BLUE, 2, "-", "Qwen2.5 7B", (18.8, 139)), (falcon_counts(), ORANGE, 1.6, "-", "Falcon3 7B", (15.2, 93)),
             (true_counts(tool_run("q15")), SOFT, 1.4, (0, (4, 1.5)), "Qwen2.5 1.5B", (12.7, 24))]
    for counts, color, width, dash, name, place in lines:
        right.plot(x, counts, color=color, lw=width, ls=dash)
        right.text(*place, name, fontsize=8, ha="center")
    right.set_ylim(-4, 156)
    right.set_yticks([0, 50, 100, 150])
    right.set_title("(b) 150 sums: how many turn right", fontsize=9, color=INK)
    for ax in (left, right):
        ax.set_xlim(0, 27)
        ax.set_xticks([1.5, 7.5, 13.5, 19.5, 23.5], ["0–3", "6–9", "12–15", "18–21", "22–25"], fontsize=8)
        ax.set_xlabel("the four layers in which the calculator's number is hidden", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(os.path.join(HERE, "fig_calculator.pdf"), bbox_inches="tight", pad_inches=0.02)


def draw_one():
    counts = true_counts(tool_run("q7"))
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    x = [start + 1.5 for start in STARTS]
    ax.axvspan(22.9, 24.1, color=FAINT, alpha=0.35, lw=0)
    ax.plot(x, counts, color=BLUE, lw=2, marker="o", ms=3)
    ax.text(21.2, 140, "149 of 150", fontsize=9, ha="right", va="center", color=INK)
    ax.set_ylim(-4, 158)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlim(0, 27)
    ax.set_xticks([1.5, 7.5, 13.5, 19.5, 23.5], ["0\u20133", "6\u20139", "12\u201315", "18\u201321", "22\u201325"])
    ax.set_xlabel("four layers in which the calculator's number is hidden")
    ax.set_ylabel("right sums, of 150")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(os.path.join(HERE, "fig_calculator_one.pdf"), bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    draw()
    draw_one()
