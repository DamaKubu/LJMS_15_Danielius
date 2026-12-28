"""python3 figure_model.py   Draws fig_model.pdf (the wide sketch) and its two halves used in claim.tex, fig_model_sum.pdf and fig_model_words.pdf. Invented heights and positions, not data."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, FAINT, BLUE, ORANGE = "#191919", "#666666", "#b9b9b9", "#257de0", "#f47230"
SIZE = 9.5
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": SIZE, "text.color": INK, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.7, "pdf.fonttype": 42})
WORDS = {"dog": (1.0, 2, BLUE), "cat": (2.3, 2, BLUE), "perro": (1.3, 0, ORANGE), "gato": (2.6, 0, ORANGE)}


def clean(ax, sides):
    for side in sides:
        ax.spines[side].set_visible(False)


def bars(ax, heights, title, says):
    labels = ["61", "71", "other"]
    colours = [ORANGE, BLUE, FAINT]
    ax.bar(range(3), heights, width=0.62, color=colours)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticks([])
    ax.set_xlabel("answer")
    ax.set_ylim(0, 4.0)
    ax.set_xlim(-0.6, 2.6)
    ax.set_title(title, fontsize=SIZE, loc="left")
    top = heights.index(max(heights))
    ax.text(top, heights[top] + 0.12, says, ha="center", va="bottom", fontweight="bold")
    clean(ax, ("top", "right"))


def words(ax, flat, title):
    for word, (x, y, colour) in WORDS.items():
        height = 0 if flat else y
        ax.plot(x, height, "o", color=colour, ms=6.5, zorder=3)
        above = y > 0
        ax.text(x, height + (0.22 if above else -0.24), word, color=colour, ha="center", va="bottom" if above else "top", style="italic")
    ax.set_xlim(0.45, 3.15)
    ax.set_ylim(-0.95, 3.75)
    ax.set_xticks([])
    ax.set_xlabel("meaning")
    ax.set_title(title, fontsize=SIZE, loc="left")
    clean(ax, ("top", "right"))


fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.15), gridspec_kw={"width_ratios": [1.2, 0.95, 1.2, 1.1]})
one, two, three, four = axes
bars(one, [3.3, 2.1, 0.3], "(a) calculator shown", "says 61")
one.set_ylabel("strength")
one.text(1.42, 2.1, "71 is there,\nbut not the\nstrongest", ha="left", va="top", fontsize=SIZE - 0.5, color=BLUE, linespacing=1.05)
one.set_xlim(-0.6, 3.1)
bars(two, [0.3, 2.1, 0.3], "(b) calculator hidden", "says 71")
clean(two, ("left",))
words(three, False, "(c) as it is")
three.text(1.75, 3.3, "nearest to dog: cat", ha="center", va="center", fontweight="bold")
three.set_yticks([0, 2])
three.set_yticklabels(["Spanish", "English"], rotation=90, va="center")
three.tick_params(axis="y", length=0)
three.set_ylabel("language")
three.plot([1.0, 2.3], [2, 2], color=INK, lw=1.6, zorder=2)
three.plot([1.0, 1.3], [2, 0], color=SOFT, lw=1.0, ls=":", zorder=2)
words(four, True, "(d) language removed")
four.text(1.8, 1.25, "nearest to dog: perro", ha="center", va="center", fontweight="bold")
four.set_yticks([])
clean(four, ("left",))
four.plot([1.0, 1.3], [0, 0], color=INK, lw=1.6, zorder=2)
fig.tight_layout(w_pad=1.3)
fig.subplots_adjust(top=0.84)
for left, right, text in ((one, two, "A sum: the calculator\u2019s result and the model\u2019s own"), (three, four, "A word: its meaning and its language")):
    x0 = left.get_position().x0
    x1 = right.get_position().x1
    fig.text((x0 + x1) / 2, 0.955, text, ha="center", va="center", fontweight="bold")
    fig.add_artist(plt.Line2D([x0, x1], [0.915, 0.915], color=FAINT, lw=0.7))
fig.subplots_adjust(top=0.80)
fig.savefig("fig_model.pdf")
fig.savefig("fig_model.png", dpi=130)


def sum_sketch():
    fig, (one, two) = plt.subplots(1, 2, figsize=(3.25, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
    bars(one, [3.3, 2.1, 0.3], "(a) calculator shown", "says 61")
    one.set_ylabel("strength")
    bars(two, [0.3, 2.1, 0.3], "(b) calculator hidden", "says 71")
    clean(two, ("left",))
    fig.tight_layout(w_pad=1.0, pad=0.3)
    fig.savefig("fig_model_sum.pdf")


def words_sketch():
    fig, (three, four) = plt.subplots(1, 2, figsize=(3.25, 1.75), gridspec_kw={"width_ratios": [1.1, 1]})
    words(three, False, "(a) as it is")
    three.text(1.75, 3.3, "nearest to dog: cat", ha="center", va="center", fontweight="bold")
    three.set_yticks([0, 2])
    three.set_yticklabels(["Spanish", "English"], rotation=90, va="center")
    three.tick_params(axis="y", length=0)
    three.set_ylabel("language")
    three.plot([1.0, 2.3], [2, 2], color=INK, lw=1.6, zorder=2)
    three.plot([1.0, 1.3], [2, 0], color=SOFT, lw=1.0, ls=":", zorder=2)
    words(four, True, "(b) language forgotten")
    four.text(1.8, 1.25, "nearest to dog: perro", ha="center", va="center", fontweight="bold")
    four.set_yticks([])
    clean(four, ("left",))
    four.plot([1.0, 1.3], [0, 0], color=INK, lw=1.6, zorder=2)
    fig.tight_layout(w_pad=1.0, pad=0.3)
    fig.savefig("fig_model_words.pdf")


sum_sketch()
words_sketch()
