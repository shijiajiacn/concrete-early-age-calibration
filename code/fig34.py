"""Publication Figures 3 and 4. Read only the stage-C result JSON files."""
from pathlib import Path
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, TEAL, ORANGE = "#174563", "#008276", "#C35428"
INK, MUTED, GRID = "#112D40", "#426077", "#D7E1E7"
WIDTH = 7.1
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False,
    "axes.unicode_minus": True, "mathtext.fontset": "dejavusans",
}


def read(name):
    return json.loads((ROOT / "results" / f"c_{name}.json").read_text(encoding="utf-8"))


def label(fig, x, y, s, size=9, color=INK, bold=False, ha="left", **other):
    """Coordinates in inches from the top left."""
    return fig.text(x / WIDTH, 1 - y / fig.get_figheight(), s,
                    ha=ha, va="center", fontsize=size, color=color,
                    weight="bold" if bold else "normal", **other)


def panel(fig, x, top, w, h):
    fh = fig.get_figheight()
    return fig.add_axes([x / WIDTH, 1 - (top + h) / fh, w / WIDTH, h / fh])


def rule(fig, x, y, x2, color=GRID, lw=.7):
    yy = 1 - y / fig.get_figheight()
    fig.add_artist(Line2D([x / WIDTH, x2 / WIDTH], [yy, yy], color=color, lw=lw,
                          transform=fig.transFigure, solid_capstyle="butt"))


def save(fig, number):
    fig.canvas.draw()
    fig.savefig(OUT / f"Fig{number}.pdf", dpi=600,
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"Fig{number}.png", dpi=600)
    plt.close(fig)


def contrast(bg):
    rgb = np.array(to_rgb(bg))
    light = np.where(rgb > .04045, ((rgb + .055) / 1.055) ** 2.4, rgb / 12.92)
    return "#FFFFFF" if light @ [.2126, .7152, .0722] < .21 else "#061D29"


def make3():
    bccd = read("bccd")
    ext = read("external")["corpora"]
    sites = ("UCI", "GXRB", "USDOT")
    columns = [bccd[c]["7d_k3"] for c in ("distinct", "same")]
    columns += [ext[c]["7d"]["k3"]["distinct_mix"] for c in sites]
    counts = [c["n"] if i < 2 else c["n_units"] for i, c in enumerate(columns)]
    methods = [
        ("B0", "B0"), ("B1a", "B1a"), ("B1b", "B1b"), ("B1b_geom", "B1b geometric"),
        ("B1c", "B1c"), ("B2_add", "B2 additive"), ("B2_log", "B2 log"), ("B3", "B3"),
        ("CAHM_G", "G"), ("CAHM_L", "L"), ("L_mix", "Lmix"),
        ("CAHM_BMA", "BMA"), ("half", "Half (G/L average)"),
        ("scalar", "Scalar"), ("linear", "Linear"),
    ]
    assert {m for m, _ in methods} == set().union(*(c["mse"] for c in columns))
    mse = np.array([[c["mse"].get(m, np.nan) for c in columns] for m, _ in methods])
    change = 100 * (mse / mse[0] - 1)
    best = np.nanargmin(mse, axis=0)
    b1b = next(i for i, (m, _) in enumerate(methods) if m == "B1b")
    assert np.all(best[-2:] == b1b), "Revise the B1b annotation for changed results."
    # Symmetric color slope. The displayed key covers the observed range.
    cmap = LinearSegmentedColormap.from_list(
        "change", [(0, TEAL), (.5, "#F4F7F9"), (1, ORANGE)], N=601)
    norm = Normalize(-75, 75)
    assert np.nanmin(change) >= -75 and np.nanmax(change) <= 30
    fig = plt.figure(figsize=(WIDTH, 6.25))
    x0, top, cw, rh = 1.64, 1.10, 1.070, .269
    right = x0 + 5 * cw
    label(fig, .09, .155, "28-day MSE (MPa²) after three 7-day tests", 10, BLUE, True)
    label(fig, right - .01, .155, "Outline marks the column minimum", 8.5, MUTED, ha="right")
    label(fig, x0 + cw, .448, "BCCD, equal weight per study", 8.7, BLUE, True, "center")
    label(fig, x0 + 3.5 * cw, .448, "External datasets, equal weight per mix", 8.7, BLUE, True, "center")
    rule(fig, x0 + .02, .588, x0 + 2 * cw - .03, BLUE, 1)
    rule(fig, x0 + 2 * cw + .03, .588, right - .02, BLUE, 1)
    label(fig, .09, .856, "Method", 9, BLUE, True)
    for j, name in enumerate(("Distinct mixes", "Same mixes", *sites)):
        x = x0 + (j + .5) * cw
        label(fig, x, .754, name, 8.8, INK, True, "center")
        label(fig, x, .946, f'{counts[j]} {"studies" if j < 2 else "mixes"}', 8, MUTED, ha="center")
    ax = panel(fig, x0, top, 5 * cw, len(methods) * rh)
    ax.set(xlim=(0, 5), ylim=(len(methods), 0))
    ax.set_axis_off()
    for i, (m, name) in enumerate(methods):
        yy = top + rh * (i + .5)
        label(fig, .09, yy, name, 8.9, BLUE if i == b1b else INK, i == b1b)
        for j, val in enumerate(mse[i]):
            valid, win = np.isfinite(val), (best[j] == i)
            fc = cmap(norm(change[i, j])) if valid else "white"
            ax.add_patch(Rectangle((j+.006, i+.018), .988, .964, linewidth=0, facecolor=fc, zorder=1))
            if win:
                ax.add_patch(Rectangle((j+.019, i+.060), .962, .880, fill=False,
                                       edgecolor=BLUE, linewidth=1.35, zorder=2.5))
            ax.text(j+.5, i+.5, f"{val:.2f}" if valid else "—",
                    color=contrast(fc) if valid else MUTED, fontsize=9.2 if win else 9,
                    weight="bold" if win else "normal", ha="center", va="center")
    ax.axvline(2, color="white", lw=2.9)
    for idx in [1, 5, 8, 13]:
        rule(fig, .09, top + idx * rh, x0 - .04)
        ax.axhline(idx, color="white", lw=1.9)
    rule(fig, .09, top + len(methods) * rh + .025, right)
    label(fig, .09, 5.47, "Change from B0", 8.8, BLUE, True)
    key = panel(fig, x0 + .065, 5.385, 3.36, .16)
    key.imshow(np.linspace(-75, 30, 601)[None], extent=(-75, 30, 0, 1),
               cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    key.axvline(0, color=MUTED, lw=.8)
    key.set_xticks([-75, -50, -25, 0, 25], ["−75%", "−50%", "−25%", "0", "+25%"])
    key.tick_params(axis="x", length=0, pad=3)
    key.set_yticks([])
    label(fig, right-.03, 5.466, "—   Not evaluated", 8.5, MUTED, ha="right")
    label(fig, .09, 6.007,
          f"B1b has the lowest MSE on GXRB ({mse[b1b,-2]:.2f} MPa²) and USDOT ({mse[b1b,-1]:.2f} MPa²).",
          9.2, BLUE, True)
    save(fig, 2)


def axes_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", direction="out", length=0, pad=4)


def make4():
    a = read("allocation")
    n = np.array(a["budgets"])
    assert list(n) == list(range(2, 21))
    cohorts = {c: [a[c][f"n{k}"] for k in n] for c in ("BCCD", "UCI", "USDOT")}
    g = [cell["methods"]["CAHM_G"] for cell in cohorts["BCCD"]]
    count = [cell["n_units"] for cell in cohorts["BCCD"]]
    assert all(z["n3_emp"] == 0 for z in g)
    fig = plt.figure(figsize=(WIDTH, 6.15))
    label(fig, .08, .167, "(a)  G prediction error on BCCD", 10, BLUE, True)
    ax = panel(fig, .71, .398, 6.245, 1.985)
    axes_style(ax)
    for key, name, color, marker, dash in [
        ("all3", "All at 3 days", BLUE, "^", (0, (1.7, 1.7))),
        ("theory", "Theory", ORANGE, "s", (0, (4, 2.2))),
        ("all7", "All at 7 days", TEAL, "o", "-"),
    ]:
        y = [z[key]["MSE"] for z in g]
        ax.plot(n, y, c=color, lw=1.45, marker=marker, ms=3.6 if key != "theory" else 4.7,
                mew=.9, mfc="white" if key != "all7" else TEAL, ls=dash, label=name)
    ax.set(xlim=(1.7, 20.3), ylim=(60, 129), yticks=np.arange(60, 130, 10))
    ax.set_ylabel("28-day MSE (MPa²)", labelpad=5)
    ax.set_xticks([])
    ax.legend(loc="center right", bbox_to_anchor=(.995, .812), frameon=False,
              handlelength=2.6, handletextpad=.6, fontsize=8.5, columnspacing=1.05, ncol=3)
    for y, title, values, dark in [(2.535, "Tests", n, True), (2.762, "Studies", count, False)]:
        label(fig, .553, y, title, 8.2, BLUE if dark else MUTED, dark, "right")
        for k, v in zip(n, values):
            xx = .71 + 6.245 * (k-1.7) / 18.6
            label(fig, xx, y, str(v), 8.2, BLUE if dark else MUTED, dark, "center")
    rule(fig, .08, 2.95, 7.015)
    label(fig, .08, 3.165, "(b)  Empirical and theoretical day-3 allocations for G", 10, BLUE, True)
    fig.legend(handles=[
        Line2D([], [], color=TEAL, marker="o", ms=3.6, lw=1.4, label="Empirical MSE minimum"),
        Line2D([], [], color=ORANGE, marker="s", mfc="white", ms=3.8, lw=1.4, ls=(0, (5, 1)),
               label="Theory (mean across fits for BCCD)"),
    ], loc="center", bbox_to_anchor=(.526, 1 - 3.487/fig.get_figheight()), ncol=2, frameon=False,
       fontsize=8.5, handlelength=2.7, columnspacing=2)
    for j, (cohort, cells) in enumerate(cohorts.items()):
        x = .665 + 2.18*j
        w = 1.859
        label(fig, x+w/2, 3.805, cohort, 9.2, BLUE, True, "center")
        sub = panel(fig, x, 4.007, w, 1.59)
        axes_style(sub)
        sub.set(xlim=(1.4, 20.65), ylim=(-1, 21), xticks=[2, 5, 10, 15, 20],
                yticks=np.arange(0, 21, 5))
        if j == 0:
            sub.set_ylabel("Tests at 3 days", labelpad=5)
        else:
            sub.tick_params(labelleft=False)
        sub.spines["bottom"].set_visible(False)
        theory = np.array([z["n3_theory_mean"] for z in cells])
        emp = np.array([z["methods"]["CAHM_G"]["n3_emp"] for z in cells])
        for val, c, marker, linestyle, msize in [
            (theory, ORANGE, "s", (0, (5, 1)), 3.9), (emp, TEAL, "o", "-", 3.1)]:
            sub.plot(n, val, c=c, ls=linestyle, lw=1.3, marker=marker, ms=msize, mew=.85,
                     mfc="white" if marker == "s" else c)
            sub.annotate(f"{val[-1]:g}" if c == TEAL else f"{val[-1]:.1f}".removesuffix(".0"),
                         (20, val[-1]), xytext=(5, 0), textcoords="offset points",
                         va="center", ha="left", weight="bold", color=c, fontsize=8.5,
                         annotation_clip=False)
    label(fig, 3.71, 5.997, "Total tests at 3 and 7 days", 9, INK, ha="center")
    save(fig, 4)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        make3()
        make4()


if __name__ == "__main__":
    assert os.environ["PYTHONHASHSEED"] == "0"
    run()
