import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

for p in sorted((Path(__file__).resolve().parents[2] / "assets" / "fonts_termes").glob("texgyretermes*.ttf")):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Termes Paper"], "mathtext.fontset": "custom", "mathtext.rm": "Termes Paper", "mathtext.it": "Termes Paper:italic",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01})

METHODS = (("adwin", "ADWIN twin", "#0072B2", "-", "o"), ("oracle", "Oracle twin", "#1a1a1a", "--", "*"),
           ("static", "Static twin", "#999999", "-", "x"), ("greedy", "Greedy", "#CC79A7", "-", "D"),
           ("cloud_only", "Cloud only", "#E69F00", ":", ">"))


def cell(T, load, slo, m, key):
    for r in T:
        if r["load"] == load and r["slo_scale"] == slo and not r["slowdown"] and r["method"] == m:
            c = r[key]
            k = 100 if key == "goodput" else 1
            return c["mean"] * k, c["lo"] * k, c["hi"] * k


def main(summary, out):
    T = json.loads(Path(summary).read_text())["table"]
    fig, ax = plt.subplots(2, 2, figsize=(3.45, 2.55), sharex="col", gridspec_kw={"hspace": 0.18, "wspace": 0.42})
    sweeps = ((0, [(x, 1.0) for x in (0.5, 1.0, 2.0)], "Load"), (1, [(1.0, x) for x in (0.5, 1.0, 2.0, 4.0)], "SLO scale"))
    for col, pts, xlabel in sweeps:
        xs = [p[col] for p in pts]
        for row, key in ((0, "goodput"), (1, "cost_per_1k")):
            a = ax[row][col]
            for m, label, color, ls, mk in METHODS:
                v = [cell(T, p[0], p[1], m, key) for p in pts]
                a.fill_between(xs, [x[1] for x in v], [x[2] for x in v], color=color, alpha=0.18, lw=0)
                a.plot(xs, [x[0] for x in v], color=color, ls=ls, marker=mk, ms=5 if mk == "*" else 3.5, lw=1.0,
                       mec=color, zorder=3 if m == "adwin" else 2)
            a.set_xscale("log", base=2)
            a.set_xticks(xs)
            a.set_xticklabels([f"{x:g}" for x in xs])
            a.minorticks_off()
        ax[1][col].set_xlabel(xlabel)
    ax[0][0].set_ylabel("Capped att. (%)")
    ax[1][0].set_ylabel("USD per 1k requests")
    for a, t in zip(ax.flat, ("(a)", "(b)", "(c)", "(d)")):
        a.set_title(t, loc="left", fontsize=8, pad=3)
    handles = [Line2D([], [], color=c, ls=ls, marker=mk, ms=5 if mk == "*" else 3.5, label=l) for _, l, c, ls, mk in METHODS]
    fig.subplots_adjust(top=0.84)
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.865), handlelength=1.8,
               columnspacing=0.9, handletextpad=0.3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
