import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts_termes"
for p in sorted(FONTS.glob("texgyretermes*.ttf")):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Termes Paper"], "mathtext.fontset": "custom", "mathtext.rm": "Termes Paper", "mathtext.it": "Termes Paper:italic",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01})

LOADS = (0.5, 1.0, 2.0)
COLOR = {0.5: "#56B4E9", 1.0: "#0072B2", 2.0: "#D55E00"}
MARK = {0.5: "o", 1.0: "s", 2.0: "^"}
COH = (("in_flight", "In flight"), ("detection_delay", "Detection\ndelay"), ("recovery", "Recovery"))


def main(summary, out):
    d = json.loads(Path(summary).read_text())
    runs = [r for r in d["decomposition_runs"] if r["method"] == "adwin"]
    det = d["detection"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.8), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.42})
    offs = {0.5: -0.22, 1.0: 0.0, 2.0: 0.22}
    rng = np.random.default_rng(0)
    for i, (key, _) in enumerate(COH):
        for load in LOADS:
            ys = np.array([r[key] for r in runs if r["load"] == load], dtype=float)
            xs = i + offs[load] + rng.uniform(-0.05, 0.05, ys.size)
            a.scatter(xs, ys, s=9, marker=MARK[load], color=COLOR[load], edgecolor="white", linewidth=0.3, zorder=3)
            a.plot([i + offs[load] - 0.09, i + offs[load] + 0.09], [ys.mean()] * 2, color="#1a1a1a", lw=1.1, zorder=4)
    a.axhline(0, color="#888888", lw=0.6, zorder=1)
    a.set_yscale("symlog", linthresh=10, linscale=0.6)
    a.set_yticks([-1000, -100, -10, 0, 10, 100, 1000])
    a.set_yticklabels(["$-10^3$", "$-10^2$", "$-10$", "0", "10", "$10^2$", "$10^3$"])
    a.set_ylim(-1500, 1500)
    a.set_xticks(range(3))
    a.set_xticklabels([c[1] for c in COH])
    a.set_xlim(-0.5, 2.5)
    a.set_ylabel("Extra SLO misses per run")
    a.grid(axis="x", visible=False)
    a.set_title("(a) Deficit by cohort", fontsize=8)
    for load in LOADS:
        ys = np.array([r["delay_s"] for r in det if r["load"] == load], dtype=float)
        xs = LOADS.index(load) + rng.uniform(-0.12, 0.12, ys.size)
        b.scatter(xs, ys, s=9, marker=MARK[load], color=COLOR[load], edgecolor="white", linewidth=0.3, zorder=3)
        b.plot([LOADS.index(load) - 0.2, LOADS.index(load) + 0.2], [np.median(ys)] * 2, color="#1a1a1a", lw=1.1, zorder=4)
    b.axhline(7200, color="#888888", lw=0.6, ls="--", zorder=1)
    b.text(-0.42, 7200 * 0.78, "2 h", ha="left", va="top", fontsize=8, color="#555555")
    b.set_yscale("log")
    b.set_ylim(10, 4e4)
    b.set_xticks(range(3))
    b.set_xticklabels(["0.5", "1", "2"])
    b.set_xlim(-0.5, 2.5)
    b.set_xlabel("Load")
    b.set_ylabel("Slowdown alarm delay (s)")
    b.grid(axis="x", visible=False)
    b.set_title("(b) Detection", fontsize=8)
    handles = [Line2D([], [], ls="none", marker=MARK[l], color=COLOR[l], mec="white", mew=0.3, ms=4.5,
                      label=f"Load {l:g}") for l in LOADS]
    handles.append(Line2D([], [], color="#1a1a1a", lw=1.1, label="Mean (a), median (b)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.99), handletextpad=0.2,
               columnspacing=0.8, handlelength=1.2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
