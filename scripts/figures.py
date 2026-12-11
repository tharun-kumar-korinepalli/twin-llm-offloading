import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager
from matplotlib.lines import Line2D

from twinoff.config import DATA, FIGURES, RESULTS, load_params
from twinoff.experiment import Setting, run_key
from twinoff.stats import bootstrap_ci
from twinoff.trace import DAY_S, Trace

PALETTE = {
    "static": "#9e9e9e", "periodic": "#6baed6", "adwin": "#2166ac", "oracle": "#000000",
    "greedy": "#762a83", "edge_first": "#c2a5cf", "cloud_only": "#40004b",
    "rescue_twin": "#1b7837", "rescue_all": "#5aae61", "rescue_risk": "#7fbf7b",
    "in_flight": "#a63603", "detection_delay": "#e6550d", "recovery": "#fdae6b",
    "code": "#252525", "chat": "#969696", "target": "#4d4d4d", "event": "#4d4d4d",
}
LABEL = {"static": "Static twin", "periodic": "Periodic twin", "adwin": "ADWIN twin", "oracle": "Oracle twin",
         "greedy": "Greedy", "edge_first": "Edge first", "cloud_only": "Cloud only",
         "rescue_twin": "Rescue, twin", "rescue_all": "Rescue, all", "rescue_risk": "Rescue, risk",
         "in_flight": "In flight", "detection_delay": "Detection delay", "recovery": "Recovery"}
MARKER = {"static": "X", "periodic": "v", "adwin": "o", "oracle": "*", "greedy": "D", "edge_first": "<",
          "cloud_only": ">", "rescue_twin": "p", "rescue_all": "s", "rescue_risk": "^"}
LINESTYLE = {"rescue_twin": "-", "rescue_all": "--", "rescue_risk": ":"}
COHORTS = ("in_flight", "detection_delay", "recovery")
CLASS_NAMES = ("code", "chat")
COLUMN = 3.45
MAIN_FRACTION = 0.5


def setup_fonts():
    for path in sorted((Path(__file__).resolve().parents[1] / "assets" / "fonts_termes").glob("*.ttf")):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Termes Paper", "Nimbus Roman", "Nimbus Roman No9 L", "Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e0e0e0", "grid.linewidth": 0.4, "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01, "figure.dpi": 300})


def handle(key, line=False):
    color = PALETTE[key]
    edge = "#1a1a1a" if key.startswith("rescue") else "white"
    return Line2D([], [], color=color, ls=LINESTYLE.get(key, "-") if line else "none", marker=MARKER[key],
                  ms=6 if key == "oracle" else 4, mfc=PALETTE[key], mec=edge, mew=0.4, label=LABEL[key])


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def key_of(method):
    if method.startswith("adwin_rescue_"):
        return "rescue_" + method[len("adwin_rescue_"):].split("@")[0]
    return method


def fraction_of(method):
    return float(method.split("@")[1]) if "@" in method else None


def interval(cell):
    return cell["mean"], cell["mean"] - cell["lo"], cell["hi"] - cell["mean"]


def load_runs(run_dir):
    return [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("*.json"))]


def hourly(run_dir, setting, method, seeds):
    arrays = []
    for seed in seeds:
        path = Path(run_dir) / f"{run_key(setting, method, seed)}.npz"
        if path.exists():
            arrays.append(np.load(path))
    return arrays


def fig_trace(out):
    tr = Trace.load(DATA / "trace")
    t, c = np.asarray(tr.t), np.asarray(tr.c)
    bins = np.arange(0, tr.duration + 3600, 3600)
    fig, ax = plt.subplots(figsize=(COLUMN, 1.4))
    for k, name in enumerate(CLASS_NAMES):
        counts, _ = np.histogram(t[c == k], bins=bins)
        ax.plot(bins[:-1] / DAY_S, counts / 3600.0, color=PALETTE[name], lw=0.8, label=name)
    ax.set_xlabel("Day of trace (UTC, from 12 May 2024)")
    ax.set_ylabel("Requests per second")
    ax.set_xlim(0, tr.duration / DAY_S)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig_trace")


def fig_timeline(out, run_dir, params, eval_start, slow_time):
    setting = Setting(params["main_load"], params["main_slo_scale"], True)
    seeds = (0,)
    fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 3.2), sharex=True)
    for method in ("static", "periodic", "adwin", "oracle", "greedy"):
        arrays = hourly(run_dir, setting, method, seeds)
        if not arrays:
            continue
        meet = np.mean([a["meet"] for a in arrays], axis=0)
        count = np.mean([a["count"] for a in arrays], axis=0)
        cost = np.mean([a["cost"] for a in arrays], axis=0)
        x = eval_start / DAY_S + (np.arange(meet.shape[1]) + 0.5) / 24.0
        for k in range(2):
            rate = np.divide(meet[k], count[k], out=np.full(meet.shape[1], np.nan), where=count[k] > 0)
            axes[k].plot(x, rate, color=PALETTE[method], lw=0.8, label=LABEL[method])
        axes[2].plot(x, cost, color=PALETTE[method], lw=0.8)
    for k in range(2):
        axes[k].axhline(params["attainment_target"], color=PALETTE["target"], lw=0.6, ls=":")
        axes[k].set_ylabel(f"{CLASS_NAMES[k].capitalize()} attainment")
    axes[2].set_ylabel("Cloud cost (USD/h)")
    axes[2].set_xlabel("Day of trace")
    for ax in axes:
        ax.axvline(slow_time / DAY_S, color=PALETTE["event"], lw=0.6, ls="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.4)
    save(fig, out, "fig_timeline")


def setting_rows(summary, load, scale, slowdown):
    return [r for r in summary["table"] if r["load"] == load and r["slo_scale"] == scale
            and bool(r["slowdown"]) == slowdown]


def fig_tradeoff(out, summary, params):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.7), sharey=True)
    for ax, slow in zip(axes, (False, True)):
        for r in setting_rows(summary, params["main_load"], params["main_slo_scale"], slow):
            m = r["method"]
            if m not in LABEL:
                continue
            gx, glo, ghi = interval(r["goodput"])
            cx, clo, chi = interval(r["cost_per_1k"])
            ax.errorbar(cx, gx, xerr=[[clo], [chi]], yerr=[[glo], [ghi]], fmt=MARKER[m], ms=3.5,
                        color=PALETTE[m], mec="white", mew=0.3, elinewidth=0.6, capsize=1.2, label=LABEL[m])
        ax.set_title("With edge slowdown" if slow else "No slowdown")
        ax.set_xlabel("Cloud cost (USD per 1k requests)")
    axes[0].set_ylabel("Capped attainment")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_tradeoff")


def fig_sweeps(out, summary, params):
    methods = ("static", "periodic", "adwin", "oracle", "greedy", "cloud_only")
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 2.6), sharex="col")
    for col, (key, values, fixed_key, fixed) in enumerate(
            (("load", params["loads"], "slo_scale", params["main_slo_scale"]),
             ("slo_scale", params["slo_scales"], "load", params["main_load"]))):
        for m in methods:
            pts = sorted((r[key], r) for r in summary["table"]
                         if r["method"] == m and not r["slowdown"] and r[fixed_key] == fixed and r[key] in values)
            if not pts:
                continue
            xs = [p for p, _ in pts]
            for row, metric in ((0, "goodput"), (1, "cost_per_1k")):
                mean = np.array([r[metric]["mean"] for _, r in pts])
                lo = np.array([r[metric]["lo"] for _, r in pts])
                hi = np.array([r[metric]["hi"] for _, r in pts])
                axes[row, col].fill_between(xs, lo, hi, color=PALETTE[m], alpha=0.15, lw=0)
                axes[row, col].plot(xs, mean, marker=MARKER[m], ms=3, color=PALETTE[m], mec="white", mew=0.3,
                                    label=LABEL[m])
        axes[1, col].set_xscale("log", base=2)
        axes[1, col].set_xticks(values)
        axes[1, col].set_xticklabels([f"{v:g}" for v in values])
        axes[1, col].set_xlabel("Offered load / edge capacity" if key == "load" else "SLO scale")
    axes[0, 0].set_ylabel("Capped attainment")
    axes[1, 0].set_ylabel("USD per 1k requests")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    save(fig, out, "fig_sweeps")


def fig_accuracy(out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.7))
    for k, ax in enumerate(axes):
        pred, real, size = [], [], []
        for r in runs:
            if r["method"] != "adwin":
                continue
            for a in r.get("twin_accuracy", []):
                if np.isfinite(a["realized_attainment"][k]):
                    pred.append(a["predicted_attainment"][k])
                    real.append(a["realized_attainment"][k])
                    size.append(a["requests"])
        ax.plot([0, 1], [0, 1], color=PALETTE["target"], lw=0.6, ls=":")
        if pred:
            size = np.asarray(size, dtype=float)
            ax.scatter(pred, real, s=2 + 14 * size / size.max(), color=PALETTE[CLASS_NAMES[k]], alpha=0.45, lw=0)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Predicted {CLASS_NAMES[k]} attainment")
        ax.set_ylabel("Realized attainment")
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig_accuracy")


def total_interval(runs, params):
    totals = {}
    for d in runs:
        totals.setdefault((d["load"], d["method"]), []).append(sum(d[c] for c in COHORTS))
    return {k: bootstrap_ci(np.asarray(v, dtype=float), params["bootstrap_resamples"], params["confidence"])
            for k, v in totals.items()}


def fig_decomposition(out, summary, params):
    load, scale = params["main_load"], params["main_slo_scale"]
    rows = [d for d in summary.get("decomposition", []) if d["slo_scale"] == scale]
    if not rows:
        return
    ci = total_interval([d for d in summary.get("decomposition_runs", []) if d["slo_scale"] == scale], params)
    left_keys = [("greedy", "greedy"), ("periodic", "periodic"), ("adwin", "adwin"), ("oracle", "oracle")] + [
        (f"adwin_rescue_{m}@{MAIN_FRACTION:g}", f"rescue_{m}") for m in ("all", "risk", "twin")]
    left = [(next((d for d in rows if d["method"] == m and d["load"] == load), None), k) for m, k in left_keys]
    left = [(d, k) for d, k in left if d is not None]
    loads = sorted({d["load"] for d in rows if d["method"] == "adwin"})
    right = [next(d for d in rows if d["method"] == "adwin" and d["load"] == x) for x in loads]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COLUMN - 0.3, 1.75), gridspec_kw={"width_ratios": [1.9, 1.0]})
    y = np.arange(len(left))[::-1]
    base = np.zeros(len(left))
    for c in COHORTS:
        vals = np.array([d[c]["mean"] for d, _ in left])
        ax1.barh(y, vals, left=base, height=0.66, color=PALETTE[c], edgecolor="white", linewidth=0.4,
                 label=LABEL[c])
        base += vals
    span = max(float(np.max(base)), 1.0)
    for i, (d, _) in enumerate(left):
        mid, lo, hi = ci.get((d["load"], d["method"]), (np.nan, np.nan, np.nan))
        end = base[i]
        if np.isfinite(mid):
            ax1.errorbar(mid, y[i], xerr=[[mid - lo], [hi - mid]], fmt="none", ecolor="#252525",
                         elinewidth=0.6, capsize=1.5)
            end = max(end, hi)
        ax1.text(end + 0.03 * span, y[i], f"{base[i]:.0f}", va="center", ha="left", fontweight="bold")
    ax1.set_xlim(right=ax1.get_xlim()[1] + 0.12 * span)
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABEL[k] for _, k in left])
    for tick, (_, k) in zip(ax1.get_yticklabels(), left):
        if k == "rescue_twin":
            tick.set_fontweight("bold")
    ax1.set_xlabel("Extra SLO misses")
    ax1.axvline(0, color="#252525", lw=0.6)
    ax1.grid(axis="y", visible=False)
    ax1.set_title(f"(a) By method, load {load:g}", loc="left")
    x = np.arange(len(right))
    base = np.zeros(len(right))
    for c in COHORTS:
        share = np.array([d["share"][c] for d in right])
        ax2.bar(x, share, bottom=base, width=0.62, color=PALETTE[c], edgecolor="white", linewidth=0.4)
        base += share
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{v:g}" for v in loads])
    ax2.set_xlabel("Offered load / capacity")
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_yticklabels(["0%", "50%", "100%"])
    ax2.grid(axis="x", visible=False)
    ax2.set_title("(b) ADWIN twin, share", loc="left")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.2, w_pad=0.8)
    save(fig, out, "fig_decomposition")


def fig_rescue(out, summary, params):
    rows = setting_rows(summary, params["main_load"], params["main_slo_scale"], True)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    shown = []
    for mode in ("twin", "all", "risk"):
        k = f"rescue_{mode}"
        pts = sorted((fraction_of(r["method"]), r) for r in rows if key_of(r["method"]) == k)
        if not pts:
            continue
        xs = np.array([r["cost_per_1k"]["mean"] for _, r in pts])
        ys = np.array([r["goodput"]["mean"] for _, r in pts])
        xerr = np.array([[r["cost_per_1k"]["mean"] - r["cost_per_1k"]["lo"],
                          r["cost_per_1k"]["hi"] - r["cost_per_1k"]["mean"]] for _, r in pts]).T
        yerr = np.array([[r["goodput"]["mean"] - r["goodput"]["lo"],
                          r["goodput"]["hi"] - r["goodput"]["mean"]] for _, r in pts]).T
        ax.plot(xs, ys, color=PALETTE[k], ls=LINESTYLE[k], lw=1.2, zorder=2)
        ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt="none", ecolor=PALETTE[k],
                    elinewidth=0.6, capsize=1.2, alpha=0.7, zorder=3)
        if k == "rescue_twin":
            for (f, _), x0, y0 in zip(pts, xs, ys):
                ax.annotate(f"$f={f:g}$", (x0, y0), xytext=(-7, 7), textcoords="offset points", ha="right",
                            va="bottom", color=PALETTE[k], zorder=6,
                            bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.9})
        ax.plot(xs, ys, ls="none", marker=MARKER[k], ms=4, mfc=PALETTE[k], mec="#1a1a1a", mew=0.4, zorder=4)
        shown.append(k)
    for m in ("adwin", "oracle", "greedy"):
        r = next((r for r in rows if r["method"] == m), None)
        if r is None:
            continue
        gx, glo, ghi = interval(r["goodput"])
        cx, clo, chi = interval(r["cost_per_1k"])
        ax.errorbar(cx, gx, xerr=[[clo], [chi]], yerr=[[glo], [ghi]], fmt="none", ecolor=PALETTE[m],
                    elinewidth=0.6, capsize=1.2, alpha=0.7, zorder=3)
        ax.plot(cx, gx, ls="none", marker=MARKER[m], ms=6 if m == "oracle" else 4, mfc=PALETTE[m], mec="white",
                mew=0.4, zorder=5)
        shown.append(m)
    ax.set_xlabel("Cloud cost (USD per 1k requests)")
    ax.set_ylabel("Capped attainment")
    ax.margins(x=0.1, y=0.18)
    order = ["rescue_twin", "adwin", "rescue_all", "oracle", "rescue_risk", "greedy"]
    shown = [k for k in order if k in shown]
    fig.legend(handles=[handle(k, line=k.startswith("rescue")) for k in shown], ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.2)
    save(fig, out, "fig_rescue")


def main():
    setup_fonts()
    params = load_params()
    out = FIGURES
    out.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS / "runs"
    summary = json.loads((RESULTS / "summary" / "summary.json").read_text())
    runs = load_runs(run_dir)
    eval_start = params["calibration_days"] * DAY_S
    slow = [r["schedule"][0][0] for r in runs if r["schedule"] and r["seed"] == 0 and r["method"] == "adwin"
            and r["setting"]["load"] == params["main_load"] and r["setting"]["slo_scale"] == params["main_slo_scale"]]
    if (DATA / "trace" / "t.npy").exists():
        fig_trace(out)
    if slow:
        fig_timeline(out, run_dir, params, eval_start, slow[0])
    fig_tradeoff(out, summary, params)
    fig_sweeps(out, summary, params)
    fig_accuracy(out, runs)
    fig_decomposition(out, summary, params)
    fig_rescue(out, summary, params)
    print(sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
