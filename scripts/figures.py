import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from twinoff.config import DATA, FIGURES, RESULTS, load_params
from twinoff.experiment import Setting, run_key
from twinoff.trace import DAY_S, Trace

STYLE = {"static": ("#8c8c8c", "Static twin"), "periodic": ("#e69f00", "Periodic twin"),
         "adwin": ("#0072b2", "ADWIN twin"), "oracle": ("#000000", "Oracle twin"),
         "greedy": ("#009e73", "Greedy rule"), "edge_first": ("#cc79a7", "Edge first"),
         "cloud_only": ("#d55e00", "Cloud only")}
CLASS_NAMES = ("code", "chat")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
WIDTH = 3.5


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
    t = np.asarray(tr.t)
    c = np.asarray(tr.c)
    bins = np.arange(0, tr.duration + 3600, 3600)
    fig, ax = plt.subplots(figsize=(WIDTH, 1.6))
    for k, name in enumerate(CLASS_NAMES):
        counts, _ = np.histogram(t[c == k], bins=bins)
        ax.plot(bins[:-1] / DAY_S, counts / 3600.0, lw=0.9, label=name)
    ax.set_xlabel("Day of trace (UTC, from 12 May 2024)")
    ax.set_ylabel("Requests per second")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fig_trace.pdf")
    plt.close(fig)


def fig_timeline(out, run_dir, params, eval_start, slow_time):
    setting = Setting(params["main_load"], params["main_slo_scale"], True)
    seeds = range(params["seeds"])
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3.6), sharex=True)
    for method in ("static", "periodic", "adwin", "oracle", "greedy"):
        arrays = hourly(run_dir, setting, method, seeds)
        if not arrays:
            continue
        color, label = STYLE[method]
        meet = np.mean([a["meet"] for a in arrays], axis=0)
        count = np.mean([a["count"] for a in arrays], axis=0)
        cost = np.mean([a["cost"] for a in arrays], axis=0)
        x = eval_start / DAY_S + (np.arange(meet.shape[1]) + 0.5) / 24.0
        for k in range(2):
            rate = np.divide(meet[k], count[k], out=np.full(meet.shape[1], np.nan), where=count[k] > 0)
            axes[k].plot(x, rate, color=color, lw=0.8, label=label)
        axes[2].plot(x, cost, color=color, lw=0.8)
    for k in range(2):
        axes[k].axhline(params["attainment_target"], color="#555555", lw=0.6, ls=":")
        axes[k].set_ylabel(f"{CLASS_NAMES[k]} attainment")
    axes[2].set_ylabel("Cloud cost (USD/h)")
    axes[2].set_xlabel("Day of trace")
    for ax in axes:
        ax.axvline(slow_time / DAY_S, color="#555555", lw=0.6, ls="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_timeline.pdf")
    plt.close(fig)


def fig_tradeoff(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.8), sharey=True)
    for ax, slow in zip(axes, (False, True)):
        for row in summary["table"]:
            if row["slowdown"] != slow or row["load"] != summary["main_load"] or row["slo_scale"] != summary["main_scale"]:
                continue
            if row["method"] not in STYLE:
                continue
            color, label = STYLE[row["method"]]
            g, c = row["goodput"], row["cost_per_1k"]
            ax.errorbar(c["mean"], g["mean"], xerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]],
                        yerr=[[g["mean"] - g["lo"]], [g["hi"] - g["mean"]]], fmt="o", ms=3, color=color, lw=0.7,
                        label=label)
        ax.set_title("with edge slowdown" if slow else "no slowdown")
        ax.set_xlabel("USD per 1k requests")
    axes[0].set_ylabel("Goodput")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(out / "fig_tradeoff.pdf")
    plt.close(fig)


def fig_sweeps(out, summary, params):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 2.9), sharex="col")
    for col, (key, values, fixed_key, fixed) in enumerate(
            (("load", params["loads"], "slo_scale", params["main_slo_scale"]),
             ("slo_scale", params["slo_scales"], "load", params["main_load"]))):
        for method in ("static", "periodic", "adwin", "oracle", "greedy", "cloud_only"):
            pts = sorted((r[key], r) for r in summary["table"]
                         if r["method"] == method and not r["slowdown"] and r[fixed_key] == fixed and r[key] in values)
            if not pts:
                continue
            color, label = STYLE[method]
            xs = [p for p, _ in pts]
            axes[0, col].plot(xs, [r["goodput"]["mean"] for _, r in pts], marker="o", ms=2.5, lw=0.8, color=color,
                              label=label)
            axes[1, col].plot(xs, [r["cost_per_1k"]["mean"] for _, r in pts], marker="o", ms=2.5, lw=0.8,
                              color=color)
        axes[1, col].set_xscale("log", base=2)
        axes[1, col].set_xlabel("Offered load / edge capacity" if key == "load" else "SLO scale")
    axes[0, 0].set_ylabel("Goodput")
    axes[1, 0].set_ylabel("USD per 1k requests")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_sweeps.pdf")
    plt.close(fig)


def fig_accuracy(out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.8))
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
        if not pred:
            continue
        size = np.asarray(size, dtype=float)
        ax.scatter(pred, real, s=2 + 18 * size / size.max(), color=STYLE["adwin"][0], alpha=0.4, lw=0)
        ax.plot([0, 1], [0, 1], color="#555555", lw=0.6, ls=":")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"Predicted {CLASS_NAMES[k]} attainment")
        ax.set_ylabel("Realized")
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy.pdf")
    plt.close(fig)


def fig_decomposition(out, summary, params):
    rows = [d for d in summary.get("decomposition", []) if d["load"] == params["main_load"]
            and d["slo_scale"] == params["main_slo_scale"] and d["method"] != "static"]
    if not rows:
        return
    rank = {"greedy": 0, "adwin": 1, "oracle": 2}
    rows.sort(key=lambda d: (rank.get(d["method"], 3), d["method"]))
    names = [d["method"].replace("adwin_rescue_", "rescue ").replace("@", ", f=") for d in rows]
    fig, ax = plt.subplots(figsize=(WIDTH, 0.6 + 0.2 * len(rows)))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for key, color, label in (("in_flight", "#0072b2", "in flight at change"),
                              ("detection_delay", "#e69f00", "admitted before alarm"),
                              ("recovery", "#009e73", "first hour after alarm")):
        vals = np.array([d[key]["mean"] for d in rows])
        ax.barh(y, vals, left=left, color=color, label=label, height=0.7)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Extra SLO misses after the edge slowdown")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_decomposition.pdf")
    plt.close(fig)


def main():
    params = load_params()
    out = FIGURES
    out.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS / "runs"
    summary = json.loads((RESULTS / "summary" / "summary.json").read_text())
    summary["main_load"], summary["main_scale"] = params["main_load"], params["main_slo_scale"]
    runs = load_runs(run_dir)
    eval_start = params["calibration_days"] * DAY_S
    slow = [r["schedule"][0][0] for r in runs if r["schedule"]]
    if (DATA / "trace" / "t.npy").exists():
        fig_trace(out)
    if slow:
        fig_timeline(out, run_dir, params, eval_start, slow[0])
    fig_tradeoff(out, summary)
    fig_sweeps(out, summary, params)
    fig_accuracy(out, runs)
    fig_decomposition(out, summary, params)
    print(sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
