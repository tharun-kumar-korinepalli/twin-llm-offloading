import json
from pathlib import Path

import numpy as np
import pandas as pd

from twinoff.config import REPORT, RESULTS, load_params
from twinoff.experiment import METHODS, Setting, run_key
from twinoff.simulator import EDGE
from twinoff.stats import bootstrap_ci, holm, paired_test

COMPARE = ("static", "periodic", "greedy", "oracle")
METRICS = ("goodput", "att_code", "att_chat", "below_code", "below_chat", "cost_per_1k", "edge_share",
           "forced_share", "migrated_share", "preempted_share", "stall_p99", "energy_kwh", "updates", "twin_seconds")
COHORTS = ("in_flight", "detection_delay", "recovery")


def method_order(methods):
    base = [m for m in METHODS if m in methods]
    return base + sorted(m for m in methods if m not in base)


def rows(run_dir):
    out = []
    for path in sorted(Path(run_dir).glob("*.json")):
        r = json.loads(path.read_text())
        m = r["metrics"]
        s = r["setting"]
        out.append({"load": s["load"], "slo_scale": s["slo_scale"], "slowdown": s["slowdown"], "method": r["method"],
                    "seed": r["seed"], "goodput": m["goodput_score"], "att_code": m["attainment"][0],
                    "att_chat": m["attainment"][1], "below_code": m["hours_below_target"][0],
                    "below_chat": m["hours_below_target"][1], "cost_per_1k": m["cost_usd_per_1k"],
                    "edge_share": m["edge_share"], "forced_share": m["forced_share"],
                    "migrated_share": m.get("migrated_share", float("nan")),
                    "preempted_share": m.get("preempted_share", float("nan")),
                    "stall_p99": m.get("stall_p99", float("nan")), "energy_kwh": m.get("edge_energy_kwh", float("nan")),
                    "updates": max(0, len(r["controller"].get("updates", [])) - (1 if "twin_accuracy" in r else 0)),
                    "twin_seconds": r.get("twin_seconds", 0.0), "seconds": r["seconds"], "run": r})
    return pd.DataFrame(out)


def describe(frame, params):
    table = []
    for (load, scale, slow, method), grp in frame.groupby(["load", "slo_scale", "slowdown", "method"]):
        row = {"load": load, "slo_scale": scale, "slowdown": bool(slow), "method": method, "seeds": len(grp)}
        for col in METRICS:
            mean, lo, hi = bootstrap_ci(grp[col], params["bootstrap_resamples"], params["confidence"])
            row[col] = {"mean": mean, "lo": lo, "hi": hi}
        table.append(row)
    return table


def pairs(methods):
    out = [("adwin", other) for other in COMPARE]
    for m in methods:
        if m.startswith("adwin_rescue_twin@"):
            frac = m.split("@")[1]
            out += [(m, f"adwin_rescue_{rule}@{frac}") for rule in ("all", "risk", "random", "lifo")]
    return out


def comparisons(frame):
    out = []
    for (load, scale, slow), grp in frame.groupby(["load", "slo_scale", "slowdown"]):
        tests = []
        for ours, other in pairs(set(grp.method)):
            base = grp[grp.method == ours].set_index("seed")
            ref = grp[grp.method == other].set_index("seed")
            seeds = base.index.intersection(ref.index)
            if len(seeds) < 2:
                continue
            for col in ("goodput", "cost_per_1k"):
                t = paired_test(base.loc[seeds, col], ref.loc[seeds, col])
                tests.append({"load": load, "slo_scale": scale, "slowdown": bool(slow), "method": ours,
                              "versus": other, "metric": col, **t})
        for t, adj in zip(tests, holm([t["p"] for t in tests]) if tests else []):
            t["p_holm"] = adj
        out.extend(tests)
    return out


def accuracy(frame):
    out = []
    for method in ("adwin", "oracle"):
        sub = frame[frame.method == method]
        pa, ra, w, pc, rc = [], [], [], [], []
        for run in sub.run:
            for a in run.get("twin_accuracy", []):
                if a["requests"] <= 0:
                    continue
                pa.append(a["predicted_attainment"])
                ra.append(a["realized_attainment"])
                w.append(a["requests"])
                pc.append(a["predicted_cost_per_request"])
                rc.append(a["realized_cost_per_request"])
        if not w:
            continue
        pa, ra, w, pc, rc = map(np.asarray, (pa, ra, w, pc, rc))
        err = np.abs(pa - ra)
        mae = [float(np.nansum(err[:, k] * w) / w[np.isfinite(err[:, k])].sum()) for k in range(pa.shape[1])]
        live = rc > 0
        rel = float(np.sum(np.abs(pc[live] - rc[live]) * w[live]) / np.sum(rc[live] * w[live])) if live.any() else 0.0
        out.append({"method": method, "intervals": int(len(w)), "attainment_mae": mae, "cost_relative_error": rel})
    return out


def detection(frame):
    out = []
    for run in frame[(frame.method == "adwin") & frame.slowdown].run:
        t0 = run["schedule"][0][0]
        det = run["controller"]["detections"]
        first = [t for key in ("kpre", "kdec") for t in det.get(key, []) if t >= t0]
        any_alarm = run.get("first_alarm_after_change")
        out.append({"load": run["setting"]["load"], "seed": run["seed"],
                    "delay_s": (min(first) - t0) if first else None,
                    "any_stream_delay_s": (any_alarm - t0) if any_alarm is not None else None})
    return out


def decomposition(frame, run_dir, bin_s):
    out = []
    slow_runs = frame[frame.slowdown]
    for _, row in slow_runs.iterrows():
        run = row.run
        s = run["setting"]
        slow_path = Path(run_dir) / f"{run_key(Setting(**s), run['method'], run['seed'])}.npz"
        base = Setting(s["load"], s["slo_scale"], False)
        base_path = Path(run_dir) / f"{run_key(base, run['method'], run['seed'])}.npz"
        if not slow_path.exists() or not base_path.exists():
            continue
        a, b = np.load(slow_path), np.load(base_path)
        if not np.array_equal(a["w_index"], b["w_index"]):
            continue
        t_c = run["change_time"]
        t_d = run["first_alarm_after_change"]
        end = t_c + 2 * bin_s
        t_d = end if t_d is None else min(t_d, end)
        t = a["w_t"]
        excess = (~a["w_meet"]).astype(float) - (~b["w_meet"]).astype(float)
        cohorts = {"in_flight": (t < t_c) & (a["w_done"] > t_c),
                   "detection_delay": (t >= t_c) & (t < t_d),
                   "recovery": (t >= t_d) & (t < min(t_d + bin_s, end))}
        item = {"load": s["load"], "slo_scale": s["slo_scale"], "method": run["method"], "seed": run["seed"],
                "detection_delay_s": t_d - t_c}
        for name, mask in cohorts.items():
            item[name] = float(excess[mask].sum())
            item[name + "_requests"] = int(mask.sum())
        on_edge = (a["w_place"] == EDGE) | (a["w_migrated"] & (a["w_t_migrate"] >= t_d))
        bound = (t < t_d) & (a["w_done"] > t_d) & on_edge
        item["rescue_bound"] = float(excess[bound].sum())
        out.append(item)
    return out


def decomposition_table(rows, params):
    table = []
    frame = pd.DataFrame(rows)
    if frame.empty:
        return table
    for (load, scale, method), grp in frame.groupby(["load", "slo_scale", "method"]):
        entry = {"load": load, "slo_scale": scale, "method": method, "seeds": len(grp)}
        for col in COHORTS + ("detection_delay_s", "rescue_bound"):
            mean, lo, hi = bootstrap_ci(grp[col], params["bootstrap_resamples"], params["confidence"])
            entry[col] = {"mean": mean, "lo": lo, "hi": hi}
        total = sum(entry[c]["mean"] for c in COHORTS)
        entry["share"] = {c: (entry[c]["mean"] / total if total > 0 else float("nan")) for c in COHORTS}
        table.append(entry)
    return table


def fmt(cell, digits=3):
    return f"{cell['mean']:.{digits}f} [{cell['lo']:.{digits}f}, {cell['hi']:.{digits}f}]"


def markdown(table, tests, acc, det, validation, decomp=()):
    lines = ["# Results", "", "Mean over seeds with 95% bootstrap intervals. Capped att. is the share of requests that",
             "meet their SLO, counting each class up to the 90% target (the paper's capped attainment).", ""]
    for key, grp in pd.DataFrame(table).groupby(["load", "slo_scale", "slowdown"]):
        lines += [f"## Load {key[0]:g}, SLO scale {key[1]:g}, edge slowdown {'yes' if key[2] else 'no'}", "",
                  "| Method | Capped att. | Code att. | Chat att. | Code hours < target | Chat hours < target "
                  "| USD per 1k req. | Edge share | Migrated | Preempted | Updates |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for method in method_order(set(grp.method)):
            r = grp[grp.method == method].iloc[0]
            lines.append(f"| {method} | {fmt(r.goodput)} | {fmt(r.att_code)} | {fmt(r.att_chat)} | "
                         f"{fmt(r.below_code, 2)} | {fmt(r.below_chat, 2)} | {fmt(r.cost_per_1k, 4)} | "
                         f"{fmt(r.edge_share)} | {r.migrated_share['mean']:.5f} | {r.preempted_share['mean']:.5f} | "
                         f"{r.updates['mean']:.1f} |")
        lines.append("")
    if tests:
        lines += ["## Paired tests (Wilcoxon signed-rank, Holm within each setting)", "",
                  "| Load | SLO scale | Slowdown | Method | Versus | Metric | Median diff. | p | p (Holm) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for t in tests:
            lines.append(f"| {t['load']:g} | {t['slo_scale']:g} | {'yes' if t['slowdown'] else 'no'} | {t['method']} "
                         f"| {t['versus']} "
                         f"| {t['metric']} | {t['median_diff']:.4g} | {t['p']:.3g} | {t['p_holm']:.3g} |")
        lines.append("")
    if acc:
        lines += ["## Twin prediction accuracy", "", "| Method | Intervals | Attainment MAE (code, chat) | "
                  "Cost relative error |", "|---|---|---|---|"]
        for a in acc:
            lines.append(f"| {a['method']} | {a['intervals']} | {a['attainment_mae'][0]:.4f}, "
                         f"{a['attainment_mae'][1]:.4f} | {a['cost_relative_error']:.4f} |")
        lines.append("")
    delays = [d["delay_s"] for d in det if d["delay_s"] is not None]
    any_delays = [d["any_stream_delay_s"] for d in det if d["any_stream_delay_s"] is not None]
    if det:
        lines += ["## Detection of the edge slowdown", "",
                  f"Slowdown streams (kpre, kdec): detected in {len(delays)} of {len(det)} runs, median delay "
                  f"{np.median(delays):.1f} s." if delays else "Slowdown streams: not detected.",
                  f"First alarm on any stream (t_d, the first rebuild): {len(any_delays)} of {len(det)} runs, "
                  f"median delay {np.median(any_delays):.1f} s." if any_delays else "No alarm after the change.", ""]
    if decomp:
        lines += ["## Post-change SLO deficit by cohort", "",
                  "Extra SLO misses caused by the edge slowdown, against the same method, seed and workload without it.",
                  "Rescue bound: extra misses of edge requests that still run at t_d, the most any rescue can recover.",
                  "", "| Load | Method | In flight | Detection delay | Recovery (first hour) | Delay (s) | Rescue bound |",
                  "|---|---|---|---|---|---|---|"]
        for d in decomp:
            lines.append(f"| {d['load']:g} | {d['method']} | {fmt(d['in_flight'], 1)} | "
                         f"{fmt(d['detection_delay'], 1)} | {fmt(d['recovery'], 1)} | "
                         f"{fmt(d['detection_delay_s'], 1)} | {fmt(d['rescue_bound'], 1)} |")
        lines.append("")
    if validation:
        lines += ["## Simulator validation against the real edge server", "", "```", json.dumps(validation, indent=2),
                  "```", ""]
    return "\n".join(lines)


def main():
    params = load_params()
    frame = rows(RESULTS / "runs")
    if frame.empty:
        raise SystemExit("no runs found in results/runs")
    table = describe(frame, params)
    tests = comparisons(frame)
    acc = accuracy(frame)
    det = detection(frame)
    vpath = RESULTS / "validation" / "validation.json"
    validation = json.loads(vpath.read_text()) if vpath.exists() else None
    decomp_rows = decomposition(frame, RESULTS / "runs", params["report_bin_s"])
    decomp = decomposition_table(decomp_rows, params)
    out = RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"table": table, "tests": tests, "twin_accuracy": acc,
                                                  "detection": det, "validation": validation,
                                                  "decomposition": decomp, "decomposition_runs": decomp_rows},
                                                 indent=2, default=float))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(markdown(table, tests, acc, det, validation, decomp))
    print(REPORT.read_text())


if __name__ == "__main__":
    main()
