import argparse
import json

from twinoff.config import PROFILES, ROOT, load_params

FREE_RULES = ("random", "lifo")


def edge_dir(name):
    return PROFILES / (f"edge_{name}" if name else "edge")


def result_dir(name):
    return ROOT / "results" / name if name else ROOT / "results"


def pick(table, method, load, scale, slowdown):
    for r in table:
        if r["method"] == method and r["load"] == load and r["slo_scale"] == scale and bool(r["slowdown"]) == slowdown:
            return r
    return None


def first_run(name, load, scale):
    runs = sorted((result_dir(name) / "runs").glob("*.json"))
    for p in runs:
        r = json.loads(p.read_text())
        if r["setting"]["load"] == load and r["setting"]["slo_scale"] == scale:
            return r
    return None


def summarize(label, name, params):
    load, scale, frac = params["main_load"], params["main_slo_scale"], params["ablation_budget_fraction"]
    meta = json.loads((edge_dir(name) / "meta.json").read_text())
    summary = json.loads((result_dir(name) / "summary" / "summary.json").read_text())
    table = summary["table"]
    run = first_run(name, load, scale)
    row = {"label": label, "gpu": meta["gpu_name"], "memory_gib": meta["gpu_memory_mib"] / 1024.0,
           "kv_tokens": meta["kv_cache_tokens"], "levels": max(meta["running"]),
           "server_args": meta.get("server_args", []),
           "capacity_per_s": run["capacity_per_s"] if run else None}
    for key, method in (("adwin", "adwin"), ("greedy", "greedy"), ("oracle", "oracle"),
                        ("rescue_twin", f"adwin_rescue_twin@{frac:g}")):
        r = pick(table, method, load, scale, True)
        row[key] = r["goodput"]["mean"] if r else None
        row[key + "_cost"] = r["cost_per_1k"]["mean"] if r else None
    free = [pick(table, f"adwin_rescue_{m}@{frac:g}", load, scale, True) for m in FREE_RULES]
    free = [r for r in free if r is not None]
    best = max(free, key=lambda r: r["goodput"]["mean"]) if free else None
    row["best_free"] = best["goodput"]["mean"] if best else None
    row["best_free_method"] = best["method"] if best else None
    shares = [d for d in summary.get("decomposition", []) if d["method"] == "adwin" and d["load"] == load
              and d["slo_scale"] == scale]
    row["shares"] = shares[0]["share"] if shares else None
    return row


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def latex(rows):
    lines = []
    for r in rows:
        s = r["shares"] or {}
        lines.append(f"{r['label']} & {r['kv_tokens']:,} & {r['levels']} & "
                     f"{'--' if r['capacity_per_s'] is None else format(r['capacity_per_s'], '.2f')} & "
                     f"{pct(s.get('in_flight'))} & {pct(s.get('detection_delay'))} & {pct(r['adwin'])} & "
                     f"{pct(r['rescue_twin'])} & {pct(r['best_free'])} & {pct(r['greedy'])} \\\\")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", action="append", required=True,
                    help="label=name, where name is the TWINOFF_EDGE value; an empty name means the default edge")
    args = ap.parse_args()
    params = load_params()
    rows = []
    for item in args.edge:
        label, _, name = item.partition("=")
        rows.append(summarize(label, name.strip(), params))
    out = ROOT / "results" / "edges"
    out.mkdir(parents=True, exist_ok=True)
    (out / "edges.json").write_text(json.dumps(rows, indent=2))
    (out / "edges_table.tex").write_text(latex(rows) + "\n")
    print(json.dumps(rows, indent=2))
    print(latex(rows))


if __name__ == "__main__":
    main()
