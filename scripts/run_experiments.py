import argparse
import time

from twinoff.config import RESULTS
from twinoff.experiment import (METHODS, Context, Setting, ablation_methods, is_dependent, load, rescue_methods,
                                run_once, save)

RESCUE_BASE = ("adwin", "static", "oracle", "greedy")


def stages(params):
    L, S = params["main_load"], params["main_slo_scale"]
    rescue = RESCUE_BASE + rescue_methods(params["rescue_budget_fractions"])
    ablation = ("adwin", "oracle") + ablation_methods(params["ablation_budget_fraction"])
    return {"main": ([Setting(L, S, False), Setting(L, S, True)], METHODS),
            "load": ([Setting(x, S, False) for x in params["loads"]], METHODS),
            "scale": ([Setting(L, x, False) for x in params["slo_scales"]], METHODS),
            "rescue": ([Setting(x, S, slow) for x in params["loads"] for slow in (True, False)], rescue),
            "ablation": ([Setting(L, S, True), Setting(L, S, False)], ablation)}


def jobs(params, stage, seeds):
    plan = {}
    for name, (settings, methods) in stages(params).items():
        if stage not in ("all", name):
            continue
        for s in settings:
            plan.setdefault(s, [])
            for m in methods:
                if m not in plan[s]:
                    plan[s].append(m)
    out = []
    for s, methods in plan.items():
        ordered = ["adwin"] + [m for m in methods if m != "adwin"]
        out.extend((s, seed, ordered) for seed in range(seeds))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["main", "load", "scale", "rescue", "ablation", "all"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--out", default=str(RESULTS / "runs"))
    args = ap.parse_args()
    ctx = Context()
    seeds = args.seeds if args.seeds is not None else ctx.params["seeds"]
    k, n = (int(x) for x in args.shard.split("/"))
    for j, (setting, seed, methods) in enumerate(jobs(ctx.params, args.stage, seeds)):
        if j % n != k:
            continue
        for method in methods:
            if load(args.out, setting, method, seed) is not None:
                continue
            prior = load(args.out, setting, "adwin", seed) if is_dependent(method) else None
            started = time.perf_counter()
            result, hourly = run_once(ctx, setting, method, seed, prior)
            save(result, hourly, args.out)
            m = result["metrics"]
            print(f"{setting.key()} s{seed} {method:24s} attainment={['%.3f' % a for a in m['attainment']]} "
                  f"cost/1k={m['cost_usd_per_1k']:.4f} {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
