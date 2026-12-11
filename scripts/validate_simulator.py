import argparse
import asyncio
import json
import signal
import threading

import numpy as np
from scipy.stats import ks_2samp

from twinoff.bench import Server, replay
from twinoff.config import RESULTS
from twinoff.experiment import Context, Setting
from twinoff.simulator import EDGE, Simulator, Workload
from twinoff.twin import Estimate, aggregate
from measure_llm import background_process


class CappedEdge:
    def __init__(self, levels):
        self.levels = levels

    def start(self, sim):
        pass

    def decide(self, i, now, m, kv):
        return m < self.levels

    def complete(self, i, now):
        pass

    def finish(self, now):
        pass


def errors(real, sim):
    ok = np.isfinite(real) & np.isfinite(sim)
    real, sim = real[ok], sim[ok]
    ks = ks_2samp(real, sim)
    return {"n": int(ok.sum()), "real_median": float(np.median(real)), "sim_median": float(np.median(sim)),
            "real_p90": float(np.quantile(real, 0.9)), "sim_p90": float(np.quantile(sim, 0.9)),
            "median_abs_error": float(np.median(np.abs(real - sim))),
            "median_rel_error": float(np.median(np.abs(real - sim) / real)),
            "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue)}


def main():
    ctx = Context()
    p = ctx.params
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", type=float, default=p["main_load"])
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=p["validation_duration_s"])
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--slowdown-at", type=float)
    args = ap.parse_args()
    setting = Setting(args.load, p["main_slo_scale"], False)
    system = ctx.system(setting.slo_scale)
    full = ctx.workload(setting, args.seed)
    start = ctx.eval_start + args.offset
    lo, hi = np.searchsorted(full.t, [start, start + args.duration])
    w = Workload(full.t[lo:hi], full.p[lo:hi], full.g[lo:hi], full.c[lo:hi])
    draws = ctx.draws(system, w, setting, args.seed)
    top = int(min(system.edge_tpot_cap(1.0), system.edge_max_seqs))
    probe = Simulator(system, w, draws).run(CappedEdge(top))
    first = float(w.t[np.flatnonzero((probe.place == EDGE) & ~probe.migrated)[0]])
    change = None if args.slowdown_at is None else first + args.slowdown_at
    schedule = [] if change is None else [(change, *(float(x) for x in system.kappa_background))]
    rec = Simulator(system, w, draws, schedule).run(CappedEdge(top))
    edge = np.flatnonzero((rec.place == EDGE) & ~rec.migrated)
    if args.sim_only:
        print(json.dumps({"capacity_per_s": ctx.capacity, "levels": top, "requests": len(w), "edge_requests": int(edge.size),
                          "edge_rate_per_s": edge.size / args.duration,
                          "sim_ttft_median": float(np.nanmedian(rec.ttft[edge])),
                          "sim_tpot_median": float(np.nanmedian(rec.tpot[edge]))}, indent=2))
        return
    meta = ctx.edge.meta
    name = "validation" if change is None else "validation_slowdown"
    load = None if change is None else background_process()
    try:
        with Server(meta["model"], args.port, meta["max_model_len"], top,
                    RESULTS / name / "server.log", p["vllm_server_args"] + args.server_arg) as srv:
            timer = None
            if load is not None:
                timer = threading.Timer(change - float(w.t[edge[0]]), load.send_signal, (signal.SIGUSR1,))
                timer.start()
            timings = asyncio.run(replay(srv, w.t[edge], w.p[edge], w.g[edge], float(w.t[edge[0]])))
            if timer is not None:
                timer.cancel()
    finally:
        if load is not None:
            load.terminate()
            load.wait()
    real_ttft = np.array([x.ttft for x in timings])
    real_tpot = np.array([x.tpot for x in timings])
    sim_ttft, sim_tpot = rec.ttft[edge], rec.tpot[edge]
    c = w.c[edge]
    g = w.g[edge]
    real_meet = (real_ttft <= system.ttft_slo[c]) & ((g <= 1) | (real_tpot <= system.tpot_slo[c]))
    hybrid = rec.meet.copy()
    hybrid[edge] = real_meet
    K = system.n_classes
    count, gsum = aggregate(w.p, w.g, w.c, K, system.p_max)
    est = Estimate(lam=np.bincount(w.c, minlength=K)[:K] / args.duration, count=count, gsum=gsum,
                   kappa_prefill=1.0, kappa_decode=1.0, rtt=draws.rtt, g_samples=[w.g[w.c == k] for k in range(K)])
    twin = ctx.twin(system)
    admit_all = np.ones((top, 2 * K))
    twin_att, _ = twin.evaluate(est, admit_all, top)
    out = {"setting": {"load": args.load, "seed": args.seed, "start": start, "duration": args.duration,
                       "slowdown_at_s": args.slowdown_at},
           "twin_predicted_attainment": [float(x) for x in twin_att],
           "requests": int(hi - lo), "edge_requests": int(edge.size),
           "cloud_or_preempted_in_simulation": int(len(w) - edge.size),
           "attainment_real_edge_sim_cloud": [float(hybrid[w.c == k].mean()) for k in range(K)],
           "attainment_sim_all": [float(rec.meet[w.c == k].mean()) for k in range(K)],
           "ttft": errors(real_ttft, sim_ttft), "tpot": errors(real_tpot, sim_tpot),
           "attainment_real_edge_only": [float(real_meet[c == k].mean()) if (c == k).any() else None
                                         for k in range(K)],
           "attainment_sim_edge_only": [float(rec.meet[edge][c == k].mean()) if (c == k).any() else None
                                        for k in range(K)]}
    if change is not None:
        t_edge = w.t[edge]
        run = (t_edge < change) & (t_edge + np.nan_to_num(sim_ttft) + np.nan_to_num(sim_tpot) * np.maximum(g - 1, 0) > change)
        after = t_edge >= change
        out["in_flight_at_change"] = {"ttft": errors(real_ttft[run], sim_ttft[run]),
                                      "tpot": errors(real_tpot[run], sim_tpot[run])}
        out["after_change"] = {"ttft": errors(real_ttft[after], sim_ttft[after]),
                               "tpot": errors(real_tpot[after], sim_tpot[after]),
                               "attainment_real": [float(real_meet[after & (c == k)].mean()) if (after & (c == k)).any()
                                                   else None for k in range(K)],
                               "attainment_sim": [float(rec.meet[edge][after & (c == k)].mean())
                                                  if (after & (c == k)).any() else None for k in range(K)]}
    (RESULTS / name).mkdir(parents=True, exist_ok=True)
    (RESULTS / name / "validation.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(RESULTS / name / "per_request.npz", real_ttft=real_ttft, real_tpot=real_tpot,
                        sim_ttft=sim_ttft, sim_tpot=sim_tpot, c=c, g=g)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
