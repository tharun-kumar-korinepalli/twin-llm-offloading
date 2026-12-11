import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import controller as ctl
from .config import DATA, EDGE_DIR, PROFILES, load_params, service_classes
from .metrics import summarize, twin_accuracy, window
from .rescue import ABLATIONS, MODES
from .profile import LatencyProfile, RttSampler
from .simulator import Draws, Simulator, Workload
from .system import System
from .trace import DAY_S, Trace
from .twin import Twin, edge_capacity

METHODS = ("static", "periodic", "adwin", "oracle", "greedy", "edge_first", "cloud_only")
DEPENDENT = ("periodic", "oracle")


def rescue_methods(fractions):
    return tuple(f"adwin_rescue_{mode}@{f:g}" for mode in MODES for f in fractions)


def ablation_methods(fraction):
    return tuple(f"adwin_rescue_{mode}@{fraction:g}" for mode in ABLATIONS) + (f"oracle_rescue_twin@{fraction:g}",)


def parse_rescue(method):
    head, frac = method.split("@")
    return head.split("_rescue_", 1)[1], float(frac)


def is_dependent(method):
    return method in DEPENDENT or method.startswith("oracle_rescue_")


@dataclass(frozen=True)
class Setting:
    load: float
    slo_scale: float
    slowdown: bool

    def key(self):
        return f"L{self.load:g}_S{self.slo_scale:g}_D{int(self.slowdown)}"


class Context:
    def __init__(self, params=None, trace_dir=None, profiles_dir=None, trace=None):
        self.params = params or load_params()
        self.trace = trace if trace is not None else Trace.load(trace_dir or DATA / "trace")
        days = self.params.get("evaluation_days")
        if days:
            total = int(self.params["calibration_days"] + days)
            if total < self.trace.days:
                cut = self.trace.window(0.0, total * DAY_S)
                cut.meta["days"] = total
                self.trace = cut
        prof = Path(profiles_dir or PROFILES)
        self.p_max = int(np.max(self.trace.p))
        self.tokens_max = int(np.max(np.asarray(self.trace.p, dtype=np.int64) + np.asarray(self.trace.g)))
        self.edge = LatencyProfile(prof / EDGE_DIR, self.p_max)
        self.cloud = LatencyProfile(prof / "cloud", self.tokens_max)
        self.rtt = RttSampler(prof / "rtt.csv", self.params["rtt"]["interval_s"])
        self.eval_start = float(self.params["calibration_days"] * DAY_S)
        self.end = self.trace.duration
        self._systems = {}
        main = self.system(self.params["main_slo_scale"])
        self.capacity, self.capacity_levels = edge_capacity(main, np.asarray(self.trace.p), np.asarray(self.trace.g))
        if self.capacity <= 0:
            raise ValueError("edge cannot serve any request within the TPOT SLO at the main SLO scale")

    def system(self, scale):
        if scale not in self._systems:
            classes = service_classes(self.params, scale)
            hist = np.asarray(self.trace.t) < self.eval_start
            p, c = np.asarray(self.trace.p, dtype=np.int64)[hist], np.asarray(self.trace.c)[hist]
            prompts = [p[c == k] for k in range(len(classes))]
            self._systems[scale] = System.build(classes, self.edge, self.cloud, self.params["gpu_price_usd_per_hour"],
                                                self.params["attainment_target"], prompts, self.rtt.samples)
        return self._systems[scale]

    def twin(self, system):
        fp = self.params["fixed_point"]
        return Twin(system, self.params["attainment_target"], fp["tol"], fp["max_iter"], self.params["lp_tol"])

    def thinning(self, load):
        return min(1.0, load * self.capacity / self.trace.mean_rate())

    def slowdown_time(self, seed):
        bin_s = self.params["report_bin_s"]
        lo, hi = self.eval_start + bin_s, self.end - 2 * bin_s
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
        return float(rng.uniform(lo, hi))

    def schedule(self, system, setting, seed):
        if not setting.slowdown:
            return []
        kp, kd = system.kappa_background
        return [(self.slowdown_time(seed), float(kp), float(kd))]

    def workload(self, setting, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, round(setting.load * 1000), 1]))
        sub = self.trace.thin(self.thinning(setting.load), rng)
        return Workload(t=sub.t, p=sub.p.astype(np.int64), g=sub.g.astype(np.int64), c=sub.c.astype(np.int64))

    def draws(self, system, workload, setting, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, round(setting.load * 1000), 2]))
        return Draws.sample(system, workload, self.rtt, rng)


def make_controller(ctx, system, method, prior=None):
    p = ctx.params
    adwin = {k: v for k, v in p["adwin"].items() if k != "delta"}
    delta = p["adwin"]["delta"]
    es = ctx.eval_start
    if method == "static":
        return ctl.Static(system, es, ctx.twin(system))
    if method == "adwin":
        return ctl.Adaptive(system, es, ctx.twin(system), adwin, delta)
    if method == "periodic":
        n = max(1, len(prior["controller"]["updates"]))
        return ctl.Periodic(system, es, ctx.twin(system), (ctx.end - es) / n)
    if method == "oracle" or method.startswith("oracle_rescue_"):
        times = [u["t"] for u in prior["controller"]["updates"]]
        mode, frac = parse_rescue(method) if method != "oracle" else (None, 0.0)
        return ctl.Oracle(system, es, ctx.twin(system), times, ctx.end, prior["schedule"], rescue_mode=mode,
                          budget_fraction=frac)
    if method == "greedy":
        return ctl.Greedy(system, es, adwin, delta)
    if method == "edge_first":
        return ctl.EdgeFirst(system, es)
    if method == "cloud_only":
        return ctl.CloudOnly(system, es)
    if method.startswith("adwin_rescue_"):
        mode, frac = parse_rescue(method)
        return ctl.Adaptive(system, es, ctx.twin(system), adwin, delta, rescue_mode=mode, budget_fraction=frac)
    raise ValueError(method)


SLOWDOWN_TRIGGERS = {"kpre", "kdec", "period", "oracle"}


def run_once(ctx, setting, method, seed, prior=None):
    started = time.perf_counter()
    system = ctx.system(setting.slo_scale)
    workload = ctx.workload(setting, seed)
    draws = ctx.draws(system, workload, setting, seed)
    schedule = ctx.schedule(system, setting, seed)
    if (method == "oracle" or method.startswith("oracle_rescue_")) and setting.slowdown:
        prior = dict(prior)
        prior["controller"] = {"updates": prior["controller"]["updates"] + [{"t": schedule[0][0]}]}
    sim = Simulator(system, workload, draws, schedule, energy_from=ctx.eval_start)
    controller = make_controller(ctx, system, method, prior)
    rec = sim.run(controller)
    bin_s = ctx.params["report_bin_s"]
    metrics, hourly = summarize(rec, workload, system, ctx.eval_start, ctx.end, bin_s)
    metrics["edge_energy_kwh"] = sim.energy_j / 3.6e6 if system.edge_power is not None else float("nan")
    t_change = ctx.slowdown_time(seed)
    hourly.update(window(rec, workload, t_change - bin_s, t_change + 2 * bin_s))
    summary = controller.summary()
    alarms = [u["t"] for u in summary.get("updates", []) if u["t"] >= t_change
              and SLOWDOWN_TRIGGERS & set(str(u.get("trigger")).split(","))]
    any_alarms = [u["t"] for u in summary.get("updates", []) if u.get("trigger") not in (None, "calibration")
                  and u["t"] >= t_change]
    result = {"setting": asdict(setting), "method": method, "seed": seed, "metrics": metrics,
              "controller": summary, "schedule": schedule, "thinning": ctx.thinning(setting.load),
              "capacity_per_s": ctx.capacity, "capacity_levels": ctx.capacity_levels,
              "cloud_operating_concurrency": system.cloud_op.tolist(),
              "kappa_background": list(system.kappa_background), "change_time": t_change,
              "first_alarm_after_change": min(alarms) if alarms else None,
              "first_any_alarm_after_change": min(any_alarms) if any_alarms else None,
              "seconds": time.perf_counter() - started}
    if summary["updates"] and "predicted_attainment" in summary["updates"][0]:
        result["twin_accuracy"] = twin_accuracy(summary["updates"], rec, workload, system, ctx.end)
        result["twin_seconds"] = float(sum(u["seconds"] for u in summary["updates"]))
    return result, hourly


def run_key(setting, method, seed):
    return f"{setting.key()}_{method}_s{seed}"


def save(result, hourly, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = run_key(Setting(**result["setting"]), result["method"], result["seed"])
    (out_dir / f"{key}.json").write_text(json.dumps(result, default=float))
    np.savez_compressed(out_dir / f"{key}.npz", **hourly)


def load(out_dir, setting, method, seed):
    path = Path(out_dir) / f"{run_key(setting, method, seed)}.json"
    return json.loads(path.read_text()) if path.exists() else None
