import math

import numpy as np

from . import rescue as rsc
from .detect import EmpiricalPit, ExponentialPit, Identity, Monitor, bonferroni
from .simulator import EDGE
from .twin import Estimate, aggregate


class CompletionLog:
    def __init__(self, n):
        self.t = np.empty(n)
        self.idx = np.empty(n, dtype=np.int64)
        self.kpre_sum = np.zeros(n + 1)
        self.kpre_cnt = np.zeros(n + 1)
        self.kdec_sum = np.zeros(n + 1)
        self.kdec_cnt = np.zeros(n + 1)
        self.n = 0

    def add(self, t, i, kpre, kdec):
        k = self.n
        self.t[k] = t
        self.idx[k] = i
        has_pre = not math.isnan(kpre)
        has_dec = not math.isnan(kdec)
        self.kpre_sum[k + 1] = self.kpre_sum[k] + (kpre if has_pre else 0.0)
        self.kpre_cnt[k + 1] = self.kpre_cnt[k] + has_pre
        self.kdec_sum[k + 1] = self.kdec_sum[k] + (kdec if has_dec else 0.0)
        self.kdec_cnt[k + 1] = self.kdec_cnt[k] + has_dec
        self.n = k + 1

    def since(self, start):
        if start == -math.inf:
            return 0
        return int(np.searchsorted(self.t[: self.n], start, side="left"))

    def mean_kappa(self, start, which):
        lo = self.since(start)
        s, c = (self.kpre_sum, self.kpre_cnt) if which == "pre" else (self.kdec_sum, self.kdec_cnt)
        cnt = c[self.n] - c[lo]
        return (s[self.n] - s[lo]) / cnt if cnt > 0 else None

    def indices(self, start):
        return self.idx[self.since(start): self.n]


class Controller:
    name = "base"

    def __init__(self, system, eval_start):
        self.sys = system
        self.eval_start = eval_start
        self.in_eval = False
        self.updates = []
        self.kappa = [1.0, 1.0]

    def start(self, sim):
        self.sim = sim
        w = sim.w
        self.t, self.p, self.g, self.c = w.t, w.p, w.g, w.c
        self.p_list, self.c_list, self.g_list = w.p.tolist(), w.c.tolist(), w.g.tolist()
        self.u_list = sim.d.policy.tolist()
        self.rec = sim.rec
        self.draws = sim.d
        self.log = CompletionLog(len(w))
        self.n_arr = 0
        self.prefill = self.sys.edge_prefill
        self.prefill_rows = [row.tolist() for row in self.prefill]
        self.ttft = self.sys.ttft_slo
        self.ttft_list = self.ttft.tolist()
        self._cap_key = None
        self._cap = 0

    def cap(self, kdec):
        if kdec != self._cap_key:
            self._cap_key = kdec
            self._cap = min(self.sys.edge_tpot_cap(kdec), self.sys.edge_max_seqs)
        return self._cap

    def feasible(self, m, i, kpre):
        return self.prefill_rows[m][self.p_list[i]] * kpre <= self.ttft_list[self.c_list[i]]

    def greedy(self, i, m, kpre, kdec):
        return m < self.cap(kdec) and self.feasible(m, i, kpre)

    def calibration_kappa(self):
        kp = self.log.mean_kappa(-math.inf, "pre")
        kd = self.log.mean_kappa(-math.inf, "dec")
        return (kp if kp is not None else 1.0), (kd if kd is not None else 1.0)

    def decide(self, i, now, m, kv):
        self.n_arr = i + 1
        if not self.in_eval and now >= self.eval_start:
            self.in_eval = True
            self.enter_eval(now)
        if not self.in_eval:
            kp, kd = self.calibration_kappa()
            return self.greedy(i, m, kp, kd)
        self.observe_arrival(i, now)
        return self.choose(i, now, m)

    def complete(self, i, now):
        r = self.rec
        self.log.add(now, i, r.kpre_obs[i], r.kdec_obs[i])
        if self.in_eval:
            self.observe_completion(i, now)

    def finish(self, now):
        pass

    def enter_eval(self, now):
        pass

    def observe_arrival(self, i, now):
        pass

    def observe_completion(self, i, now):
        pass

    def choose(self, i, now, m):
        raise NotImplementedError

    def summary(self):
        return {"method": self.name, "updates": self.updates}


class CloudOnly(Controller):
    name = "cloud_only"

    def choose(self, i, now, m):
        return False


class EdgeFirst(Controller):
    name = "edge_first"

    def choose(self, i, now, m):
        return True


class Windows:
    def __init__(self, ctrl):
        self.ctrl = ctrl

    def arrivals(self, start, now):
        t = self.ctrl.t[: self.ctrl.n_arr]
        lo = int(np.searchsorted(t, start, side="left"))
        return lo, self.ctrl.n_arr

    def estimate(self, now, arr_start, len_start, kpre_start, kdec_start, rtt_start, previous, cache_rtt=False):
        c = self.ctrl
        K = c.sys.n_classes
        lo, hi = self.arrivals(arr_start, now)
        span = now - float(c.t[lo]) if hi > lo else 0.0
        counts = np.bincount(np.asarray(c.c[lo:hi], dtype=np.int64), minlength=K)[:K].astype(float)
        lam = counts / span if span > 0 else (previous.lam if previous is not None else counts)
        count = np.zeros((K, c.sys.p_max + 1))
        gsum = np.zeros((K, c.sys.p_max + 1))
        g_samples = []
        for k in range(K):
            idx = c.log.indices(len_start[k])
            idx = idx[c.c[idx] == k]
            if idx.size == 0 and previous is not None:
                count[k], gsum[k] = previous.count[k], previous.gsum[k]
                g_samples.append(previous.g_samples[k] if previous.g_samples else np.zeros(0))
                continue
            g_samples.append(np.asarray(c.g[idx]))
            ck, gk = aggregate(np.asarray(c.p[idx], dtype=np.int64), np.asarray(c.g[idx]),
                               np.zeros(idx.size, dtype=np.int64), 1, c.sys.p_max)
            count[k], gsum[k] = ck[0], gk[0]
        kp = c.log.mean_kappa(kpre_start, "pre")
        kd = c.log.mean_kappa(kdec_start, "dec")
        kp = kp if kp is not None else (previous.kappa_prefill if previous is not None else 1.0)
        kd = kd if kd is not None else (previous.kappa_decode if previous is not None else 1.0)
        idx = c.log.indices(rtt_start)
        idx = idx[c.rec.place[idx] != EDGE]
        key = ("window", rtt_start, int(np.log2(idx.size)) if idx.size else -1) if cache_rtt else None
        if previous is not None and key is not None and previous.rtt_key == key:
            rtt = previous.rtt
        elif idx.size:
            rtt = np.asarray(c.draws.rtt[idx])
        elif previous is not None:
            rtt = previous.rtt
        else:
            rtt = np.asarray(c.draws.rtt[: c.n_arr])
        return Estimate(lam=lam, count=count, gsum=gsum, kappa_prefill=float(kp), kappa_decode=float(kd), rtt=rtt,
                        rtt_key=key, g_samples=g_samples)


class Greedy(Controller):
    name = "greedy"

    def __init__(self, system, eval_start, adwin_args, delta):
        super().__init__(system, eval_start)
        self.mon = {k: Monitor(k, adwin_args, bonferroni(delta, 2)) for k in ("kpre", "kdec")}

    def enter_eval(self, now):
        self.kappa = list(self.calibration_kappa())
        for key in self.mon:
            self.mon[key].reset(self.reference(key))

    def reference(self, key):
        col = self.rec.kpre_obs if key == "kpre" else self.rec.kdec_obs
        vals = np.asarray(col[self.log.indices(self.mon[key].window_start)])
        vals = vals[np.isfinite(vals)]
        return EmpiricalPit(vals) if vals.size else None

    def observe_completion(self, i, now):
        hit = []
        for pos, key, which, col in ((0, "kpre", "pre", self.rec.kpre_obs), (1, "kdec", "dec", self.rec.kdec_obs)):
            x = col[i]
            if math.isnan(x):
                continue
            if self.mon[key].add(now, x):
                hit.append(key)
            val = self.log.mean_kappa(self.mon[key].window_start, which)
            if val is not None:
                self.kappa[pos] = val
        for key in hit:
            self.mon[key].reset(self.reference(key))
        if hit:
            self.updates.append({"t": now, "kappa": list(self.kappa), "trigger": ",".join(hit)})

    def choose(self, i, now, m):
        return self.greedy(i, m, self.kappa[0], self.kappa[1])


class TwinController(Controller):
    name = "twin"

    def __init__(self, system, eval_start, twin):
        super().__init__(system, eval_start)
        self.twin = twin
        self.policy = None
        self.estimate = None
        self.windows = None
        self.set_rescue(None, 0.0)

    def set_rescue(self, mode, budget_fraction):
        self.rescue_mode = mode
        self.budget_fraction = float(budget_fraction)
        self.rescue_pending = False
        self.rescues = []

    def select_rescue(self, snapshot):
        if self.rescue_mode == "twin_truelen":
            lengths = rsc.TrueLength(snapshot.rest)
        else:
            lengths = rsc.LengthModel(self.estimate.g_samples)
        chosen, info = rsc.select(self.sys, self.estimate, lengths, snapshot, self.rescue_mode, self.budget_fraction)
        info["t"] = snapshot.now
        info["m"] = snapshot.m
        self.rescues.append(info)
        return chosen

    def summary(self):
        out = super().summary()
        out["rescues"] = self.rescues
        return out

    def start(self, sim):
        super().start(sim)
        self.windows = Windows(self)

    def install(self, now, est, trigger):
        pol = self.twin.build(est)
        self.estimate = est
        self.policy = pol
        self.admit_rows = pol.admit.tolist()
        self.updates.append({"t": now, "trigger": trigger, "levels": pol.levels,
                             "kappa_prefill": pol.kappa_prefill, "kappa_decode": pol.kappa_decode,
                             "lam": est.lam.tolist(), "predicted_attainment": pol.predicted_attainment.tolist(),
                             "predicted_cost_per_request": pol.predicted_cost_per_request,
                             "iterations": pol.iterations, "converged": pol.converged, "status": pol.status,
                             "seconds": pol.seconds})

    def enter_eval(self, now):
        K = self.sys.n_classes
        est = self.windows.estimate(now, -math.inf, [-math.inf] * K, -math.inf, -math.inf, -math.inf, None)
        self.install(now, est, "calibration")

    def choose(self, i, now, m):
        pol = self.policy
        if m >= pol.levels:
            return False
        e = 1 if self.feasible(m, i, pol.kappa_prefill) else 0
        return self.u_list[i] < self.admit_rows[m][self.c_list[i]][e]


class Static(TwinController):
    name = "static"


class Periodic(TwinController):
    name = "periodic"

    def __init__(self, system, eval_start, twin, period):
        super().__init__(system, eval_start, twin)
        self.period = float(period)
        self.next_update = math.inf

    def enter_eval(self, now):
        super().enter_eval(now)
        self.next_update = self.eval_start + self.period

    def choose(self, i, now, m):
        if now >= self.next_update:
            start = now - self.period
            K = self.sys.n_classes
            est = self.windows.estimate(now, start, [start] * K, start, start, start, self.estimate)
            self.install(now, est, "period")
            while self.next_update <= now:
                self.next_update += self.period
        return super().choose(i, now, m)


class Adaptive(TwinController):
    name = "adwin"

    def __init__(self, system, eval_start, twin, adwin_args, delta, rescue_mode=None, budget_fraction=0.0):
        super().__init__(system, eval_start, twin)
        self.set_rescue(rescue_mode, budget_fraction)
        K = system.n_classes
        names = ["interarrival"] + [f"class{k}" for k in range(K - 1)]
        names += [f"p{k}" for k in range(K)] + [f"g{k}" for k in range(K)] + ["kpre", "kdec", "rtt"]
        d = bonferroni(delta, len(names))
        self.mon = {name: Monitor(name, adwin_args, d) for name in names}
        self.class_names = [f"class{k}" for k in range(K - 1)]
        self.p_names = [f"p{k}" for k in range(K)]
        self.g_names = [f"g{k}" for k in range(K)]
        self.last_arrival = None
        self.pending = None

    def window_starts(self):
        K = self.sys.n_classes
        arr = max([self.mon["interarrival"].window_start] + [self.mon[f"class{k}"].window_start for k in range(K - 1)])
        lengths = [max(self.mon[f"p{k}"].window_start, self.mon[f"g{k}"].window_start) for k in range(K)]
        return arr, lengths, self.mon["kpre"].window_start, self.mon["kdec"].window_start, self.mon["rtt"].window_start

    def reference(self, name, now):
        est = self.estimate
        if name == "interarrival":
            return ExponentialPit(est.total_rate()) if est.total_rate() > 0 else None
        if name.startswith("class"):
            return Identity()
        if name[0] == "p":
            k = int(name[1:])
            start = max(self.mon[f"p{k}"].window_start, self.mon[f"g{k}"].window_start)
            lo, hi = self.windows.arrivals(start, now)
            vals = np.asarray(self.p[lo:hi])[np.asarray(self.c[lo:hi]) == k]
            return EmpiricalPit(vals) if vals.size else None
        if name[0] == "g":
            k = int(name[1:])
            idx = self.log.indices(max(self.mon[f"p{k}"].window_start, self.mon[f"g{k}"].window_start))
            vals = np.asarray(self.g[idx])[np.asarray(self.c[idx]) == k]
            return EmpiricalPit(vals) if vals.size else None
        if name in ("kpre", "kdec"):
            col = self.rec.kpre_obs if name == "kpre" else self.rec.kdec_obs
            vals = np.asarray(col[self.log.indices(self.mon[name].window_start)])
            vals = vals[np.isfinite(vals)]
            return EmpiricalPit(vals) if vals.size else None
        idx = self.log.indices(self.mon["rtt"].window_start)
        idx = idx[self.rec.place[idx] != EDGE]
        return EmpiricalPit(self.draws.rtt[idx]) if idx.size else EmpiricalPit(est.rtt)

    def reset_monitors(self, now, names):
        for name in names:
            self.mon[name].reset(self.reference(name, now))
            if name == "interarrival":
                self.last_arrival = None

    def enter_eval(self, now):
        super().enter_eval(now)
        self.reset_monitors(now, list(self.mon))

    def flag(self, name, now):
        if self.pending is None:
            self.pending = []
        self.pending.append(name)

    def observe_arrival(self, i, now):
        K = self.sys.n_classes
        k = self.c_list[i]
        if self.last_arrival is not None and self.mon["interarrival"].add(now, now - self.last_arrival):
            self.flag("interarrival", now)
        self.last_arrival = now
        for j in range(K - 1):
            if self.mon[self.class_names[j]].add(now, 1.0 if k == j else 0.0):
                self.flag(self.class_names[j], now)
        if self.mon[self.p_names[k]].add(now, self.p_list[i]):
            self.flag(self.p_names[k], now)

    def observe_completion(self, i, now):
        r = self.rec
        k = self.c_list[i]
        if self.mon[self.g_names[k]].add(now, self.g_list[i]):
            self.flag(self.g_names[k], now)
        if r.place[i] == EDGE:
            if not math.isnan(r.kpre_obs[i]) and self.mon["kpre"].add(now, r.kpre_obs[i]):
                self.flag("kpre", now)
            if not math.isnan(r.kdec_obs[i]) and self.mon["kdec"].add(now, r.kdec_obs[i]):
                self.flag("kdec", now)
        elif self.mon["rtt"].add(now, float(self.draws.rtt[i])):
            self.flag("rtt", now)

    def choose(self, i, now, m):
        if self.pending is not None:
            names = sorted(set(self.pending))
            self.pending = None
            arr, lengths, kpre_s, kdec_s, rtt_s = self.window_starts()
            est = self.windows.estimate(now, arr, lengths, kpre_s, kdec_s, rtt_s, self.estimate, cache_rtt=True)
            self.install(now, est, ",".join(names))
            self.reset_monitors(now, names)
            if self.rescue_mode is not None and {"kpre", "kdec"} & set(names):
                self.rescue_pending = True
        return super().choose(i, now, m)

    def summary(self):
        out = super().summary()
        out["detections"] = {k: v.detections for k, v in self.mon.items()}
        return out


class Oracle(TwinController):
    name = "oracle"

    def __init__(self, system, eval_start, twin, times, end, kappa_schedule, rescue_mode=None, budget_fraction=0.0):
        super().__init__(system, eval_start, twin)
        self.set_rescue(rescue_mode, budget_fraction)
        self.times = sorted(set(float(x) for x in times if eval_start <= x < end) | {float(eval_start)})
        self.end = end
        self.schedule = sorted(kappa_schedule)
        self.plan = []
        self.next_k = 0

    def kappa_mean(self, t0, t1):
        points = [t0] + [s for s, _, _ in self.schedule if t0 < s < t1] + [t1]
        acc = np.zeros(2)
        for a, b in zip(points[:-1], points[1:]):
            kp, kd = self.sim.kappa_at(a)
            acc += (b - a) * np.array([kp, kd])
        return acc / (t1 - t0)

    def start(self, sim):
        super().start(sim)
        K = self.sys.n_classes
        bounds = self.times + [self.end]
        for t0, t1 in zip(bounds[:-1], bounds[1:]):
            lo, hi = np.searchsorted(self.t, [t0, t1])
            if hi <= lo:
                continue
            counts = np.bincount(np.asarray(self.c[lo:hi], dtype=np.int64), minlength=K)[:K].astype(float)
            count, gsum = aggregate(np.asarray(self.p[lo:hi], dtype=np.int64), np.asarray(self.g[lo:hi]),
                                    np.asarray(self.c[lo:hi], dtype=np.int64), K, self.sys.p_max)
            kp, kd = self.kappa_mean(t0, t1)
            cs = np.asarray(self.c[lo:hi])
            gs = np.asarray(self.g[lo:hi])
            est = Estimate(lam=counts / (t1 - t0), count=count, gsum=gsum, kappa_prefill=float(kp),
                           kappa_decode=float(kd), rtt=np.asarray(self.draws.rtt[lo:hi]),
                           g_samples=[gs[cs == k] for k in range(K)])
            self.plan.append((t0, est))

    def enter_eval(self, now):
        self.advance(now)

    def advance(self, now):
        while self.next_k < len(self.plan) and self.plan[self.next_k][0] <= now:
            t0, est = self.plan[self.next_k]
            self.install(t0, est, "oracle")
            self.next_k += 1
            if self.rescue_mode is not None and t0 > self.eval_start:
                self.rescue_pending = True

    def choose(self, i, now, m):
        self.advance(now)
        return super().choose(i, now, m)
