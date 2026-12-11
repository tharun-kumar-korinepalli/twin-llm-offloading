import heapq
import math
from dataclasses import dataclass

import numpy as np

EDGE, CLOUD, FORCED = 0, 1, 2
INF = math.inf


@dataclass
class Workload:
    t: np.ndarray
    p: np.ndarray
    g: np.ndarray
    c: np.ndarray

    def __len__(self):
        return len(self.t)


@dataclass
class Draws:
    edge_prefill: np.ndarray
    edge_decode: np.ndarray
    cloud_prefill: np.ndarray
    cloud_decode: np.ndarray
    rtt: np.ndarray
    policy: np.ndarray

    @classmethod
    def sample(cls, system, workload, rtt_sampler, rng):
        n = len(workload)
        streams = rng.spawn(6)
        pick = lambda pool, r: pool[r.integers(0, len(pool), size=n)]
        return cls(edge_prefill=pick(system.edge_prefill_noise, streams[0]),
                   edge_decode=pick(system.edge_decode_noise, streams[1]),
                   cloud_prefill=pick(system.cloud_prefill_noise, streams[2]),
                   cloud_decode=pick(system.cloud_decode_noise, streams[3]),
                   rtt=rtt_sampler.sample(workload.t, streams[4]),
                   policy=streams[5].random(n))


@dataclass
class Records:
    place: np.ndarray
    ttft: np.ndarray
    tpot: np.ndarray
    meet: np.ndarray
    cost: np.ndarray
    m_arrival: np.ndarray
    kpre_obs: np.ndarray
    kdec_obs: np.ndarray
    t_done: np.ndarray
    migrated: np.ndarray
    preempted: np.ndarray
    stall: np.ndarray
    t_migrate: np.ndarray

    @classmethod
    def empty(cls, n):
        nan = lambda: np.full(n, np.nan)
        return cls(place=np.full(n, -1, dtype=np.int8), ttft=nan(), tpot=nan(), meet=np.zeros(n, dtype=bool),
                   cost=np.zeros(n), m_arrival=np.zeros(n, dtype=np.int32), kpre_obs=nan(), kdec_obs=nan(),
                   t_done=nan(), migrated=np.zeros(n, dtype=bool), preempted=np.zeros(n, dtype=bool),
                   stall=nan(), t_migrate=nan())


@dataclass
class Snapshot:
    now: float
    m: int
    kv: float
    idx: np.ndarray
    c: np.ndarray
    p: np.ndarray
    tokens: np.ndarray
    elapsed: np.ndarray
    ttft: np.ndarray
    rest: np.ndarray = None


class Simulator:
    def __init__(self, system, workload, draws, kappa_schedule=(), energy_from=-INF):
        self.sys = system
        self.w = workload
        self.d = draws
        self.schedule = sorted(kappa_schedule)
        self.rec = Records.empty(len(workload))
        self.energy_from = energy_from
        self.energy_j = 0.0

    def kappa_at(self, time):
        kp, kd = 1.0, 1.0
        for start, a, b in self.schedule:
            if start <= time:
                kp, kd = a, b
        return kp, kd

    def run(self, controller):
        s, w, d, rec = self.sys, self.w, self.d, self.rec
        t_arr, p_arr, g_arr, c_arr = w.t.tolist(), w.p.tolist(), w.g.tolist(), w.c.tolist()
        nu_pre, nu_dec = d.edge_prefill.tolist(), d.edge_decode.tolist()
        nu_cpre, nu_cdec, rtt = d.cloud_prefill.tolist(), d.cloud_decode.tolist(), d.rtt.tolist()
        prefill_e = [row.tolist() for row in s.edge_prefill]
        tpot_e = s.edge_tpot.tolist()
        power = s.edge_power.tolist() if s.edge_power is not None else None
        ttft_slo, tpot_slo = s.ttft_slo.tolist(), s.tpot_slo.tolist()
        cloud_base = [row.tolist() for row in s.cloud_ttft_base()]
        cloud_tpot = s.cloud_tpot_class().tolist()
        pre_cost, dec_cost = s.cloud_prefill_cost().tolist(), s.cloud_decode_cost().tolist()
        kv_cap, max_seqs = s.edge_kv, s.edge_max_seqs
        n = len(w)
        controller.start(self)
        pre_heap, dec_heap, cloud_heap = [], [], []
        first_time = [0.0] * n
        first_w = [0.0] * n
        v_start = [0.0] * n
        alive = bytearray(n)
        decoding = bytearray(n)
        order = []
        changes = list(self.schedule)
        st = {"k_pre": 1.0, "k_dec": 1.0, "m": 0, "P": 0.0, "A": 0.0, "B": 0.0, "v": 0.0, "w": 0.0, "nd": 0, "busy": -INF}
        ttft_of = [0.0] * n
        tpot_of = [0.0] * n
        ci = 0
        ai = 0
        now = t_arr[0] if n else 0.0
        energy_from = self.energy_from

        def kv_now():
            return st["P"] + st["A"] * st["v"] - st["B"]

        def leave(i):
            alive[i] = 0
            st["m"] -= 1
            st["P"] -= p_arr[i]
            if decoding[i]:
                decoding[i] = 0
                st["nd"] -= 1
                if st["nd"] == 0:
                    st["A"], st["B"] = 0.0, 0.0
                else:
                    st["A"] -= 1.0 / nu_dec[i]
                    st["B"] -= v_start[i] / nu_dec[i]

        def finish_edge(i, time):
            leave(i)
            gi = g_arr[i]
            rec.meet[i] = ttft_of[i] <= ttft_slo[c_arr[i]] and (gi <= 1 or tpot_of[i] <= tpot_slo[c_arr[i]])
            rec.t_done[i] = time
            controller.complete(i, time)

        def to_cloud(i, time, forced_by_kv):
            ci_ = c_arr[i]
            pi, gi = p_arr[i], g_arr[i]
            was_decoding = decoding[i]
            if was_decoding:
                made = 1 + min(int((st["v"] - v_start[i]) / nu_dec[i]), gi - 2)
            else:
                made = 0
            leave(i)
            rec.migrated[i] = True
            rec.preempted[i] = forced_by_kv
            rec.t_migrate[i] = time
            tpot = cloud_tpot[ci_] * nu_cdec[i]
            stall = rtt[i] + cloud_base[ci_][pi + made] * nu_cpre[i]
            if made == 0:
                ttft = time - t_arr[i] + stall
                ttft_of[i] = ttft
                rec.ttft[i] = ttft
                t_fin = time + stall + max(gi - 1, 0) * tpot
                rec.tpot[i] = tpot if gi > 1 else np.nan
                tpot_i = tpot
                rest = max(gi - 1, 0)
            else:
                rec.stall[i] = stall
                rest = gi - made
                t_fin = time + stall + (rest - 1) * tpot
                tpot_i = (t_fin - first_time[i]) / (gi - 1)
                rec.tpot[i] = tpot_i
                rest = rest - 1
            rec.meet[i] = ttft_of[i] <= ttft_slo[ci_] and (gi <= 1 or tpot_i <= tpot_slo[ci_])
            rec.cost[i] = pre_cost[pi + made] * nu_cpre[i] + rest * dec_cost[ci_] * nu_cdec[i]
            heapq.heappush(cloud_heap, (t_fin, i))

        def snapshot(time):
            ids = [i for i in order if alive[i] and decoding[i]]
            idx = np.array(ids, dtype=np.int64)
            tokens = np.array([1 + min(int((st["v"] - v_start[i]) / nu_dec[i]), g_arr[i] - 2) for i in ids],
                              dtype=np.int64)
            return Snapshot(now=time, m=st["m"], kv=kv_now(), idx=idx, c=w.c[idx], p=w.p[idx], tokens=tokens,
                            elapsed=np.array([time - first_time[i] for i in ids]),
                            ttft=np.array([ttft_of[i] for i in ids]),
                            rest=np.array([g_arr[i] for i in ids], dtype=np.int64) - tokens)

        def rescue(time):
            if getattr(controller, "rescue_pending", False):
                controller.rescue_pending = False
                for i in controller.select_rescue(snapshot(time)):
                    if alive[i] and decoding[i]:
                        to_cloud(int(i), time, False)

        def clean(heap):
            while heap and not alive[heap[0][1]]:
                heapq.heappop(heap)

        while True:
            clean(pre_heap)
            clean(dec_heap)
            m = st["m"]
            ta = t_arr[ai] if ai < n else INF
            tp = pre_heap[0][0] if pre_heap else INF
            tc = cloud_heap[0][0] if cloud_heap else INF
            tk = changes[ci][0] if ci < len(changes) else INF
            scale = tpot_e[m if m > 0 else 1] * st["k_dec"]
            free = max(now, st["busy"])
            td = free + (dec_heap[0][0] - st["v"]) * scale if dec_heap else INF
            tfull = INF
            if st["nd"] > 0:
                v_full = (kv_cap - st["P"] + st["B"]) / st["A"]
                tfull = free + max(v_full - st["v"], 0.0) * scale
            nxt = min(ta, tp, tc, tk, td, tfull)
            if nxt == INF:
                break
            if nxt > now:
                dt = nxt - now
                active = max(nxt - max(now, st["busy"]), 0.0)
                st["v"] += active / scale
                st["w"] += active / tpot_e[m if m > 0 else 1]
                if power is not None and now >= energy_from:
                    self.energy_j += power[m] * dt
                now = nxt
            if nxt == tk:
                _, st["k_pre"], st["k_dec"] = changes[ci]
                ci += 1
            elif nxt == tfull:
                victim = next(i for i in reversed(order) if alive[i])
                to_cloud(victim, now, True)
                order = [i for i in order if alive[i]]
            elif nxt == td:
                target, i = heapq.heappop(dec_heap)
                st["v"] = target
                gi = g_arr[i]
                tp_i = (now - first_time[i]) / (gi - 1)
                tpot_of[i] = tp_i
                rec.tpot[i] = tp_i
                rec.kdec_obs[i] = (st["w"] - first_w[i]) / (gi - 1)
                finish_edge(i, now)
                rescue(now)
            elif nxt == tp:
                _, i = heapq.heappop(pre_heap)
                tt_i = now - t_arr[i]
                ttft_of[i] = tt_i
                rec.ttft[i] = tt_i
                first_time[i] = now
                first_w[i] = st["w"]
                gi = g_arr[i]
                if gi <= 1:
                    finish_edge(i, now)
                else:
                    decoding[i] = 1
                    st["nd"] += 1
                    v_start[i] = st["v"]
                    st["A"] += 1.0 / nu_dec[i]
                    st["B"] += st["v"] / nu_dec[i]
                    heapq.heappush(dec_heap, (st["v"] + (gi - 1) * nu_dec[i], i))
            elif nxt == tc:
                _, i = heapq.heappop(cloud_heap)
                rec.t_done[i] = now
                controller.complete(i, now)
                rescue(now)
            else:
                i = ai
                ai += 1
                ci_ = c_arr[i]
                pi, gi = p_arr[i], g_arr[i]
                rec.m_arrival[i] = m
                want = controller.decide(i, now, m, kv_now())
                fits = m < max_seqs and kv_now() + pi <= kv_cap
                if want and fits:
                    base = prefill_e[m][pi]
                    dur = base * st["k_pre"] * nu_pre[i]
                    rec.kpre_obs[i] = dur / base
                    rec.place[i] = EDGE
                    alive[i] = 1
                    st["m"] += 1
                    st["P"] += pi
                    order.append(i)
                    if len(order) > 4 * max_seqs:
                        order = [j for j in order if alive[j]]
                    begin = max(now, st["busy"])
                    st["busy"] = begin + prefill_e[0][pi] * st["k_pre"] * nu_pre[i]
                    heapq.heappush(pre_heap, (begin + dur, i))
                else:
                    rec.place[i] = FORCED if want else CLOUD
                    ttft = rtt[i] + cloud_base[ci_][pi] * nu_cpre[i]
                    tpot = cloud_tpot[ci_] * nu_cdec[i]
                    rec.ttft[i] = ttft
                    rec.tpot[i] = tpot if gi > 1 else np.nan
                    rec.meet[i] = ttft <= ttft_slo[ci_] and (gi <= 1 or tpot <= tpot_slo[ci_])
                    rec.cost[i] = pre_cost[pi] * nu_cpre[i] + max(gi - 1, 0) * dec_cost[ci_] * nu_cdec[i]
                    heapq.heappush(cloud_heap, (now + ttft + max(gi - 1, 0) * tpot, i))
                rescue(now)
        controller.finish(now)
        return rec
