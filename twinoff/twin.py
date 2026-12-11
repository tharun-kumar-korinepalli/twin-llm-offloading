import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from . import cmdp
from .system import noise_cdf


WAIT_POINTS = 8
NOISE_POINTS = 64
BINS = 48


@dataclass
class Estimate:
    lam: np.ndarray
    count: np.ndarray
    gsum: np.ndarray
    kappa_prefill: float
    kappa_decode: float
    rtt: np.ndarray
    rtt_key: object = None
    g_samples: list = None

    def total_rate(self):
        return float(self.lam.sum())


def aggregate(p, g, c, n_classes, p_max):
    count = np.zeros((n_classes, p_max + 1))
    gsum = np.zeros((n_classes, p_max + 1))
    for k in range(n_classes):
        sel = c == k
        count[k] = np.bincount(p[sel], minlength=p_max + 1)[: p_max + 1]
        gsum[k] = np.bincount(p[sel], weights=np.maximum(g[sel].astype(float) - 1.0, 0.0),
                              minlength=p_max + 1)[: p_max + 1]
    return count, gsum


@dataclass
class TwinPolicy:
    admit: np.ndarray
    levels: int
    kappa_prefill: float
    kappa_decode: float
    predicted_attainment: np.ndarray
    predicted_cost_per_request: float
    iterations: int
    converged: bool
    status: str
    seconds: float
    extra: dict = field(default_factory=dict)


class Twin:
    def __init__(self, system, target, tol=1e-6, max_iter=200, lp_tol=1e-9):
        self.s = system
        self.target = target
        self.tol = tol
        self.max_iter = max_iter
        self.lp_tol = lp_tol
        self.ps = np.arange(system.p_max + 1, dtype=float)
        self.cloud_base = system.cloud_ttft_base()[:, : system.p_max + 1]
        self.cloud_tpot = system.cloud_tpot_class()
        self.pre_cost = system.cloud_prefill_cost()[: system.p_max + 1]
        self.dec_cost = system.cloud_decode_cost()
        self.cache_key = None
        self.cache_value = None
        grid = (np.arange(NOISE_POINTS) + 0.5) / NOISE_POINTS
        self.cloud_nu = np.quantile(system.cloud_prefill_noise, grid)

    def cloud_meet_cached(self, est):
        if est.rtt_key is not None and est.rtt_key == self.cache_key:
            return self.cache_value
        value = self.cloud_meet(est.rtt, np.ones((self.s.n_classes, self.s.p_max + 1), dtype=bool))
        if est.rtt_key is not None:
            self.cache_key, self.cache_value = est.rtt_key, value
        return value

    def cloud_meet(self, rtt, used, chunk=256):
        s = self.s
        r = np.sort(np.asarray(rtt, dtype=float))
        nu = self.cloud_nu
        out = np.zeros((s.n_classes, s.p_max + 1))
        for k in range(s.n_classes):
            cols = np.flatnonzero(used[k])
            for lo in range(0, cols.size, chunk):
                sel = cols[lo:lo + chunk]
                slack = s.ttft_slo[k] - self.cloud_base[k, sel][:, None] * nu[None, :]
                out[k, sel] = (np.searchsorted(r, slack, side="right") / max(len(r), 1)).mean(axis=1)
            out[k] *= noise_cdf(s.cloud_decode_noise, s.tpot_slo[k] / self.cloud_tpot[k])
        return out

    def edge_meet(self, pre, tpot_next, k, rho=0.0, wait=0.0):
        s = self.s
        ttft_ok = noise_cdf(s.edge_prefill_noise, s.ttft_slo[k] / pre)
        if rho > 0.0 and wait > 0.0:
            busy = -(wait / rho) * np.log(1.0 - (np.arange(WAIT_POINTS) + 0.5) / WAIT_POINTS)
            delayed = np.mean([noise_cdf(s.edge_prefill_noise, max(s.ttft_slo[k] - x, 0.0) / pre) for x in busy], axis=0)
            ttft_ok = (1.0 - rho) * ttft_ok + rho * delayed
        tpot_ok = noise_cdf(s.edge_decode_noise, s.tpot_slo[k] / tpot_next)
        return ttft_ok * tpot_ok[:, None]

    def tables(self, est, levels, rho=0.0, wait=0.0):
        key = (levels, round(rho, 3), round(wait, 4))
        if getattr(self, "_tab_est", None) is est and self._tab_key == key:
            return self._tab_val
        self._tab_est, self._tab_key, self._tab_val = est, key, self._tables(est, levels, rho, wait)
        return self._tab_val

    def load(self, flow, tab):
        n = flow.shape[0]
        rho = min(float((flow * tab["pre0"][:n]).sum()), 0.95)
        second = float((flow * tab["pre02"][:n]).sum())
        return rho, second / (2.0 * (1.0 - rho))

    def _tables(self, est, levels, rho, wait):
        s = self.s
        K = s.n_classes
        cols = np.flatnonzero(est.count.sum(axis=0) > 0)
        pcl = self.cloud_meet_cached(est) if est.rtt_key is not None else self.cloud_meet(est.rtt, est.count > 0)
        pcl = pcl[:, cols]
        count, gsum = est.count[:, cols], est.gsum[:, cols]
        kc = count * self.pre_cost[cols][None, :] + gsum * self.dec_cost[:, None]
        tok = count * self.ps[cols][None, :] + gsum + count
        n_cls = count.sum(axis=1)
        pre = s.edge_prefill[: levels + 1][:, cols] * est.kappa_prefill
        nxt = np.minimum(np.arange(levels + 1) + 1, len(s.edge_tpot) - 1)
        tpot_next = s.edge_tpot[nxt] * est.kappa_decode / (1.0 - rho)
        J = 2 * K
        q = np.zeros((levels + 1, J))
        p_cl = np.zeros((levels + 1, J))
        p_e = np.zeros((levels + 1, J))
        k_cl = np.zeros((levels + 1, J))
        n = np.zeros((levels + 1, J))
        pre_sum = np.zeros((levels + 1, J))
        pre0_sum = np.zeros((levels + 1, J))
        pre02_sum = np.zeros((levels + 1, J))
        g_sum = np.zeros((levels + 1, J))
        t_sum = np.zeros((levels + 1, J))
        if BINS and cols.size > BINS:
            edges = np.unique(np.geomspace(1, s.p_max + 1, BINS + 1).astype(np.int64))
            keep, b = np.unique(np.searchsorted(edges, cols, side="right") - 1, return_inverse=True)
            total = count.sum(axis=0)
            rep = np.rint(np.bincount(b, weights=total * cols) / np.bincount(b, weights=total)).astype(np.int64)
            pre_rep = s.edge_prefill[: levels + 1][:, rep] * est.kappa_prefill
        for k in range(K):
            feas = pre <= s.ttft_slo[k]
            if BINS and cols.size > BINS:
                meet_e = self.edge_meet(pre_rep, tpot_next, k, rho, wait)[:, b]
            else:
                meet_e = self.edge_meet(pre, tpot_next, k, rho, wait)
            for e, mask in ((0, ~feas), (1, feas)):
                j = 2 * k + e
                w = mask * count[k][None, :]
                n[:, j] = w.sum(axis=1)
                p_cl[:, j] = (w * pcl[k][None, :]).sum(axis=1)
                p_e[:, j] = (w * meet_e).sum(axis=1)
                k_cl[:, j] = (mask * kc[k][None, :]).sum(axis=1)
                pre_sum[:, j] = (w * pre).sum(axis=1)
                pre0_sum[:, j] = (w * pre[0][None, :]).sum(axis=1)
                pre02_sum[:, j] = (w * pre[0][None, :] ** 2).sum(axis=1)
                g_sum[:, j] = (mask * gsum[k][None, :]).sum(axis=1)
                t_sum[:, j] = (mask * tok[k][None, :]).sum(axis=1)
                q[:, j] = n[:, j] / n_cls[k] if n_cls[k] > 0 else 0.0
        safe = np.where(n > 0, n, 1.0)
        return {"q": q, "p_cloud": p_cl / safe, "p_edge": p_e / safe, "k_cloud": k_cl / safe, "pre": pre_sum / safe, "pre0": pre0_sum / safe, "pre02": pre02_sum / safe, "stretch": 1.0 / (1.0 - rho),
                "g": g_sum / safe, "tok": t_sum / safe, "n": n}

    def build(self, est):
        started = time.perf_counter()
        s = self.s
        top = int(min(s.edge_tpot_cap(est.kappa_decode), s.edge_max_seqs))
        self._top = top
        tab = self.tables(est, top)
        best, best_key = None, None
        candidates = []
        for subset in itertools.product([False, True], repeat=s.n_classes):
            rule = self.rule(top, subset)
            levels = self.kv_levels(est, tab, top, rule)
            candidates.append(Candidate(rule[:levels], levels, 0, True, "rule"))
            candidates.extend(self.fixed_point(est, tab, top, rule))
        for cand in unique(candidates):
                att, cost = self.evaluate(est, cand.admit, cand.levels, tab)
                key = (self.score(att, est.lam), cost)
                if best is None or self.better(key, best_key):
                    best, best_key = (cand, att, cost), key
        cand, att, cost = best
        return TwinPolicy(admit=self.table(cand.admit), levels=cand.levels, kappa_prefill=est.kappa_prefill,
                          kappa_decode=est.kappa_decode, predicted_attainment=att, predicted_cost_per_request=cost,
                          iterations=cand.iterations, converged=cand.converged, status=cand.status,
                          seconds=time.perf_counter() - started)

    def score(self, att, lam):
        live = lam > 0
        return float(np.sum(lam[live] * np.minimum(att[live], self.target)) / lam[live].sum()) if live.any() else 0.0

    def better(self, key, ref):
        if key[0] > ref[0] + self.lp_tol:
            return True
        return abs(key[0] - ref[0]) <= self.lp_tol and key[1] < ref[1]

    def kv_levels(self, est, tab, top, admit):
        lam_type = est.lam[np.repeat(np.arange(self.s.n_classes), 2)]
        flow = tab["q"][:top] * lam_type[None, :] * admit
        wsum = flow.sum()
        tbar = float((flow * tab["tok"][:top]).sum() / wsum) if wsum > 0 else float(self.s.p_max + 1)
        return int(min(top, self.s.edge_kv // tbar))

    def rule(self, levels, subset):
        J = 2 * self.s.n_classes
        admit = np.zeros((levels, J))
        for k, on in enumerate(subset):
            if on:
                admit[:, 2 * k + 1] = 1.0
        return admit

    def mu(self, flow, tab, levels, tpot_e):
        mu = np.zeros(levels + 1)
        if levels == 0:
            return mu
        cum_w = np.cumsum(flow[:levels].sum(axis=1))
        cum_pre = np.cumsum((flow[:levels] * tab["pre"][:levels]).sum(axis=1))
        cum_g = np.cumsum((flow[:levels] * tab["g"][:levels]).sum(axis=1))
        for lvl in range(1, levels + 1):
            wl = cum_w[lvl - 1]
            if wl > 0:
                occ = (cum_pre[lvl - 1] + cum_g[lvl - 1] * tpot_e[lvl] * tab["stretch"]) / wl
            else:
                occ = float(tab["pre"][lvl - 1].max() + tab["g"][lvl - 1].max() * tpot_e[lvl] * tab["stretch"])
            mu[lvl] = lvl / occ
        return mu

    def problem(self, est, tab, levels, mu):
        K = self.s.n_classes
        type_class = np.repeat(np.arange(K), 2)
        rate = tab["q"][: levels + 1] * est.lam[type_class][None, :]
        return cmdp.Problem(rate=rate, p_edge=tab["p_edge"][:levels], p_cloud=tab["p_cloud"][: levels + 1],
                            k_cloud=tab["k_cloud"][: levels + 1], mu=mu, type_class=type_class, lam=est.lam,
                            target=self.target)

    def fixed_point(self, est, tab, top, init):
        s = self.s
        J = 2 * s.n_classes
        lam_type = est.lam[np.repeat(np.arange(s.n_classes), 2)]
        tpot_e = s.edge_tpot * est.kappa_decode
        flow = np.zeros((top + 1, J))
        flow[:top] = tab["q"][:top] * lam_type[None, :] * init
        seen = []
        for it in range(1, self.max_iter + 1):
            tab = self.tables(est, top, *self.load(flow, tab))
            wsum = flow.sum()
            tbar = float((flow * tab["tok"]).sum() / wsum) if wsum > 0 else float(s.p_max + 1)
            levels = int(min(top, s.edge_kv // tbar))
            mu = self.mu(flow, tab, levels, tpot_e)
            pr = self.problem(est, tab, levels, mu)
            try:
                sol = cmdp.solve(pr, self.lp_tol)
            except RuntimeError:
                if not seen:
                    seen.append(Candidate(self.fallback(levels, J), levels, it, False, "lp failed"))
                return seen
            admit = self.admission(sol, levels, J)
            repeat = any(c.levels == levels and np.allclose(c.admit, admit, atol=self.tol, rtol=0.0) for c in seen)
            if repeat:
                converged = seen[-1].levels == levels and np.allclose(seen[-1].admit, admit, atol=self.tol, rtol=0.0)
                seen[-1] = Candidate(seen[-1].admit, seen[-1].levels, it, converged, sol.status)
                return seen
            seen.append(Candidate(admit, levels, it, False, sol.status))
            flow = np.zeros((top + 1, J))
            flow[:levels] = sol.y[:levels, None] * pr.rate[:levels] * admit
        return seen

    def fallback(self, levels, J):
        return np.tile([0.0, 1.0], (levels, J // 2))

    def admission(self, sol, levels, J):
        out = np.zeros((levels, J))
        if levels == 0:
            return out
        a, live = sol.admission()
        default = np.tile([0.0, 1.0], J // 2)
        last = None
        for lvl in range(levels):
            if live[lvl]:
                last = a[lvl]
            out[lvl] = last if last is not None else default
        return out

    def table(self, admit):
        size = self.s.edge_max_seqs + 1
        out = np.zeros((size, admit.shape[1] if admit.ndim == 2 else 2 * self.s.n_classes))
        out[: admit.shape[0]] = admit
        return out.reshape(size, -1, 2)

    def evaluate(self, est, admit, levels, tab=None):
        s = self.s
        J = 2 * s.n_classes
        top = max(levels, getattr(self, "_top", levels))
        tab = tab if tab is not None else self.tables(est, top)
        a = np.asarray(admit, dtype=float).reshape(-1, J)[:levels]
        tpot_e = s.edge_tpot * est.kappa_decode
        rate = self.problem(est, tab, levels, np.zeros(levels + 1)).rate
        y = None
        mu = np.zeros(levels + 1)
        for _ in range(self.max_iter):
            flow = rate[:levels] * a if y is None else y[:levels, None] * rate[:levels] * a
            tab = self.tables(est, top, *self.load(flow, tab))
            rate = self.problem(est, tab, levels, np.zeros(levels + 1)).rate
            mu = self.mu(flow, tab, levels, tpot_e)
            y_new = cmdp.stationary((rate[:levels] * a).sum(axis=1), mu)
            done = y is not None and float(np.max(np.abs(y_new - y))) <= self.tol
            y = y_new
            if done:
                break
        pr = self.problem(est, tab, levels, mu)
        u = y[:levels, None] * a
        cost = float(sum(np.dot(rate[m], tab["k_cloud"][m] * (y[m] - u[m])) for m in range(levels)))
        cost += float(np.dot(rate[levels], tab["k_cloud"][levels])) * y[levels]
        total = est.total_rate()
        return cmdp.attainment(pr, y, u), cost / total if total > 0 else 0.0


def unique(candidates):
    out = []
    for c in candidates:
        if not any(o.levels == c.levels and o.admit.shape == c.admit.shape and np.array_equal(o.admit, c.admit)
                   for o in out):
            out.append(c)
    return out


@dataclass
class Candidate:
    admit: np.ndarray
    levels: int
    iterations: int
    converged: bool
    status: str


def edge_capacity(system, p, g, kappa=(1.0, 1.0)):
    pre_k, dec_k = kappa
    levels = min(system.edge_tpot_cap(dec_k), system.edge_max_seqs)
    tbar = float(np.mean(p.astype(float) + g.astype(float)))
    levels = int(min(levels, system.edge_kv // tbar))
    if levels <= 0:
        return 0.0, 0
    occ = float(np.mean(system.edge_prefill[0, p] * pre_k
                        + np.maximum(g.astype(float) - 1.0, 0.0) * system.edge_tpot[levels] * dec_k / levels))
    return 1.0 / occ, levels
