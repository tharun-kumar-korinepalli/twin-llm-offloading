import numpy as np

MODES = ("twin", "all", "risk")
ABLATIONS = ("twin_nofree", "twin_truelen", "random", "lifo")


class LengthModel:
    def __init__(self, samples):
        self.g = [np.sort(np.asarray(x, dtype=float)) for x in samples]

    def _counts(self, c, k, upper):
        G = self.g[c]
        below_k = np.searchsorted(G, k, side="right")
        below_u = np.searchsorted(G, upper, side="right")
        return len(G) - below_k, below_u - below_k

    def residual_cdf(self, c, k, x):
        out = np.zeros(len(k))
        for cls in np.unique(c):
            sel = c == cls
            above, within = self._counts(int(cls), k[sel], k[sel] + np.floor(x[sel]))
            known = above > 0
            res = np.where(np.floor(x[sel]) >= 1.0, 1.0, 0.0)
            res[known] = within[known] / above[known]
            out[sel] = np.clip(res, 0.0, 1.0)
        return out

    def residual_mean(self, c, k):
        out = np.ones(len(k))
        for cls in np.unique(c):
            G = self.g[int(cls)]
            sel = np.flatnonzero(c == cls)
            for j in sel:
                tail = G[np.searchsorted(G, k[j], side="right"):]
                out[j] = float(tail.mean() - k[j]) if tail.size else 1.0
        return out


class TrueLength:
    def __init__(self, rest):
        self.rest = np.asarray(rest, dtype=float)

    def residual_mean(self, c, k):
        return self.rest.copy()


def prob_linear(lengths, c, k, a, b):
    if isinstance(lengths, TrueLength):
        return (a * lengths.rest <= b).astype(float)
    out = np.zeros(len(k))
    pos, neg, zero = a > 0, a < 0, a == 0
    if pos.any():
        out[pos] = lengths.residual_cdf(c[pos], k[pos], b[pos] / a[pos])
    if neg.any():
        threshold = np.ceil(b[neg] / a[neg])
        out[neg] = 1.0 - lengths.residual_cdf(c[neg], k[neg], threshold - 1.0)
    out[zero] = (b[zero] >= 0).astype(float)
    return out


class Scorer:
    def __init__(self, system, estimate, lengths, snapshot):
        s = system
        self.snap = snapshot
        self.lengths = lengths
        c, p, k = snapshot.c, snapshot.p, snapshot.tokens
        self.c, self.k = c, k
        self.S = s.tpot_slo[c]
        self.e = snapshot.elapsed
        self.tpot_edge = s.edge_tpot * estimate.kappa_decode
        rtt = float(np.mean(estimate.rtt)) if len(estimate.rtt) else 0.0
        base = s.cloud_ttft_base()
        self.stall = rtt + base[c, p + k]
        self.tau_c = s.cloud_tpot_class()[c]
        self.mean_rest = lengths.residual_mean(c, k)
        self.cost = s.cloud_prefill_cost()[p + k] + np.maximum(self.mean_rest - 1.0, 0.0) * s.cloud_decode_cost()[c]
        self.candidate = snapshot.ttft <= s.ttft_slo[c]
        self.p_rescue = prob_linear(lengths, c, k, self.tau_c - self.S,
                                    self.S * (k - 1) - self.e - self.stall + self.tau_c)

    def tau(self, level):
        return self.tpot_edge[min(max(int(level), 1), len(self.tpot_edge) - 1)]

    def p_stay(self, level):
        tau = np.full(len(self.k), self.tau(level))
        return prob_linear(self.lengths, self.c, self.k, tau - self.S, self.S * (self.k - 1) - self.e)

    def expected_tpot_stay(self, level):
        rest = self.mean_rest
        return (self.e + rest * self.tau(level)) / np.maximum(self.k - 1 + rest, 1.0)


def select(system, estimate, lengths, snapshot, mode, budget_fraction):
    if len(snapshot.idx) == 0:
        return [], {"candidates": 0, "chosen": 0, "budget": 0.0, "spent": 0.0}
    sc = Scorer(system, estimate, lengths, snapshot)
    cand = sc.candidate.copy()
    budget = budget_fraction * float(sc.cost[cand].sum())
    chosen, spent = [], 0.0
    if mode in ("twin", "twin_nofree", "twin_truelen"):
        free = mode != "twin_nofree"
        level = snapshot.m
        stay = cand.copy()
        while True:
            now_p = sc.p_stay(level)
            less_p = sc.p_stay(level - 1)
            gain_other = np.where(stay, less_p - now_p, 0.0) if free else np.zeros(len(now_p))
            value = sc.p_rescue - now_p + (gain_other.sum() - gain_other)
            ok = stay & (value > 0) & (sc.cost <= budget - spent + 1e-15)
            if not ok.any():
                break
            ratio = np.where(ok, value / np.maximum(sc.cost, 1e-300), -np.inf)
            j = int(np.argmax(ratio))
            chosen.append(j)
            stay[j] = False
            spent += float(sc.cost[j])
            level -= 1
    else:
        if mode == "all":
            order = np.argsort(sc.p_stay(snapshot.m), kind="stable")
            eligible = cand
        elif mode == "random":
            order = np.random.default_rng(np.random.SeedSequence([int(snapshot.now * 1000), len(cand)])).permutation(
                len(cand))
            eligible = cand
        elif mode == "lifo":
            order = np.argsort(snapshot.elapsed, kind="stable")
            eligible = cand
        elif mode == "risk":
            slack = sc.S - sc.expected_tpot_stay(snapshot.m)
            order = np.argsort(slack, kind="stable")
            eligible = cand & (slack < 0)
        else:
            raise ValueError(mode)
        for j in order:
            if eligible[j] and spent + sc.cost[j] <= budget + 1e-15:
                chosen.append(int(j))
                spent += float(sc.cost[j])
    info = {"candidates": int(cand.sum()), "chosen": len(chosen), "budget": budget, "spent": spent}
    return [int(snapshot.idx[j]) for j in chosen], info
