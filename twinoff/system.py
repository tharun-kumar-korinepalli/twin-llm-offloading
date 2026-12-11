from dataclasses import dataclass

import numpy as np


@dataclass
class System:
    classes: tuple
    edge_prefill: np.ndarray
    edge_tpot: np.ndarray
    edge_kv: int
    edge_max_seqs: int
    cloud_prefill: np.ndarray
    cloud_tpot: np.ndarray
    cloud_op: np.ndarray
    price_per_s: float
    edge_prefill_noise: np.ndarray
    edge_decode_noise: np.ndarray
    cloud_prefill_noise: np.ndarray
    cloud_decode_noise: np.ndarray
    kappa_background: tuple
    target: float
    edge_power: np.ndarray = None

    @classmethod
    def build(cls, classes, edge, cloud, price_per_hour, target, prompts=None, rtt=None):
        tpot_limits = np.array([c.tpot_slo_s for c in classes])
        cloud_noise = np.sort(cloud.decode_noise)
        op = np.array([max(1, reliable_cap(cloud.tpot, limit, cloud_noise, target)) for limit in tpot_limits],
                      dtype=np.int64)
        if prompts is not None and rtt is not None:
            pre_noise = np.sort(cloud.prefill_noise)
            op = np.array([ttft_cap(cloud.prefill, prompts[k], rtt, pre_noise, c.ttft_slo_s, target, int(op[k]))
                           for k, c in enumerate(classes)], dtype=np.int64)
        return cls(classes=tuple(classes), edge_prefill=edge.prefill, edge_tpot=edge.tpot, edge_kv=edge.kv_tokens,
                   edge_max_seqs=edge.max_num_seqs, cloud_prefill=cloud.prefill, cloud_tpot=cloud.tpot, cloud_op=op,
                   price_per_s=price_per_hour / 3600.0, edge_prefill_noise=np.sort(edge.prefill_noise),
                   edge_decode_noise=np.sort(edge.decode_noise), cloud_prefill_noise=np.sort(cloud.prefill_noise),
                   cloud_decode_noise=cloud_noise, kappa_background=edge.kappa_background, target=target,
                   edge_power=edge.power)

    @property
    def n_classes(self):
        return len(self.classes)

    @property
    def p_max(self):
        return self.edge_prefill.shape[1] - 1

    @property
    def ttft_slo(self):
        return np.array([c.ttft_slo_s for c in self.classes])

    @property
    def tpot_slo(self):
        return np.array([c.tpot_slo_s for c in self.classes])

    def cloud_ttft_base(self):
        return np.vstack([self.cloud_prefill[op] for op in self.cloud_op])

    def cloud_tpot_class(self):
        return self.cloud_tpot[self.cloud_op]

    def cloud_prefill_cost(self):
        return self.price_per_s * self.cloud_prefill[0]

    def cloud_decode_cost(self):
        return self.price_per_s * self.cloud_tpot[self.cloud_op] / self.cloud_op

    def edge_tpot_cap(self, kappa_decode):
        return reliable_cap(self.edge_tpot * kappa_decode, float(self.tpot_slo.min()), self.edge_decode_noise,
                            self.target)


def noise_cdf(sorted_noise, x):
    return np.searchsorted(sorted_noise, x, side="right") / len(sorted_noise)


def reliable_cap(tpot, limit, sorted_noise, target):
    ok = noise_cdf(sorted_noise, limit / tpot[1:]) >= target
    if ok.size == 0 or not ok[0]:
        return 0
    bad = np.flatnonzero(~ok)
    return int(bad[0]) if bad.size else len(ok)


def ttft_meet(prefill, prompts, rtt, sorted_noise, limit, level):
    base = prefill[level][prompts]
    slack = limit - rtt[:, None]
    return float(noise_cdf(sorted_noise, slack / base[None, :]).mean())


def ttft_cap(prefill, prompts, rtt, sorted_noise, limit, target, top):
    grid = np.linspace(0.0, 1.0, 201)
    p = np.unique(np.quantile(np.asarray(prompts), grid, method="nearest").astype(np.int64))
    r = np.quantile(np.asarray(rtt, dtype=float), grid)
    levels = np.arange(1, max(top, 1) + 1)
    meet = np.array([ttft_meet(prefill, p, r, sorted_noise, limit, m) for m in levels])
    ok = np.flatnonzero(meet >= target)
    if ok.size:
        return int(levels[ok[-1]])
    return int(levels[np.flatnonzero(meet == meet.max())[-1]])
