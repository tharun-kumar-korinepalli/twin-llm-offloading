import numpy as np
import pytest

from twinoff import controller as ctl
from twinoff.config import ServiceClass
from twinoff.profile import LatencyProfile, RttSampler
from twinoff.simulator import Draws, Simulator, Workload
from twinoff.system import System
from twinoff.twin import Estimate, Twin, aggregate, edge_capacity


class FixedPolicy(ctl.TwinController):
    def __init__(self, system, policy):
        super().__init__(system, -1.0, None)
        self.policy = policy
        self.admit_rows = policy.admit.tolist()

    def enter_eval(self, now):
        pass


@pytest.fixture
def tight(profiles):
    classes = (ServiceClass("code", "code", 0.06, 0.02), ServiceClass("chat", "conv", 0.05, 0.015))
    edge = LatencyProfile(profiles / "edge", 8000)
    cloud = LatencyProfile(profiles / "cloud", 8000)
    return System.build(classes, edge, cloud, 3.03, 0.9), RttSampler(profiles / "rtt.csv", 1.0)


def poisson(rate, horizon, rng):
    n = rng.poisson(rate * horizon)
    t = np.sort(rng.random(n) * horizon)
    c = (rng.random(n) < 0.6).astype(np.int64)
    p = np.where(c == 0, rng.integers(200, 4000, n), rng.integers(50, 2000, n)).astype(np.int64)
    g = np.where(c == 0, rng.integers(1, 30, n), rng.integers(1, 300, n)).astype(np.int64)
    return Workload(t, p, g, c)


@pytest.mark.parametrize("load", [0.5, 1.0, 2.0])
def test_twin_prediction_matches_simulation(tight, load):
    system, rtt = tight
    rng = np.random.default_rng(0)
    ref = poisson(5.0, 5000.0, rng)
    capacity, _ = edge_capacity(system, ref.p, ref.g)
    w = poisson(load * capacity, 20000.0, rng)
    draws = Draws.sample(system, w, rtt, np.random.default_rng(1))
    count, gsum = aggregate(w.p, w.g, w.c, 2, system.p_max)
    est = Estimate(lam=np.bincount(w.c, minlength=2) / (w.t[-1] - w.t[0]), count=count, gsum=gsum,
                   kappa_prefill=1.0, kappa_decode=1.0, rtt=draws.rtt)
    policy = Twin(system, 0.9).build(est)
    rec = Simulator(system, w, draws).run(FixedPolicy(system, policy))
    realized = [rec.meet[w.c == k].mean() for k in range(2)]
    assert np.allclose(policy.predicted_attainment, realized, atol=0.01)
    assert policy.predicted_cost_per_request == pytest.approx(rec.cost.mean(), rel=0.03)


def test_policy_respects_levels(tight):
    system, rtt = tight
    rng = np.random.default_rng(2)
    w = poisson(10.0, 3000.0, rng)
    draws = Draws.sample(system, w, rtt, rng)
    count, gsum = aggregate(w.p, w.g, w.c, 2, system.p_max)
    est = Estimate(lam=np.array([6.0, 4.0]), count=count, gsum=gsum, kappa_prefill=1.0, kappa_decode=1.0,
                   rtt=draws.rtt)
    policy = Twin(system, 0.9).build(est)
    assert policy.admit.shape == (system.edge_max_seqs + 1, 2, 2)
    assert np.all(policy.admit[policy.levels:] == 0.0)
    assert np.all((policy.admit >= 0.0) & (policy.admit <= 1.0))


def test_slower_edge_lowers_levels(tight):
    system, rtt = tight
    rng = np.random.default_rng(4)
    w = poisson(8.0, 3000.0, rng)
    count, gsum = aggregate(w.p, w.g, w.c, 2, system.p_max)
    draws = Draws.sample(system, w, rtt, rng)
    base = Estimate(lam=np.array([5.0, 3.0]), count=count, gsum=gsum, kappa_prefill=1.0, kappa_decode=1.0,
                    rtt=draws.rtt)
    slow = Estimate(lam=base.lam, count=count, gsum=gsum, kappa_prefill=1.0, kappa_decode=1.3, rtt=draws.rtt)
    twin = Twin(system, 0.9)
    assert twin.build(slow).levels < twin.build(base).levels
