import numpy as np
import pytest

from twinoff.simulator import CLOUD, EDGE, FORCED, Draws, Simulator, Workload


class Fixed:
    def __init__(self, edge):
        self.edge = edge
        self.done = []

    def start(self, sim):
        self.sim = sim

    def decide(self, i, now, m, kv):
        return self.edge

    def complete(self, i, now):
        self.done.append((i, now))

    def finish(self, now):
        pass


def unit_draws(n, rtt=0.02):
    one = np.ones(n)
    return Draws(edge_prefill=one, edge_decode=one, cloud_prefill=one, cloud_decode=one,
                 rtt=np.full(n, rtt), policy=np.zeros(n))


def workload(t, p, g, c):
    return Workload(np.asarray(t, float), np.asarray(p, np.int64), np.asarray(g, np.int64), np.asarray(c, np.int64))


def test_single_edge_request(system):
    w = workload([0.0], [1000], [11], [0])
    rec = Simulator(system, w, unit_draws(1)).run(Fixed(True))
    assert rec.place[0] == EDGE
    assert rec.ttft[0] == pytest.approx(system.edge_prefill[0, 1000])
    assert rec.tpot[0] == pytest.approx(system.edge_tpot[1])
    assert rec.kpre_obs[0] == pytest.approx(1.0)
    assert rec.kdec_obs[0] == pytest.approx(1.0)


def test_processor_sharing_two_requests(system):
    p = 10
    w = workload([0.0, 0.0], [p, p], [101, 101], [1, 1])
    rec = Simulator(system, w, unit_draws(2)).run(Fixed(True))
    pre0 = system.edge_prefill[0, p]
    pre1 = system.edge_prefill[1, p]
    assert rec.ttft[0] == pytest.approx(pre0)
    assert rec.ttft[1] == pytest.approx(pre1)
    tp1, tp2 = system.edge_tpot[1], system.edge_tpot[2]
    tokens_solo = (pre1 - pre0) / tp2
    finish0 = pre1 + (100 - tokens_solo) * tp2
    assert rec.t_done[0] == pytest.approx(finish0, rel=1e-9)
    assert rec.tpot[0] == pytest.approx((finish0 - pre0) / 100, rel=1e-9)
    remaining = 100 - (finish0 - pre1) / tp2
    assert rec.t_done[1] == pytest.approx(finish0 + remaining * tp1, rel=1e-9)


def test_kappa_step_is_observed(system):
    w = workload([0.0, 100.0], [500, 500], [21, 21], [0, 0])
    rec = Simulator(system, w, unit_draws(2), [(50.0, 1.5, 2.0)]).run(Fixed(True))
    assert rec.kpre_obs[0] == pytest.approx(1.0)
    assert rec.kpre_obs[1] == pytest.approx(1.5)
    assert rec.kdec_obs[1] == pytest.approx(2.0)
    assert rec.tpot[1] == pytest.approx(2.0 * system.edge_tpot[1])


def test_cloud_latency_and_cost(system):
    w = workload([0.0], [800], [5], [1])
    rec = Simulator(system, w, unit_draws(1, rtt=0.03)).run(Fixed(False))
    op = system.cloud_op[1]
    assert rec.place[0] == CLOUD
    assert rec.ttft[0] == pytest.approx(0.03 + system.cloud_prefill[op, 800])
    assert rec.tpot[0] == pytest.approx(system.cloud_tpot[op])
    cost = system.price_per_s * (system.cloud_prefill[0, 800] + 4 * system.cloud_tpot[op] / op)
    assert rec.cost[0] == pytest.approx(cost)
    assert rec.meet[0] == bool(rec.ttft[0] <= 0.6 and rec.tpot[0] <= 0.1)


def test_kv_growth_preempts_newest_request(system):
    system.edge_kv = 3000
    w = workload([0.0, 0.0], [1000, 1000], [1500, 1500], [0, 0])
    rec = Simulator(system, w, unit_draws(2)).run(Fixed(True))
    assert rec.place[0] == EDGE and rec.place[1] == EDGE
    assert not rec.migrated[0]
    assert rec.migrated[1] and rec.preempted[1]
    assert np.isfinite(rec.stall[1]) and rec.stall[1] > 0
    assert rec.cost[1] > 0 and rec.cost[0] == 0


def test_prompt_that_does_not_fit_goes_to_cloud(system):
    system.edge_kv = 1500
    w = workload([0.0, 0.0], [1000, 1000], [5, 5], [0, 0])
    rec = Simulator(system, w, unit_draws(2)).run(Fixed(True))
    assert rec.place[0] == EDGE
    assert rec.place[1] == FORCED


class RescueAll(Fixed):
    def __init__(self):
        super().__init__(True)
        self.rescue_pending = False

    def decide(self, i, now, m, kv):
        if i == 1:
            self.rescue_pending = True
        return i == 0

    def select_rescue(self, snap):
        self.snap = snap
        return list(snap.idx)


def test_rescue_moves_running_request_with_correct_tpot(system):
    w = workload([0.0, 5.0], [500, 500], [1001, 2], [1, 1])
    ctrl = RescueAll()
    rec = Simulator(system, w, unit_draws(2, rtt=0.03)).run(ctrl)
    assert rec.migrated[0] and not rec.preempted[0]
    snap = ctrl.snap
    made = int(snap.tokens[0])
    first = system.edge_prefill[0, 500]
    assert snap.elapsed[0] == pytest.approx(5.0 - first)
    op = system.cloud_op[1]
    stall = 0.03 + system.cloud_prefill[op, 500 + made]
    assert rec.stall[0] == pytest.approx(stall)
    finish = 5.0 + stall + (1001 - made - 1) * system.cloud_tpot[op]
    assert rec.t_done[0] == pytest.approx(finish)
    assert rec.tpot[0] == pytest.approx((finish - first) / 1000)
    assert made == 1 + int((5.0 - first) / system.edge_tpot[1])


def test_every_request_completes_once(system):
    rng = np.random.default_rng(0)
    n = 400
    t = np.sort(rng.random(n) * 60)
    w = workload(t, rng.integers(1, 3000, n), rng.integers(1, 200, n), rng.integers(0, 2, n))
    ctrl = Fixed(True)
    rec = Simulator(system, w, unit_draws(n)).run(ctrl)
    ids = [i for i, _ in ctrl.done]
    assert sorted(ids) == list(range(n))
    assert np.all(np.isfinite(rec.ttft))
    assert np.all(rec.t_done >= w.t)


def test_edge_energy_integrates_power_by_level(system):
    system.edge_power = np.array([20.0] + [100.0] * system.edge_max_seqs)
    w = workload([1.0, 50.0], [800, 800], [51, 2], [1, 1])
    sim = Simulator(system, w, unit_draws(2), energy_from=0.0)
    rec = sim.run(Fixed(True))
    busy = (rec.t_done[0] - 1.0) + (rec.t_done[1] - 50.0)
    idle = (50.0 - rec.t_done[0])
    assert sim.energy_j == pytest.approx(100.0 * busy + 20.0 * idle)
