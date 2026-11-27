import itertools

import numpy as np

from twinoff import cmdp


def problem(levels=3, target=0.9):
    rng = np.random.default_rng(3)
    J = 4
    rate = rng.uniform(0.2, 1.0, size=(levels + 1, J))
    lam = np.array([rate[0, :2].sum(), rate[0, 2:].sum()])
    rate = np.vstack([rate[0]] * (levels + 1))
    p_edge = np.tile([0.0, 1.0, 0.0, 1.0], (levels, 1))
    p_cloud = rng.uniform(0.3, 0.95, size=(levels + 1, J))
    k_cloud = rng.uniform(0.5, 2.0, size=(levels + 1, J))
    mu = np.concatenate([[0.0], np.arange(1, levels + 1) * 0.8])
    return cmdp.Problem(rate=rate, p_edge=p_edge, p_cloud=p_cloud, k_cloud=k_cloud, mu=mu,
                        type_class=np.array([0, 0, 1, 1]), lam=lam, target=target)


def evaluate(pr, a):
    M = pr.levels
    rate_admit = np.array([float(np.dot(pr.rate[m], a[m])) for m in range(M)])
    y = cmdp.stationary(rate_admit, pr.mu)
    u = y[:M, None] * a
    att = cmdp.attainment(pr, y, u)
    cost = sum(float(np.dot(pr.rate[m], pr.k_cloud[m] * (y[m] - u[m]))) for m in range(M))
    cost += float(np.dot(pr.rate[M], pr.k_cloud[M])) * y[M]
    return att, cost


def test_cut_equations_and_normalization():
    pr = problem()
    sol = cmdp.solve(pr)
    assert abs(sol.y.sum() - 1.0) < 1e-9
    for m in range(pr.levels):
        assert abs(float(np.dot(pr.rate[m], sol.u[m])) - pr.mu[m + 1] * sol.y[m + 1]) < 1e-8
    assert np.all(sol.u <= sol.y[:pr.levels, None] + 1e-9)


def test_lp_matches_exact_evaluation_of_its_policy():
    pr = problem()
    sol = cmdp.solve(pr)
    a, live = sol.admission()
    att, cost = evaluate(pr, a)
    assert np.allclose(att, sol.attainment, atol=1e-7)
    assert abs(cost - sol.cost_rate) < 1e-7


def test_lp_not_worse_than_any_deterministic_policy():
    pr = problem(levels=2, target=0.8)
    sol = cmdp.solve(pr)
    best_short = None
    for bits in itertools.product([0.0, 1.0], repeat=pr.levels * pr.n_types):
        a = np.array(bits).reshape(pr.levels, pr.n_types)
        att, cost = evaluate(pr, a)
        short = float(np.dot(pr.lam, np.maximum(pr.target - att, 0.0)))
        key = (round(short, 9), cost)
        if best_short is None or key < best_short:
            best_short = key
    lp_short = float(np.dot(pr.lam, np.maximum(pr.target - sol.attainment, 0.0)))
    assert lp_short <= best_short[0] + 1e-7
    if abs(lp_short - best_short[0]) < 1e-7:
        assert sol.cost_rate <= best_short[1] + 1e-7


def test_zero_levels_sends_everything_to_cloud():
    pr = problem(levels=0)
    sol = cmdp.solve(pr)
    assert sol.y.shape == (1,)
    assert abs(sol.y[0] - 1.0) < 1e-12
    expected = [float(np.dot(pr.rate[0, :2], pr.p_cloud[0, :2]) / pr.lam[0]),
                float(np.dot(pr.rate[0, 2:], pr.p_cloud[0, 2:]) / pr.lam[1])]
    assert np.allclose(sol.attainment, expected)
