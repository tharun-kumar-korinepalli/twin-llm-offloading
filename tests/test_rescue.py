import numpy as np
import pytest

from twinoff.rescue import LengthModel, prob_linear, select
from twinoff.simulator import Snapshot
from twinoff.twin import Estimate


def test_residual_cdf_is_conditional_on_tokens_made():
    lm = LengthModel([np.array([2, 4, 6, 8, 10]), np.array([3])])
    c = np.array([0, 0, 0])
    k = np.array([5, 5, 5])
    assert np.allclose(lm.residual_cdf(c, k, np.array([1.0, 3.0, 5.0])), [1 / 3, 2 / 3, 1.0])
    assert lm.residual_mean(np.array([0]), np.array([5]))[0] == pytest.approx(3.0)


def test_residual_falls_back_to_one_token_beyond_data():
    lm = LengthModel([np.array([2, 3])])
    assert lm.residual_cdf(np.array([0]), np.array([10]), np.array([0.5]))[0] == 0.0
    assert lm.residual_cdf(np.array([0]), np.array([10]), np.array([1.0]))[0] == 1.0


def test_prob_linear_matches_enumeration():
    rng = np.random.default_rng(0)
    G = rng.integers(2, 60, 500)
    lm = LengthModel([G])
    for _ in range(200):
        k = int(rng.integers(1, 40))
        a, b = rng.normal(), rng.normal() * 20
        tail = G[G > k] - k
        expected = np.mean(tail * a <= b) if tail.size else float(a <= b)
        got = prob_linear(lm, np.array([0]), np.array([k]), np.array([a]), np.array([b]))[0]
        assert got == pytest.approx(expected)


def snap(system, tokens, elapsed, m):
    n = len(tokens)
    return Snapshot(now=100.0, m=m, kv=0.0, idx=np.arange(n), c=np.ones(n, dtype=np.int64),
                    p=np.full(n, 500, dtype=np.int64), tokens=np.asarray(tokens, dtype=np.int64),
                    elapsed=np.asarray(elapsed, dtype=float), ttft=np.zeros(n))


def estimate(kdec):
    return Estimate(lam=np.array([1.0, 1.0]), count=None, gsum=None, kappa_prefill=1.0, kappa_decode=kdec,
                    rtt=np.array([0.02]), g_samples=[np.array([100]), np.full(50, 400)])


def test_twin_rescues_doomed_request_and_keeps_safe_one(system):
    s = snap(system, [10, 10], [0.09, 0.0], 2)
    lm = LengthModel(estimate(1.0).g_samples)
    chosen, info = select(system, estimate(10.0), lm, s, "twin", 1.0)
    assert 0 in chosen or 1 in chosen
    chosen_fast, _ = select(system, estimate(1.0), lm, s, "twin", 1.0)
    assert chosen_fast == []


def test_budget_zero_rescues_nothing(system):
    s = snap(system, [10, 10, 10], [0.5, 0.5, 0.5], 3)
    lm = LengthModel(estimate(1.0).g_samples)
    for mode in ("twin", "all", "risk"):
        chosen, info = select(system, estimate(10.0), lm, s, mode, 0.0)
        assert chosen == [] and info["spent"] == 0.0


def test_rescue_all_respects_budget(system):
    s = snap(system, [10] * 6, [0.1] * 6, 6)
    lm = LengthModel(estimate(1.0).g_samples)
    full, info_full = select(system, estimate(10.0), lm, s, "all", 1.0)
    half, info_half = select(system, estimate(10.0), lm, s, "all", 0.5)
    assert len(full) == 6
    assert info_half["spent"] <= info_half["budget"] + 1e-12
    assert len(half) < len(full)


def test_true_length_probability_is_indicator():
    from twinoff.rescue import TrueLength
    tl = TrueLength([5, 50])
    got = prob_linear(tl, np.array([0, 0]), np.array([3, 3]), np.array([1.0, 1.0]), np.array([10.0, 10.0]))
    assert list(got) == [1.0, 0.0]
    assert list(tl.residual_mean(None, None)) == [5.0, 50.0]


def test_ablations_run_and_nofree_never_values_more(system):
    s = snap(system, [10] * 4, [0.1] * 4, 4)
    s.rest = np.array([300, 300, 5, 5])
    lm = LengthModel(estimate(1.0).g_samples)
    from twinoff.rescue import TrueLength
    full, _ = select(system, estimate(10.0), lm, s, "twin", 1.0)
    nofree, _ = select(system, estimate(10.0), lm, s, "twin_nofree", 1.0)
    true, _ = select(system, estimate(10.0), TrueLength(s.rest), s, "twin_truelen", 1.0)
    assert len(nofree) <= len(full)
    assert set(true) <= {0, 1}
