import numpy as np

from twinoff.detect import EmpiricalPit, ExponentialPit, Monitor, TimeBuffer, bonferroni

ARGS = {"clock": 32, "max_buckets": 5, "min_window_length": 5, "grace_period": 10}


def test_empirical_pit_is_uniform_on_reference():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(size=5000)
    pit = EmpiricalPit(ref)
    u = np.array([pit(x) for x in rng.lognormal(size=5000)])
    assert abs(u.mean() - 0.5) < 0.02
    assert np.all((u >= 0) & (u <= 1))


def test_exponential_pit():
    rng = np.random.default_rng(1)
    pit = ExponentialPit(3.0)
    u = np.array([pit(x) for x in rng.exponential(1 / 3.0, size=20000)])
    assert abs(u.mean() - 0.5) < 0.01


def test_monitor_detects_shift_and_sets_window():
    rng = np.random.default_rng(2)
    mon = Monitor("x", ARGS, bonferroni(0.002, 9))
    mon.reset(EmpiricalPit(rng.normal(size=2000)))
    hits = []
    for t in range(4000):
        x = rng.normal() + (1.0 if t >= 2000 else 0.0)
        if mon.add(float(t), x):
            hits.append(t)
    assert hits and hits[0] >= 2000 and hits[0] < 2300
    assert mon.window_start >= 1900


def test_monitor_quiet_without_change():
    rng = np.random.default_rng(3)
    false = 0
    for rep in range(5):
        mon = Monitor("x", ARGS, bonferroni(0.002, 9))
        mon.reset(EmpiricalPit(rng.normal(size=5000)))
        false += sum(mon.add(float(t), rng.normal()) for t in range(5000))
    assert false <= 1


def test_time_buffer_keep_last():
    buf = TimeBuffer(2)
    for t in range(10):
        buf.append(float(t))
    assert buf.keep_last(3) == 7.0
    assert buf.n == 3
