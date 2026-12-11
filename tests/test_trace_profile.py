import numpy as np
import pandas as pd
import pytest

from twinoff.config import ServiceClass
from twinoff.profile import LatencyProfile, RttSampler
from twinoff.trace import Trace, build_cache, trace_file

from conftest import write_profile, write_rtt


def write_csv(path, start, days, n, seed):
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.random(n) * days * 86400)
    stamps = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(offsets, unit="s")
    frame = pd.DataFrame({"TIMESTAMP": stamps.strftime("%Y-%m-%d %H:%M:%S.%f+00:00"),
                          "ContextTokens": rng.integers(1, 8000, n), "GeneratedTokens": rng.integers(1, 500, n)})
    frame.to_csv(path, index=False)
    return offsets


def test_build_cache_keeps_overlap_and_sorts(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_csv(raw / trace_file("code"), "2024-05-10", 7, 3000, 0)
    write_csv(raw / trace_file("conv"), "2024-05-12", 7, 3000, 1)
    classes = (ServiceClass("code", "code", 0.1, 0.1), ServiceClass("chat", "conv", 0.1, 0.1))
    meta = build_cache(classes, raw, tmp_path / "cache")
    assert meta["start_utc"].startswith("2024-05-12")
    assert meta["days"] == 5
    tr = Trace.load(tmp_path / "cache")
    assert np.all(np.diff(tr.t) >= 0)
    assert tr.t.min() >= 0 and tr.t.max() < 5 * 86400
    assert set(np.unique(tr.c)) == {0, 1}
    assert sum(meta["requests_per_class"]) == len(tr.t)


def test_thinning_rate(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_csv(raw / trace_file("code"), "2024-05-12", 2, 20000, 0)
    write_csv(raw / trace_file("conv"), "2024-05-12", 2, 20000, 1)
    classes = (ServiceClass("code", "code", 0.1, 0.1), ServiceClass("chat", "conv", 0.1, 0.1))
    build_cache(classes, raw, tmp_path / "cache")
    tr = Trace.load(tmp_path / "cache")
    sub = tr.thin(0.25, np.random.default_rng(0))
    assert len(sub.t) == pytest.approx(0.25 * len(tr.t), rel=0.05)


def test_profile_tables_hit_measured_means(tmp_path):
    d = write_profile(tmp_path / "edge", noise=0.0)
    prof = LatencyProfile(d, 8000)
    pre = pd.read_csv(d / "prefill.csv").groupby(["running", "prompt_tokens"])["ttft_s"].mean()
    for (m, p), v in pre.items():
        assert prof.prefill[m, p] == pytest.approx(v)
    dec = pd.read_csv(d / "decode.csv").groupby("running")["tpot_s"].mean()
    for m, v in dec.items():
        assert prof.tpot[m] == pytest.approx(v)
    assert np.all(np.diff(prof.tpot[1:]) >= 0)
    assert prof.kappa_background == pytest.approx((1.5, 1.8))


def test_profile_noise_has_unit_mean(tmp_path):
    prof = LatencyProfile(write_profile(tmp_path / "edge", noise=0.05), 8000)
    assert prof.prefill_noise.mean() == pytest.approx(1.0, abs=1e-9)
    assert prof.decode_noise.mean() == pytest.approx(1.0, abs=1e-9)


def test_rtt_sampler_follows_time_of_day(tmp_path):
    s = RttSampler(write_rtt(tmp_path / "rtt.csv", base=0.02, amp=0.01), 1.0)
    rng = np.random.default_rng(0)
    peak = s.sample(np.full(2000, 21600.0), rng)
    low = s.sample(np.full(2000, 64800.0), rng)
    assert peak.mean() > low.mean() + 0.015
    wrapped = s.sample(np.array([86399.9, 0.0, 86400.0 * 3]), rng)
    assert np.all(np.isfinite(wrapped))


def test_profile_reads_power(tmp_path):
    d = write_profile(tmp_path / "edge")
    pd.DataFrame({"running": [0, 0, 1, 64], "rep": [0, 1, 0, 0], "watts": [20.0, 22.0, 60.0, 120.0],
                  "samples": [10, 10, 10, 10]}).to_csv(d / "power.csv", index=False)
    prof = LatencyProfile(d, 8000)
    assert prof.power[0] == pytest.approx(21.0)
    assert prof.power[1] == pytest.approx(60.0)
    assert prof.power[64] == pytest.approx(120.0)


def test_prefill_fill_scales_missing_long_prompts():
    from twinoff.profile import _prefill_means
    frame = pd.DataFrame({"running": [0, 0, 2], "prompt_tokens": [100, 1000, 100], "ttft_s": [0.1, 0.4, 0.2]})
    running, prompts, means = _prefill_means(frame)
    assert list(running) == [0, 2]
    assert means[1, 1] == pytest.approx(0.8)
