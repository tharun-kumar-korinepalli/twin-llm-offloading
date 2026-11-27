import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twinoff.config import ServiceClass, load_params
from twinoff.profile import LatencyProfile
from twinoff.system import System
from twinoff.trace import Trace


def write_profile(directory, kv=60000, max_seqs=64, running=(0, 1, 2, 4, 8, 16, 32, 64),
                  prompts=(1, 500, 1000, 2000, 4000, 8000), reps=5, noise=0.02, seed=0,
                  base_pre=0.01, per_token=2e-5, run_slope=0.01, tpot0=0.01, tpot_slope=4e-4, bg=(1.5, 1.8)):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pre_rows, dec_rows, pre_bg, dec_bg = [], [], [], []
    for m in running:
        for p in prompts:
            for r in range(reps):
                mean = (base_pre + per_token * p) * (1.0 + run_slope * m)
                pre_rows.append((m, p, r, mean * (1 + noise * rng.standard_normal())))
                if m == 0 and bg is not None:
                    pre_bg.append((m, p, r, bg[0] * mean * (1 + noise * rng.standard_normal())))
        if m == 0:
            continue
        for r in range(reps):
            mean = tpot0 + tpot_slope * m
            dec_rows.append((m, r, mean * (1 + noise * rng.standard_normal())))
            if bg is not None:
                dec_bg.append((m, r, bg[1] * mean * (1 + noise * rng.standard_normal())))
    pd.DataFrame(pre_rows, columns=["running", "prompt_tokens", "rep", "ttft_s"]).to_csv(d / "prefill.csv", index=False)
    pd.DataFrame(dec_rows, columns=["running", "rep", "tpot_s"]).to_csv(d / "decode.csv", index=False)
    if bg is not None:
        pd.DataFrame(pre_bg, columns=["running", "prompt_tokens", "rep", "ttft_s"]).to_csv(d / "prefill_bg.csv",
                                                                                          index=False)
        pd.DataFrame(dec_bg, columns=["running", "rep", "tpot_s"]).to_csv(d / "decode_bg.csv", index=False)
    (d / "meta.json").write_text(json.dumps({"kv_cache_tokens": kv, "max_num_seqs": max_seqs, "model": "fixture"}))
    return d


def write_rtt(path, base=0.02, amp=0.005, seed=0):
    rng = np.random.default_rng(seed)
    t = 1_715_472_000 + np.arange(0, 86400, 1.0)
    rtt = base + amp * np.sin(2 * np.pi * t / 86400) + 0.001 * rng.random(len(t))
    pd.DataFrame({"unix_s": t, "rtt_s": rtt}).to_csv(path, index=False)
    return Path(path)


def synthetic_trace(directory, days=2, rate=6.0, seed=0, amp=0.5):
    rng = np.random.default_rng(seed)
    duration = days * 86400.0
    peak = rate * (1 + amp)
    n = rng.poisson(peak * duration)
    t = np.sort(rng.random(n) * duration)
    keep = rng.random(n) < (1 + amp * np.sin(2 * np.pi * t / 86400)) / (1 + amp)
    t = t[keep]
    n = len(t)
    c = (rng.random(n) < 0.6).astype(np.int8)
    p = np.where(c == 0, rng.integers(200, 4000, n), rng.integers(50, 2000, n)).astype(np.int32)
    g = np.where(c == 0, rng.integers(1, 30, n), rng.integers(1, 300, n)).astype(np.int32)
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for name, arr in (("t", t), ("p", p), ("g", g), ("c", c)):
        np.save(d / f"{name}.npy", arr)
    (d / "meta.json").write_text(json.dumps({"days": days, "classes": ["code", "chat"], "requests": int(n)}))
    return Trace.load(d)


@pytest.fixture
def classes():
    return (ServiceClass("code", "code", 0.4, 0.2), ServiceClass("chat", "conv", 0.6, 0.1))


@pytest.fixture
def profiles(tmp_path):
    write_profile(tmp_path / "profiles" / "edge")
    write_profile(tmp_path / "profiles" / "cloud", kv=2_000_000, max_seqs=256,
                          running=(0, 1, 4, 16, 64, 256), base_pre=0.004, per_token=5e-6, tpot0=0.006,
                          tpot_slope=1.5e-4, bg=None, seed=1)
    write_rtt(tmp_path / "profiles" / "rtt.csv")
    return tmp_path / "profiles"


@pytest.fixture
def system(profiles, classes):
    edge = LatencyProfile(profiles / "edge", 8000)
    cloud = LatencyProfile(profiles / "cloud", 8000)
    return System.build(classes, edge, cloud, 3.03, 0.9)


@pytest.fixture
def params():
    p = load_params()
    p["calibration_days"] = 1
    p["report_bin_s"] = 3600
    return p
