import json

import numpy as np
import pytest

from twinoff.experiment import METHODS, Context, Setting, load, run_once, save

from conftest import synthetic_trace, write_profile, write_rtt


@pytest.fixture(scope="module")
def ctx(tmp_path_factory, request):
    base = tmp_path_factory.mktemp("e2e")
    write_profile(base / "profiles" / "edge")
    write_profile(base / "profiles" / "cloud", kv=2_000_000, max_seqs=256, running=(0, 1, 4, 16, 64, 256),
                  base_pre=0.004, per_token=5e-6, tpot0=0.006, tpot_slope=1.5e-4, bg=None, seed=1)
    write_rtt(base / "profiles" / "rtt.csv", base=0.03)
    trace = synthetic_trace(base / "trace", days=2, rate=0.6)
    from twinoff.config import load_params
    params = load_params()
    params["classes"] = [{"name": "code", "trace": "code", "ttft_slo_s": 0.06, "tpot_slo_s": 0.02},
                         {"name": "chat", "trace": "conv", "ttft_slo_s": 0.05, "tpot_slo_s": 0.015}]
    return Context(params=params, profiles_dir=base / "profiles", trace=trace)


def test_all_methods_run_and_save(ctx, tmp_path):
    setting = Setting(load=0.5, slo_scale=1.0, slowdown=True)
    results = {}
    for method in ("adwin",) + tuple(m for m in METHODS if m != "adwin"):
        result, hourly = run_once(ctx, setting, method, 0, results.get("adwin"))
        results[method] = result
        save(result, hourly, tmp_path)
        assert load(tmp_path, setting, method, 0)["method"] == method
        m = result["metrics"]
        assert m["requests"] > 0
        assert all(0.0 <= a <= 1.0 for a in m["attainment"])
        assert hourly["count"].shape[0] == 2
    assert results["cloud_only"]["metrics"]["edge_share"] == 0.0
    assert results["edge_first"]["metrics"]["cost_usd"] <= results["cloud_only"]["metrics"]["cost_usd"]
    assert len(results["periodic"]["controller"]["updates"]) >= 1
    oracle_times = [u["t"] for u in results["oracle"]["controller"]["updates"]]
    assert any(abs(t - results["adwin"]["schedule"][0][0]) < 1e-9 for t in oracle_times)


def test_same_seed_same_result(ctx):
    setting = Setting(load=0.5, slo_scale=1.0, slowdown=False)
    a, _ = run_once(ctx, setting, "greedy", 3)
    b, _ = run_once(ctx, setting, "greedy", 3)
    assert json.dumps(a["metrics"], sort_keys=True) == json.dumps(b["metrics"], sort_keys=True)


def test_methods_share_workload(ctx):
    setting = Setting(load=0.5, slo_scale=1.0, slowdown=False)
    w1 = ctx.workload(setting, 1)
    w2 = ctx.workload(Setting(load=0.5, slo_scale=2.0, slowdown=True), 1)
    assert np.array_equal(w1.t, w2.t) and np.array_equal(w1.p, w2.p)


def test_ablation_methods_run(ctx):
    from twinoff.experiment import ablation_methods, is_dependent
    setting = Setting(load=0.5, slo_scale=1.0, slowdown=True)
    prior, _ = run_once(ctx, setting, "adwin", 0)
    for method in ablation_methods(0.5):
        result, _ = run_once(ctx, setting, method, 0, prior if is_dependent(method) else None)
        assert result["method"] == method
        assert "rescues" in result["controller"]
    assert is_dependent("oracle_rescue_twin@0.5") and not is_dependent("adwin_rescue_twin_nofree@0.5")
