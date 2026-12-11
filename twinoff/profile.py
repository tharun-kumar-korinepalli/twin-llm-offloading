import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


def _cell_means(frame, keys, value):
    return frame.groupby(keys)[value].transform("mean")


def _residuals(frame, keys, value):
    ratio = frame[value] / _cell_means(frame, keys, value)
    out = ratio.to_numpy(dtype=float)
    return out[np.isfinite(out)]


def _prefill_means(frame):
    table = frame.groupby(["running", "prompt_tokens"])["ttft_s"].mean().unstack("prompt_tokens")
    if table.iloc[0].isna().any():
        raise ValueError("prefill profile must cover every prompt length at the lowest level")
    means = table.to_numpy(dtype=float).copy()
    base = means[0].copy()
    for i in range(1, len(means)):
        row = means[i]
        known = np.flatnonzero(np.isfinite(row))
        if known.size == 0:
            raise ValueError("prefill profile has a level without any prompt length")
        if known.size < row.size:
            j = known[-1]
            missing = ~np.isfinite(row)
            row[missing] = base[missing] * row[j] / base[j]
    return table.index.to_numpy(dtype=float), table.columns.to_numpy(dtype=float), means


def prefill_table(frame, p_max, m_max):
    running, prompts, means = _prefill_means(frame)
    ps = np.arange(p_max + 1, dtype=float)
    along_p = np.vstack([np.interp(ps, prompts, row) for row in means])
    if len(running) == 1:
        return np.repeat(along_p, m_max + 1, axis=0)
    f = interp1d(running, along_p, axis=0, bounds_error=False, fill_value=(along_p[0], along_p[-1]))
    return f(np.arange(m_max + 1, dtype=float))


def tpot_table(frame, m_max):
    means = frame.groupby("running")["tpot_s"].mean()
    running = means.index.to_numpy(dtype=float)
    values = means.to_numpy(dtype=float)
    table = np.interp(np.arange(m_max + 1, dtype=float), running, values)
    table[0] = table[1] if m_max >= 1 else values[0]
    return table


def slowdown(base, loaded, keys, value):
    b = base.groupby(keys)[value].mean()
    l = loaded.groupby(keys)[value].mean()
    common = b.index.intersection(l.index)
    if len(common) == 0:
        raise ValueError("background profile shares no grid point with the base profile")
    return float(np.mean(l.loc[common].to_numpy() / b.loc[common].to_numpy()))


class LatencyProfile:
    def __init__(self, directory, p_max, m_max=None):
        d = Path(directory)
        self.directory = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.kv_tokens = int(self.meta["kv_cache_tokens"])
        self.p_max = int(p_max)
        pre = pd.read_csv(d / "prefill.csv")
        dec = pd.read_csv(d / "decode.csv")
        measured = int(min(dec["running"].max(), pre["running"].max()))
        self.vllm_max_num_seqs = int(self.meta["max_num_seqs"])
        self.m_max = min(self.vllm_max_num_seqs, measured) if m_max is None else int(m_max)
        self.max_num_seqs = self.m_max
        self.prefill = prefill_table(pre, self.p_max, self.m_max)
        self.tpot = tpot_table(dec, self.m_max)
        self.prefill_noise = _residuals(pre, ["running", "prompt_tokens"], "ttft_s")
        self.decode_noise = _residuals(dec, ["running"], "tpot_s")
        self.kappa_background = (1.0, 1.0)
        pre_bg, dec_bg = d / "prefill_bg.csv", d / "decode_bg.csv"
        if pre_bg.exists() and dec_bg.exists():
            self.kappa_background = (slowdown(pre, pd.read_csv(pre_bg), ["running", "prompt_tokens"], "ttft_s"),
                                     slowdown(dec, pd.read_csv(dec_bg), ["running"], "tpot_s"))
        self.measured_running = np.sort(dec["running"].unique())
        self.power = None
        if (d / "power.csv").exists():
            pw = pd.read_csv(d / "power.csv").groupby("running")["watts"].mean()
            self.power = np.interp(np.arange(self.m_max + 1, dtype=float), pw.index.to_numpy(dtype=float),
                                   pw.to_numpy(dtype=float))

    def contiguous_cap(self, limit, kappa=1.0):
        ok = self.tpot[1:] * kappa <= limit
        if not ok[0]:
            return 0
        bad = np.flatnonzero(~ok)
        return int(bad[0]) if bad.size else int(self.m_max)


class RttSampler:
    def __init__(self, csv_path, interval_s, day_s=86400.0):
        frame = pd.read_csv(csv_path)
        frame = frame[np.isfinite(frame["rtt_s"])]
        if frame.empty:
            raise ValueError("no valid RTT samples")
        tod = np.mod(frame["unix_s"].to_numpy(dtype=float), day_s)
        order = np.argsort(tod)
        tod, rtt = tod[order], frame["rtt_s"].to_numpy(dtype=float)[order]
        self.day_s = day_s
        self.half = interval_s / 2.0
        self.tod = np.concatenate([tod - day_s, tod, tod + day_s])
        self.rtt = np.concatenate([rtt, rtt, rtt])
        self.samples = rtt

    def sample(self, times, rng):
        x = np.mod(np.asarray(times, dtype=float), self.day_s)
        lo = np.searchsorted(self.tod, x - self.half, side="left")
        hi = np.searchsorted(self.tod, x + self.half, side="right")
        empty = hi <= lo
        if empty.any():
            pos = np.clip(np.searchsorted(self.tod, x[empty]), 1, len(self.tod) - 1)
            left_closer = (x[empty] - self.tod[pos - 1]) <= (self.tod[pos] - x[empty])
            nearest = np.where(left_closer, pos - 1, pos)
            lo[empty], hi[empty] = nearest, nearest + 1
        pick = lo + np.floor(rng.random(len(x)) * (hi - lo)).astype(np.int64)
        return self.rtt[pick]
