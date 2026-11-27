import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DAY_S = 86400
COLUMNS = ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]


def trace_file(key):
    return f"AzureLLMInferenceTrace_{key}_1week.csv"


def download(urls, raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for key, url in urls.items():
        dest = raw_dir / trace_file(key)
        if dest.exists():
            continue
        part = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(dest)


def read_csv(path, chunksize=4_000_000):
    stamps, prompt, output = [], [], []
    reader = pd.read_csv(path, usecols=COLUMNS, dtype={"ContextTokens": np.int32, "GeneratedTokens": np.int32},
                         chunksize=chunksize)
    for frame in reader:
        ts = pd.to_datetime(frame["TIMESTAMP"], format="ISO8601", utc=True).dt.as_unit("ns")
        stamps.append(ts.astype("int64").to_numpy())
        prompt.append(frame["ContextTokens"].to_numpy())
        output.append(frame["GeneratedTokens"].to_numpy())
    return np.concatenate(stamps), np.concatenate(prompt), np.concatenate(output)


def overlap_days(stamp_sets):
    day_ns = DAY_S * 1_000_000_000
    start = max(int(s.min()) for s in stamp_sets) // day_ns * day_ns
    end = -(-min(int(s.max()) for s in stamp_sets) // day_ns) * day_ns
    return start, end


def build_cache(classes, raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    parts = [read_csv(raw_dir / trace_file(c.trace)) for c in classes]
    start, end = overlap_days([s for s, _, _ in parts])
    t, p, g, c = [], [], [], []
    for idx, (stamps, prompt, output) in enumerate(parts):
        keep = (stamps >= start) & (stamps < end)
        t.append((stamps[keep] - start) / 1e9)
        p.append(prompt[keep])
        g.append(output[keep])
        c.append(np.full(int(keep.sum()), idx, dtype=np.int8))
    per_class = [int(x.size) for x in c]
    t, p, g, c = (np.concatenate(x) for x in (t, p, g, c))
    order = np.argsort(t, kind="stable")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in (("t", t[order].astype(np.float64)), ("p", p[order].astype(np.int32)),
                      ("g", g[order].astype(np.int32)), ("c", c[order].astype(np.int8))):
        np.save(out_dir / f"{name}.npy", arr)
    meta = {"start_utc": pd.Timestamp(start, unit="ns", tz="UTC").isoformat(),
            "end_utc": pd.Timestamp(end, unit="ns", tz="UTC").isoformat(),
            "days": int((end - start) // (DAY_S * 1_000_000_000)),
            "classes": [cl.name for cl in classes],
            "requests": int(len(t)),
            "requests_per_class": per_class}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


@dataclass
class Trace:
    t: np.ndarray
    p: np.ndarray
    g: np.ndarray
    c: np.ndarray
    meta: dict

    @classmethod
    def load(cls, directory, mmap=True):
        directory = Path(directory)
        mode = "r" if mmap else None
        arrays = {k: np.load(directory / f"{k}.npy", mmap_mode=mode) for k in ("t", "p", "g", "c")}
        return cls(meta=json.loads((directory / "meta.json").read_text()), **arrays)

    @property
    def days(self):
        return int(self.meta["days"])

    @property
    def duration(self):
        return float(self.days * DAY_S)

    @property
    def n_classes(self):
        return len(self.meta["classes"])

    def mean_rate(self):
        return len(self.t) / self.duration

    def thin(self, q, rng):
        keep = np.flatnonzero(rng.random(len(self.t)) < q)
        return Trace(np.asarray(self.t[keep]), np.asarray(self.p[keep]), np.asarray(self.g[keep]),
                     np.asarray(self.c[keep]), dict(self.meta))

    def window(self, t0, t1):
        lo, hi = np.searchsorted(self.t, [t0, t1])
        return Trace(self.t[lo:hi], self.p[lo:hi], self.g[lo:hi], self.c[lo:hi], dict(self.meta))

    def stats(self, quantiles):
        tokens = np.asarray(self.p, dtype=np.int64) + np.asarray(self.g, dtype=np.int64)
        return {"prompt_quantiles": [int(round(float(x))) for x in np.quantile(self.p, quantiles, method="nearest")],
                "prompt_median": int(np.quantile(self.p, 0.5, method="nearest")),
                "prompt_max": int(np.max(self.p)),
                "output_p99": int(np.quantile(self.g, 0.99, method="nearest")),
                "output_max": int(np.max(self.g)),
                "tokens_max": int(tokens.max()),
                "mean_rate_per_s": self.mean_rate(),
                "quantiles": list(quantiles)}
