import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values, resamples, confidence, seed=0):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(resamples, x.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(x.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def paired_test(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    if np.allclose(d, 0.0):
        return {"median_diff": 0.0, "statistic": float("nan"), "p": 1.0, "n": int(d.size)}
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"median_diff": float(np.median(d)), "statistic": float(res.statistic), "p": float(res.pvalue),
            "n": int(d.size)}


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()
