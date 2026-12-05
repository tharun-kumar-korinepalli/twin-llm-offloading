import numpy as np

from .simulator import EDGE, FORCED


def summarize(rec, w, system, eval_start, end, bin_s):
    K = system.n_classes
    sel = w.t >= eval_start
    t = np.asarray(w.t[sel])
    c = np.asarray(w.c[sel], dtype=np.int64)
    meet = rec.meet[sel]
    cost = rec.cost[sel]
    place = rec.place[sel]
    nb = int(np.ceil((end - eval_start) / bin_s))
    bins = np.minimum(((t - eval_start) // bin_s).astype(np.int64), nb - 1)
    out = {"requests": int(sel.sum()), "requests_per_class": np.bincount(c, minlength=K)[:K].tolist(),
           "attainment": [], "hours_below_target": [], "ttft_p90": [], "tpot_p90": [],
           "edge_share": float(np.mean(place == EDGE)) if place.size else float("nan"),
           "forced_share": float(np.mean(place == FORCED)) if place.size else float("nan"),
           "migrated_share": float(np.mean(rec.migrated[sel] & ~rec.preempted[sel])) if place.size else float("nan"),
           "preempted_share": float(np.mean(rec.preempted[sel])) if place.size else float("nan"),
           "stall_p50": stat(rec.stall[sel], 0.5), "stall_p99": stat(rec.stall[sel], 0.99),
           "stall_over_tpot_slo": float(np.mean(rec.stall[sel][np.isfinite(rec.stall[sel])]
                                                > system.tpot_slo[c[np.isfinite(rec.stall[sel])]]))
           if np.isfinite(rec.stall[sel]).any() else float("nan"),
           "cost_usd": float(cost.sum()),
           "cost_usd_per_1k": float(cost.sum() / max(sel.sum(), 1) * 1000.0)}
    hourly = {"cost": np.bincount(bins, weights=cost, minlength=nb)[:nb],
              "count": np.zeros((K, nb)), "meet": np.zeros((K, nb))}
    for k in range(K):
        mk = c == k
        out["attainment"].append(float(meet[mk].mean()) if mk.any() else float("nan"))
        cnt = np.bincount(bins[mk], minlength=nb)[:nb].astype(float)
        hit = np.bincount(bins[mk], weights=meet[mk].astype(float), minlength=nb)[:nb]
        hourly["count"][k], hourly["meet"][k] = cnt, hit
        live = cnt > 0
        rate = np.divide(hit, cnt, out=np.zeros(nb), where=live)
        out["hours_below_target"].append(float(np.mean(rate[live] < system.target)) if live.any() else float("nan"))
        ttft = rec.ttft[sel][mk]
        tpot = rec.tpot[sel][mk]
        out["ttft_p90"].append(float(np.nanquantile(ttft, 0.9)) if np.isfinite(ttft).any() else float("nan"))
        out["tpot_p90"].append(float(np.nanquantile(tpot, 0.9)) if np.isfinite(tpot).any() else float("nan"))
    out["min_attainment"] = float(np.nanmin(out["attainment"]))
    out["goodput_score"] = goodput_score(out["attainment"], out["requests_per_class"], system.target)
    return out, hourly


def stat(values, q):
    v = values[np.isfinite(values)]
    return float(np.quantile(v, q)) if v.size else float("nan")


def window(rec, w, t0, t1):
    lo, hi = np.searchsorted(w.t, [t0, t1])
    return {"w_t": np.asarray(w.t[lo:hi]), "w_c": np.asarray(w.c[lo:hi]), "w_meet": rec.meet[lo:hi],
            "w_done": rec.t_done[lo:hi], "w_place": rec.place[lo:hi], "w_migrated": rec.migrated[lo:hi],
            "w_t_migrate": rec.t_migrate[lo:hi],
            "w_index": np.arange(lo, hi)}


def goodput_score(attainment, counts, target):
    att = np.asarray(attainment, dtype=float)
    n = np.asarray(counts, dtype=float)
    live = (n > 0) & np.isfinite(att)
    return float(np.sum(n[live] * np.minimum(att[live], target)) / n[live].sum()) if live.any() else float("nan")


def twin_accuracy(updates, rec, w, system, end):
    K = system.n_classes
    times = [u["t"] for u in updates] + [end]
    rows = []
    for u, t0, t1 in zip(updates, times[:-1], times[1:]):
        lo, hi = np.searchsorted(w.t, [t0, t1])
        if hi <= lo:
            continue
        c = np.asarray(w.c[lo:hi], dtype=np.int64)
        meet = rec.meet[lo:hi]
        realized = [float(meet[c == k].mean()) if (c == k).any() else float("nan") for k in range(K)]
        rows.append({"t0": t0, "t1": t1, "requests": int(hi - lo),
                     "predicted_attainment": u["predicted_attainment"], "realized_attainment": realized,
                     "predicted_cost_per_request": u["predicted_cost_per_request"],
                     "realized_cost_per_request": float(rec.cost[lo:hi].mean())})
    return rows
