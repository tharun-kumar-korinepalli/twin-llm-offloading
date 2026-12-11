import argparse
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from twinoff.config import EDGE_NAME, RESULTS
from twinoff.experiment import METHODS, Context, Setting, is_dependent, load, run_once, save

RESCUES = tuple(f"adwin_rescue_{m}@{f:g}" for m in ("twin", "all", "risk") for f in (0.25, 0.5, 1))
ABLATIONS = ("adwin_rescue_twin_nofree@0.5", "adwin_rescue_twin_truelen@0.5", "adwin_rescue_random@0.5",
             "adwin_rescue_lifo@0.5", "oracle_rescue_twin@0.5")
SWEEP = ("static", "adwin", "oracle", "greedy", "edge_first", "cloud_only")
TABLE = ("adwin", "greedy", "adwin_rescue_twin@0.5", "adwin_rescue_random@0.5", "adwin_rescue_lifo@0.5")
CTX = None
OUT = None


def plan(kind, seeds, sweep_seeds):
    out = []
    if kind == "main":
        for slow in (True, False):
            out += [(Setting(1.0, 1.0, slow), s, m) for s in range(seeds) for m in METHODS + RESCUES + ABLATIONS]
            for x in (0.5, 2.0):
                out += [(Setting(x, 1.0, slow), s, m) for s in range(sweep_seeds)
                        for m in SWEEP + ("adwin_rescue_twin@0.5",)]
        for x in (0.5, 2.0, 4.0):
            out += [(Setting(1.0, x, False), s, m) for s in range(sweep_seeds) for m in SWEEP]
    else:
        for slow in (True, False):
            out += [(Setting(1.0, 1.0, slow), s, m) for s in range(seeds) for m in TABLE]
    return out


def init(out):
    global CTX, OUT
    CTX, OUT = Context(), out


def work(task):
    setting, seed, method = task
    if load(OUT, setting, method, seed) is not None:
        return task, 0.0, ""
    prior = load(OUT, setting, "adwin", seed) if is_dependent(method) else None
    started = time.perf_counter()
    try:
        result, hourly = run_once(CTX, setting, method, seed, prior)
    except Exception:
        return task, -1.0, traceback.format_exc(limit=3)
    save(result, hourly, OUT)
    return task, time.perf_counter() - started, ""


def cost(method):
    if method in ("static", "greedy", "edge_first", "cloud_only"):
        return 0
    return 2 if "rescue" in method else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["main", "table"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--sweep-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = str(RESULTS / "runs")
    tasks = plan(args.kind, args.seeds, args.sweep_seeds)
    ready = sorted([t for t in tasks if not is_dependent(t[2])], key=lambda t: -cost(t[2]))
    waiting = [t for t in tasks if is_dependent(t[2])]
    total, done = len(tasks), 0
    print(f"{EDGE_NAME} {args.kind}: {total} runs", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(out,)) as pool:
        running = {pool.submit(work, t) for t in ready}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                (setting, seed, method), sec, err = f.result()
                done += 1
                status = f"{sec:.0f}s" if not err else "FAILED"
                print(f"{time.strftime('%H:%M:%S')} {done}/{total} {setting.key()} s{seed} {method} {status}",
                      flush=True)
                if err:
                    print(err, flush=True)
                    continue
                if method == "adwin":
                    deps = [t for t in waiting if t[0] == setting and t[1] == seed]
                    waiting = [t for t in waiting if t not in deps]
                    running |= {pool.submit(work, t) for t in deps}
    print(f"{time.strftime('%H:%M:%S')} done {EDGE_NAME} {args.kind}", flush=True)


if __name__ == "__main__":
    main()
