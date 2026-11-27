import argparse
import csv
import math
import socket
import time

from twinoff.config import PROFILES, load_params


def probe(host, port, timeout):
    start = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return time.perf_counter() - start
    except OSError:
        return math.nan


def main():
    cfg = load_params()["rtt"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=cfg["host"])
    ap.add_argument("--port", type=int, default=cfg["port"])
    ap.add_argument("--interval", type=float, default=cfg["interval_s"])
    ap.add_argument("--duration", type=float, default=cfg["duration_s"])
    ap.add_argument("--timeout", type=float, default=cfg["timeout_s"])
    ap.add_argument("--out", default=str(PROFILES / "rtt.csv"))
    args = ap.parse_args()
    socket.getaddrinfo(args.host, args.port)
    end = time.time() + args.duration
    tick = time.time()
    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["unix_s", "rtt_s"])
        while tick < end:
            stamp = time.time()
            writer.writerow([f"{stamp:.3f}", f"{probe(args.host, args.port, args.timeout):.6f}"])
            fh.flush()
            tick += args.interval
            time.sleep(max(0.0, tick - time.time()))


if __name__ == "__main__":
    main()
