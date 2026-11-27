import argparse
import json

from twinoff.config import DATA, load_params, service_classes
from twinoff.trace import Trace, build_cache, download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    params = load_params()
    classes = service_classes(params)
    raw, cache = DATA / "raw", DATA / "trace"
    if not args.skip_download:
        download(params["trace_urls"], raw)
    meta = build_cache(classes, raw, cache)
    trace = Trace.load(cache)
    stats = trace.stats(params["prefill_quantiles"])
    stats["meta"] = meta
    (DATA / "trace_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
