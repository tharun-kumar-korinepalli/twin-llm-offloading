import argparse
import asyncio
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from twinoff.bench import (PowerSampler, Server, default_max_num_seqs, gpu_info, idle_power, measure_decode, mig_uuid,
                           measure_prefill, running_grid, vllm_version)
from twinoff.config import DATA, EDGE_DIR, PROFILES, ROOT, load_params


def background_process():
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "gpu_load.py")], stdout=subprocess.PIPE, text=True)
    if proc.stdout.readline().strip() != "ready":
        raise RuntimeError("background GPU load did not start")
    return proc


def save(rows, columns, path):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def main():
    params = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["edge", "cloud"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--reps", type=int, default=params["measure_repetitions"])
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--server-arg", action="append", default=[])
    args = ap.parse_args()
    model = args.model or params[f"{args.role}_model"]
    stats = json.loads((DATA / "trace_stats.json").read_text())
    prompts = sorted(set(stats["prompt_quantiles"]) | {stats["tokens_max"]})
    p_med, decode_tokens = stats["prompt_median"], stats["output_p99"]
    max_model_len = stats["tokens_max"] + 1
    out = PROFILES / (EDGE_DIR if args.role == "edge" else args.role)
    out.mkdir(parents=True, exist_ok=True)
    name, memory = gpu_info()
    max_seqs = default_max_num_seqs(name, memory, params["max_num_seqs_default"])
    load = background_process() if args.background else None
    started = datetime.now(timezone.utc).isoformat()
    try:
        extra = params["vllm_server_args"] + args.server_arg
        with Server(model, args.port, max_model_len, max_seqs, out / "server.log", extra) as srv:
            per_request = p_med + decode_tokens
            max_running = int(min(max_seqs - 1, (srv.kv_tokens - p_med - 1) // per_request))
            if max_running < 1:
                raise RuntimeError("KV cache cannot hold one background request next to a median prompt")
            grid = running_grid(max_running)
            meta = {"role": args.role, "model": model, "vllm_version": vllm_version(), "gpu_name": name,
                    "gpu_memory_mib": memory, "kv_cache_tokens": srv.kv_tokens, "max_num_seqs": max_seqs,
                    "max_model_len": max_model_len, "prompt_median": p_med, "decode_tokens": decode_tokens,
                    "prompts": prompts, "running": grid, "repetitions": args.reps, "background": args.background,
                    "server_args": srv.args, "mig": mig_uuid() is not None, "started_utc": started}
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
            pre = asyncio.run(measure_prefill(srv, grid, prompts, args.reps, p_med, decode_tokens, 1, srv.kv_tokens))
            save(pre, ["running", "prompt_tokens", "rep", "ttft_s"], out / "prefill.csv")
            power = idle_power(5.0, args.reps)
            dec = asyncio.run(measure_decode(srv, grid, args.reps, p_med, decode_tokens, 2, power, PowerSampler))
            save(dec, ["running", "rep", "tpot_s"], out / "decode.csv")
            if mig_uuid() is None:
                save(power, ["running", "rep", "watts", "samples"], out / "power.csv")
            if load is not None:
                load.send_signal(signal.SIGUSR1)
                time.sleep(5.0)
                pre_bg = asyncio.run(measure_prefill(srv, [0], prompts, args.reps, p_med, decode_tokens, 3))
                save(pre_bg, ["running", "prompt_tokens", "rep", "ttft_s"], out / "prefill_bg.csv")
                dec_bg = asyncio.run(measure_decode(srv, grid, args.reps, p_med, decode_tokens, 4))
                save(dec_bg, ["running", "rep", "tpot_s"], out / "decode_bg.csv")
                load.send_signal(signal.SIGUSR2)
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
    finally:
        if load is not None:
            load.send_signal(signal.SIGTERM)
            load.wait(timeout=60)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
