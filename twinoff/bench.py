import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

KV_PATTERN = re.compile(r"KV cache size: ([\d,]+) tokens")
TOKEN_LOW, TOKEN_HIGH = 100, 10000


MIG_PATTERN = re.compile(r"MIG\s+(\d+)g\.(\d+)gb\s+Device\s+\d+:\s+\(UUID:\s+(MIG-[^)\s]+)\)")


def mig_uuid():
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    return dev if dev.startswith("MIG-") else None


def gpu_info():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    name, memory = (x.strip() for x in out.split(","))
    uuid = mig_uuid()
    if uuid is None:
        return name, int(float(memory))
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    for slices, gb, found in MIG_PATTERN.findall(listing):
        if found == uuid:
            return f"{name} MIG {slices}g.{gb}gb", int(gb) * 1024
    raise RuntimeError(f"MIG device {uuid} not found in nvidia-smi -L")


def default_max_num_seqs(name, memory_mib, rule):
    large = memory_mib / 1024.0 >= 70 and "a100" not in name.lower()
    return int(rule["from_70_gib"] if large else rule["below_70_gib"])


def vllm_version():
    from importlib.metadata import version
    return version("vllm")


def vllm_executable():
    found = shutil.which("vllm")
    if found:
        return found
    local = Path(sys.executable).parent / "vllm"
    if local.exists():
        return str(local)
    raise FileNotFoundError("vllm executable not found")


class Server:
    def __init__(self, model, port, max_model_len, max_num_seqs, log_path, extra=(), timeout_s=1800):
        self.model = model
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.args = [vllm_executable(), "serve", model, "--port", str(port), "--max-model-len", str(max_model_len),
                     "--max-num-seqs", str(max_num_seqs), "--no-enable-prefix-caching", "--seed", "0", *extra]
        self.log_path = Path(log_path)
        self.timeout_s = timeout_s
        self.proc = None
        self.kv_tokens = None

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.args, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self.proc.returncode}, see {self.log_path}")
            try:
                if httpx.get(f"{self.url}/health", timeout=5.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2.0)
        else:
            self.__exit__(None, None, None)
            raise TimeoutError("vLLM did not become healthy")
        self.log.flush()
        found = KV_PATTERN.findall(self.log_path.read_text(errors="replace"))
        if not found:
            raise RuntimeError(f"KV cache size not found in {self.log_path}")
        self.kv_tokens = int(found[-1].replace(",", ""))
        return self

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


class PowerSampler:
    def __init__(self, interval_ms=100, args=None):
        self.args = args or ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                             f"-lms={interval_ms}"]
        self.values = []

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.values.append(float(line.strip()))
            except ValueError:
                continue

    def __enter__(self):
        self.proc = subprocess.Popen(self.args, stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.thread.join(timeout=10)

    def mean(self):
        return float(np.mean(self.values)) if self.values else float("nan")


@dataclass
class Timing:
    sent: float
    first: float
    last: float
    tokens: int

    @property
    def ttft(self):
        return self.first - self.sent

    @property
    def tpot(self):
        return (self.last - self.first) / (self.tokens - 1) if self.tokens > 1 else float("nan")


def prompt_ids(rng, length):
    return rng.integers(TOKEN_LOW, TOKEN_HIGH, size=int(length)).tolist()


async def stream(client, server, ids, max_tokens, on_first=None):
    payload = {"model": server.model, "prompt": ids, "max_tokens": int(max_tokens), "min_tokens": int(max_tokens),
               "ignore_eos": True, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    sent = time.perf_counter()
    first = last = None
    chunks = 0
    usage = None
    async with client.stream("POST", f"{server.url}/v1/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            now = time.perf_counter()
            if obj.get("choices"):
                if first is None:
                    first = now
                    if on_first is not None:
                        on_first()
                last = now
                chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
    tokens = int(usage["completion_tokens"]) if usage else chunks
    return Timing(sent, first, last, tokens)


def client():
    return httpx.AsyncClient(timeout=httpx.Timeout(None), limits=httpx.Limits(max_connections=None,
                                                                              max_keepalive_connections=None))


class Holder:
    def __init__(self, cli, server, count, prompt_len, decode_tokens, rng):
        self.cli = cli
        self.server = server
        self.count = count
        self.prompt_len = prompt_len
        self.decode_tokens = decode_tokens
        self.rng = rng
        self.stop = asyncio.Event()
        self.started = 0
        self.ready = asyncio.Event()
        self.tasks = []

    def _first(self):
        self.started += 1
        if self.started >= self.count:
            self.ready.set()

    async def _slot(self, initial):
        on_first = self._first if initial else None
        while not self.stop.is_set():
            await stream(self.cli, self.server, prompt_ids(self.rng, self.prompt_len), self.decode_tokens, on_first)
            on_first = None
            await asyncio.sleep(0)

    async def __aenter__(self):
        if self.count == 0:
            self.ready.set()
            return self
        self.tasks = [asyncio.create_task(self._slot(True)) for _ in range(self.count)]
        await self.ready.wait()
        return self

    async def __aexit__(self, *exc):
        self.stop.set()
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


def fits(m, prompt, prompt_median, decode_tokens, kv_tokens):
    return kv_tokens is None or m * (prompt_median + decode_tokens) + prompt <= kv_tokens


async def measure_prefill(server, running, prompts, reps, prompt_median, decode_tokens, seed, kv_tokens=None):
    rows = []
    rng = np.random.default_rng(seed)
    async with client() as cli:
        for m in running:
            async with Holder(cli, server, m, prompt_median, decode_tokens, rng):
                for p in prompts:
                    if not fits(m, p, prompt_median, decode_tokens, kv_tokens):
                        continue
                    for r in range(reps):
                        t = await stream(cli, server, prompt_ids(rng, p), 1)
                        rows.append((m, p, r, t.ttft))
    return rows


async def measure_decode(server, running, reps, prompt_median, decode_tokens, seed, power=None, sampler=None):
    rows = []
    rng = np.random.default_rng(seed)
    async with client() as cli:
        for m in running:
            if m < 1:
                continue
            for r in range(reps):
                if sampler is not None:
                    with sampler() as ps:
                        batch = await asyncio.gather(*[stream(cli, server, prompt_ids(rng, prompt_median),
                                                              decode_tokens) for _ in range(m)])
                    power.append((m, r, ps.mean(), len(ps.values)))
                else:
                    batch = await asyncio.gather(*[stream(cli, server, prompt_ids(rng, prompt_median), decode_tokens)
                                                   for _ in range(m)])
                rows.extend((m, r, t.tpot) for t in batch)
    return rows


def idle_power(seconds, reps):
    rows = []
    for r in range(reps):
        with PowerSampler() as ps:
            time.sleep(seconds)
        rows.append((0, r, ps.mean(), len(ps.values)))
    return rows


async def replay(server, t, p, g, start):
    rng = np.random.default_rng(0)
    out = [None] * len(t)
    origin = time.perf_counter()

    async def one(i, cli):
        delay = (t[i] - start) - (time.perf_counter() - origin)
        if delay > 0:
            await asyncio.sleep(delay)
        out[i] = await stream(cli, server, prompt_ids(rng, p[i]), g[i])

    async with client() as cli:
        await asyncio.gather(*[one(i, cli) for i in range(len(t))])
    return out


def running_grid(max_running):
    grid = {0, max_running}
    k = 1
    while k < max_running:
        grid.add(k)
        k *= 2
    return sorted(x for x in grid if x >= 0)
