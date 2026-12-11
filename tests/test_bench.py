import asyncio
import json

import httpx
import pytest

from twinoff import bench


class FakeServer:
    model = "fixture"
    url = "http://fake"


def sse(tokens):
    lines = []
    for k in range(tokens):
        lines.append("data: " + json.dumps({"choices": [{"index": 0, "text": f"t{k}"}]}))
    lines.append("data: " + json.dumps({"choices": [], "usage": {"completion_tokens": tokens}}))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def handler(request):
    body = json.loads(request.content)
    assert body["stream"] and body["ignore_eos"] and body["min_tokens"] == body["max_tokens"]
    assert all(bench.TOKEN_LOW <= x < bench.TOKEN_HIGH for x in body["prompt"])
    return httpx.Response(200, content=sse(body["max_tokens"]), headers={"content-type": "text/event-stream"})


@pytest.fixture
def mock_client(monkeypatch):
    def make():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(bench, "client", make)


def test_stream_counts_tokens(mock_client):
    async def go():
        async with bench.client() as cli:
            return await bench.stream(cli, FakeServer(), [200] * 10, 7)
    t = asyncio.run(go())
    assert t.tokens == 7
    assert t.first >= t.sent and t.last >= t.first
    assert t.ttft >= 0


def test_measure_prefill_and_decode_rows(mock_client):
    pre = asyncio.run(bench.measure_prefill(FakeServer(), [0, 2], [10, 50], 3, 20, 5, 0))
    assert len(pre) == 2 * 2 * 3
    assert {r[0] for r in pre} == {0, 2}
    dec = asyncio.run(bench.measure_decode(FakeServer(), [0, 1, 4], 2, 20, 5, 0))
    assert len(dec) == (1 + 4) * 2


def test_kv_pattern_matches_vllm_log_line():
    line = ("INFO 11-27 10:00:00 [kv_cache_utils.py:1169] GPU KV cache size: 123,456 tokens, "
            "Maximum concurrency for 12,691 tokens per request: 9.73x")
    assert bench.KV_PATTERN.findall(line) == ["123,456"]


def test_running_grid_is_powers_of_two_and_max():
    assert bench.running_grid(20) == [0, 1, 2, 4, 8, 16, 20]
    assert bench.running_grid(1) == [0, 1]


def test_default_max_num_seqs_rule():
    rule = {"below_70_gib": 256, "from_70_gib": 1024}
    assert bench.default_max_num_seqs("NVIDIA RTX 5000 Ada Generation Laptop GPU", 16376, rule) == 256
    assert bench.default_max_num_seqs("NVIDIA RTX PRO 6000 Blackwell", 97887, rule) == 1024
    assert bench.default_max_num_seqs("NVIDIA A100-SXM4-80GB", 81920, rule) == 256


def test_power_sampler_parses_numbers():
    import sys
    import time
    cmd = [sys.executable, "-c", "print('10.5'); print('[N/A]'); print('12.5', flush=True); import time; time.sleep(5)"]
    with bench.PowerSampler(args=cmd) as ps:
        time.sleep(1.0)
    assert ps.mean() == pytest.approx(11.5)


def test_decode_with_power_records_rows(mock_client):
    rows = []

    class FakeSampler:
        def __enter__(self):
            self.values = [30.0, 32.0]
            return self

        def __exit__(self, *exc):
            pass

        def mean(self):
            return 31.0

    dec = asyncio.run(bench.measure_decode(FakeServer(), [1, 2], 2, 20, 5, 0, rows, FakeSampler))
    assert len(dec) == (1 + 2) * 2
    assert rows == [(1, 0, 31.0, 2), (1, 1, 31.0, 2), (2, 0, 31.0, 2), (2, 1, 31.0, 2)]


def test_fits_checks_kv_room():
    assert bench.fits(2, 100, 50, 10, 220)
    assert not bench.fits(2, 101, 50, 10, 220)
    assert bench.fits(100, 10**6, 50, 10, None)
