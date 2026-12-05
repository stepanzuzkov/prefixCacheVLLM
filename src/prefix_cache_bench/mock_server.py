"""Заглушка вместо vLLM, чтобы прогонять пайплайн без GPU.

Цифры с неё не являются результатами, она нужна только для отладки и тестов.
Время шага: t0 + c_p * (prefill токены) + c_d * (число decode-запросов).
Кэш префиксов: хеши полных блоков по 16 токенов, вытеснение LRU.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class SimCfg:
    block_size: int = 16
    num_gpu_blocks: int = 8192
    prefix_caching: bool = True
    t0: float = 0.003
    c_prefill: float = 20e-6
    c_decode: float = 0.0004
    max_batched_tokens: int = 2048
    max_num_seqs: int = 64


@dataclass
class SimReq:
    prompt: list[int]
    max_tokens: int
    out: asyncio.Queue
    remaining_prefill: int = 0
    generated: int = 0
    hashes: list[int] = field(default_factory=list)


class Engine:
    def __init__(self, cfg: SimCfg):
        self.cfg = cfg
        self.cache: OrderedDict[int, None] = OrderedDict()
        self.waiting: list[SimReq] = []
        self.running: list[SimReq] = []
        self.counters = dict(queries=0, hits=0, prompt=0, gen=0)
        self.wake = asyncio.Event()

    def _hashes(self, prompt: list[int]) -> list[int]:
        bs, h, out = self.cfg.block_size, 0, []
        for i in range(0, len(prompt) - len(prompt) % bs, bs):
            h = hash((h, tuple(prompt[i:i + bs])))
            out.append(h)
        return out

    def submit(self, r: SimReq):
        r.hashes = self._hashes(r.prompt)
        self.waiting.append(r)
        self.wake.set()

    def _admit(self, r: SimReq):
        hit_blocks = 0
        if self.cfg.prefix_caching:
            for h in r.hashes:
                if h in self.cache:
                    self.cache.move_to_end(h)
                    hit_blocks += 1
                else:
                    break
        hit = hit_blocks * self.cfg.block_size
        if hit >= len(r.prompt):              # последний токен всегда пересчитывается
            hit -= self.cfg.block_size
        self.counters["queries"] += len(r.prompt)
        self.counters["hits"] += hit
        self.counters["prompt"] += len(r.prompt)
        r.remaining_prefill = len(r.prompt) - hit

    def _insert(self, r: SimReq):
        if not self.cfg.prefix_caching:
            return
        for h in r.hashes:
            self.cache[h] = None
            self.cache.move_to_end(h)
        while len(self.cache) > self.cfg.num_gpu_blocks:
            self.cache.popitem(last=False)

    async def loop(self):
        c = self.cfg
        while True:
            if not self.waiting and not self.running:
                self.wake.clear()
                await self.wake.wait()
            budget = c.max_batched_tokens
            decode = [r for r in self.running if r.remaining_prefill == 0]
            budget -= len(decode)
            while self.waiting and len(self.running) < c.max_num_seqs:
                r = self.waiting.pop(0)
                self._admit(r)
                self.running.append(r)
            prefill_tokens, finished_prefill = 0, []
            for r in self.running:
                if r.remaining_prefill > 0 and budget > 0:
                    take = min(budget, r.remaining_prefill)
                    r.remaining_prefill -= take
                    budget -= take
                    prefill_tokens += take
                    if r.remaining_prefill == 0:
                        finished_prefill.append(r)
            await asyncio.sleep(c.t0 + c.c_prefill * prefill_tokens + c.c_decode * len(decode))
            for r in finished_prefill:
                self._insert(r)
            for r in decode + finished_prefill:
                r.generated += 1
                self.counters["gen"] += 1
                done = r.generated >= r.max_tokens
                r.out.put_nowait(("tok", done))
                if done:
                    self.running.remove(r)

    def metrics_text(self) -> str:
        c, k = self.cfg, self.counters
        used = min(1.0, len(self.cache) / max(1, c.num_gpu_blocks))
        return "\n".join([
            "# mock vLLM metrics",
            f'vllm:cache_config_info{{block_size="{c.block_size}",num_gpu_blocks="{c.num_gpu_blocks}",'
            f'enable_prefix_caching="{c.prefix_caching}"}} 1.0',
            f'vllm:prefix_cache_queries_total{{model_name="mock"}} {k["queries"]}',
            f'vllm:prefix_cache_hits_total{{model_name="mock"}} {k["hits"]}',
            f'vllm:prompt_tokens_total{{model_name="mock"}} {k["prompt"]}',
            f'vllm:generation_tokens_total{{model_name="mock"}} {k["gen"]}',
            f'vllm:num_preemptions_total{{model_name="mock"}} 0',
            f'vllm:num_requests_running{{model_name="mock"}} {len(self.running)}',
            f'vllm:num_requests_waiting{{model_name="mock"}} {len(self.waiting)}',
            f'vllm:kv_cache_usage_perc{{model_name="mock"}} {used}',
            "",
        ])


async def _send(writer, status: int, body: bytes, ctype: str = "application/json"):
    writer.write(f"HTTP/1.1 {status} OK\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                 f"Connection: close\r\n\r\n".encode() + body)
    await writer.drain()


async def _chunk(writer, obj) -> None:
    data = (f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n").encode()
    writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
    await writer.drain()


def make_handler(engine: Engine):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            hdr = {ln.split(":", 1)[0].lower(): ln.split(":", 1)[1].strip() for ln in lines[1:] if ":" in ln}
            body = await reader.readexactly(int(hdr.get("content-length", 0))) if method == "POST" else b""
            if path == "/health":
                await _send(writer, 200, b"")
            elif path == "/v1/models":
                await _send(writer, 200, json.dumps({"data": [{"id": "mock-model"}]}).encode())
            elif path == "/metrics":
                await _send(writer, 200, engine.metrics_text().encode(), "text/plain")
            elif path == "/v1/completions" and method == "POST":
                req = json.loads(body)
                prompt = req["prompt"]
                r = SimReq(prompt=prompt, max_tokens=int(req.get("max_tokens", 16)), out=asyncio.Queue())
                engine.submit(r)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                while True:
                    _, done = await r.out.get()
                    await _chunk(writer, {"id": "x", "object": "text_completion", "created": int(time.time()),
                                          "choices": [{"index": 0, "text": " tok", "finish_reason":
                                                       "length" if done else None}]})
                    if done:
                        break
                await _chunk(writer, {"id": "x", "choices": [], "usage": {
                    "prompt_tokens": len(prompt), "completion_tokens": r.generated,
                    "total_tokens": len(prompt) + r.generated}})
                await _chunk(writer, "[DONE]")
                writer.write(b"0\r\n\r\n")
                await writer.drain()
            else:
                await _send(writer, 404, b"{}")
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
    return handle


async def serve(port: int, cfg: SimCfg):
    engine = Engine(cfg)
    asyncio.create_task(engine.loop())
    server = await asyncio.start_server(make_handler(engine), "127.0.0.1", port, backlog=4096)
    async with server:
        await server.serve_forever()


def main(argv=None):
    p = argparse.ArgumentParser(description="Мок vLLM (только для проверки конвейера)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--enable-prefix-caching", dest="pc", action="store_true", default=True)
    p.add_argument("--no-enable-prefix-caching", dest="pc", action="store_false")
    p.add_argument("--num-gpu-blocks-override", type=int, default=8192)
    a, _unknown = p.parse_known_args(argv)  # прочие флаги vllm serve игнорируются
    asyncio.run(serve(a.port, SimCfg(prefix_caching=a.pc, num_gpu_blocks=a.num_gpu_blocks_override)))


if __name__ == "__main__":
    main()
