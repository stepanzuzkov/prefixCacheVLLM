"""Асинхронный клиент для /v1/completions со стримингом (только stdlib).

TTFT считается на клиенте: от отправки запроса до первого SSE-события
с токеном. Chat-эндпоинт не использую, он сначала шлёт чанк с ролью.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field


@dataclass
class Result:
    ok: bool = False
    t_send: float = 0.0
    t_first: float = 0.0
    t_end: float = 0.0
    chunk_times: list[float] = field(default_factory=list)
    prompt_tokens: int = -1
    output_tokens: int = -1
    cached_tokens: int = -1
    error: str = ""

    @property
    def ttft(self) -> float:
        return self.t_first - self.t_send

    @property
    def e2e(self) -> float:
        return self.t_end - self.t_send

    def to_row(self) -> dict:
        d = asdict(self)
        ct = d.pop("chunk_times")
        gaps = [b - a for a, b in zip(ct, ct[1:])]
        n_out = self.output_tokens if self.output_tokens > 0 else len(ct)
        d["ttft"] = self.ttft if self.ok else float("nan")
        d["e2e"] = self.e2e if self.ok else float("nan")
        d["tpot"] = ((self.t_end - self.t_first) / (n_out - 1)) if self.ok and n_out > 1 else float("nan")
        d["itl_max"] = max(gaps) if gaps else float("nan")
        d["n_chunks"] = len(ct)
        return d


# ---------------------------------------------------------------- HTTP/SSE ---

async def _read_headers(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
    raw = await reader.readuntil(b"\r\n\r\n")
    lines = raw.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers


async def _iter_body(reader: asyncio.StreamReader, headers: dict[str, str]):
    if "chunked" in headers.get("transfer-encoding", "").lower():
        while True:
            size_line = await reader.readline()
            if not size_line:
                return
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readline()  # завершающий CRLF
                return
            data = await reader.readexactly(size)
            await reader.readexactly(2)
            yield data
    elif "content-length" in headers:
        yield await reader.readexactly(int(headers["content-length"]))
    else:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            yield data


class SSEParser:
    """Разбор SSE-потока по кускам."""

    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes) -> list[str]:
        self.buf += data.replace(b"\r\n", b"\n")
        events = []
        while b"\n\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n\n", 1)
            payload = [ln[5:].lstrip() for ln in raw.split(b"\n") if ln.startswith(b"data:")]
            if payload:
                events.append(b"\n".join(payload).decode("utf-8"))
        return events


async def stream_completion(host: str, port: int, payload: dict, timeout: float = 600.0) -> Result:
    res = Result()
    body = json.dumps(payload).encode()
    head = (
        f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Content-Type: application/json\r\nAccept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode()
    writer = None
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_connection(host, port, limit=2**24)
            res.t_send = time.perf_counter()
            writer.write(head + body)
            await writer.drain()
            status, headers = await _read_headers(reader)
            if status != 200:
                chunks = [c async for c in _iter_body(reader, headers)]
                res.error = f"HTTP {status}: {b''.join(chunks)[:300]!r}"
                return res
            parser = SSEParser()
            done = False
            async for chunk in _iter_body(reader, headers):
                for ev in parser.feed(chunk):
                    if ev.strip() == "[DONE]":
                        done = True
                        continue
                    obj = json.loads(ev)
                    now = time.perf_counter()
                    if obj.get("choices"):
                        if not res.chunk_times:
                            res.t_first = now
                        res.chunk_times.append(now)
                    usage = obj.get("usage")
                    if usage:
                        res.prompt_tokens = usage.get("prompt_tokens", -1)
                        res.output_tokens = usage.get("completion_tokens", -1)
                        det = usage.get("prompt_tokens_details") or {}
                        res.cached_tokens = det.get("cached_tokens", -1) if det else -1
                if done:
                    break
            res.t_end = time.perf_counter()
            res.ok = bool(res.chunk_times)
            if not res.ok:
                res.error = "пустой поток"
    except Exception as e:  # noqa: BLE001
        res.error = f"{type(e).__name__}: {e}"
        res.ok = False
    finally:
        if writer is not None:
            writer.close()
    return res


def make_payload(model: str, prompt: list[int], max_tokens: int) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,          # чтобы длина ответа всегда была max_tokens
        "stream": True,
        "stream_options": {"include_usage": True},
    }


# ------------------------------------------------------------ служебные GET ---

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get(host: str, port: int, path: str, timeout: float = 10.0) -> tuple[int, str]:
    try:
        with _NO_PROXY.open(f"http://{host}:{port}{path}", timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:  # noqa: BLE001
        return 0, ""
