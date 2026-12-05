"""Чтение метрик vLLM из /metrics.

Нужные счётчики: vllm:prefix_cache_queries, vllm:prefix_cache_hits (в токенах),
prompt_tokens, generation_tokens, num_preemptions. Из vllm:cache_config_info
берётся размер KV-кэша. Суффикс _total может быть, а может не быть.
"""
from __future__ import annotations

import re

_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

COUNTERS = {
    "queries": "vllm:prefix_cache_queries",
    "hits": "vllm:prefix_cache_hits",
    "prompt_tokens": "vllm:prompt_tokens",
    "generation_tokens": "vllm:generation_tokens",
    "preemptions": "vllm:num_preemptions",
}


def parse(text: str) -> list[tuple[str, dict[str, str], float]]:
    out = []
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        m = _LINE.match(ln)
        if not m:
            continue
        name, labels, val = m.groups()
        lab = dict(_LABEL.findall(labels or ""))
        try:
            out.append((name, lab, float(val)))
        except ValueError:
            continue
    return out


def _sum(samples, base: str) -> float:
    names = {base, base + "_total"}
    return sum(v for n, _, v in samples if n in names)


def snapshot(text: str) -> dict[str, float]:
    s = parse(text)
    snap = {k: _sum(s, v) for k, v in COUNTERS.items()}
    snap["kv_usage"] = _sum(s, "vllm:kv_cache_usage_perc")
    snap["running"] = _sum(s, "vllm:num_requests_running")
    snap["waiting"] = _sum(s, "vllm:num_requests_waiting")
    return snap


def delta(after: dict, before: dict) -> dict[str, float]:
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in COUNTERS}
    d["hit_rate"] = d["hits"] / d["queries"] if d["queries"] > 0 else float("nan")
    return d


def cache_info(text: str) -> dict[str, str]:
    for n, lab, _ in parse(text):
        if n == "vllm:cache_config_info":
            return lab
    return {}


def kv_capacity_tokens(text: str) -> int | None:
    info = cache_info(text)
    try:
        return int(float(info["num_gpu_blocks"])) * int(float(info["block_size"]))
    except (KeyError, ValueError):
        return None
