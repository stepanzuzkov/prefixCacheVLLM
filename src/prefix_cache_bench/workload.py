"""Генерация запросов с общим префиксом.

Промпт передаю списком id токенов (vLLM в /v1/completions это принимает),
так длины задаются точно и не зависят от токенизатора.

Запрос = общий префикс (P токенов) + уникальный хвост (L - P токенов).
P округляется вниз до кратного размеру блока, потому что vLLM кэширует
только полные блоки по 16 токенов. Префиксы генерируются заново для
каждого прогона, чтобы кэш от прошлых прогонов не давал попаданий.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class Request:
    idx: int
    prefix_id: int
    prompt: list[int]
    prefix_len: int
    send_at: float  # смещение момента отправки от начала прогона, с


def _rng(*parts) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


def prefix_len_for(sigma: float, total_len: int, block_size: int = 16) -> int:
    if not 0.0 <= sigma < 1.0:
        raise ValueError("sigma должна быть в [0, 1)")
    p = int(sigma * total_len) // block_size * block_size
    return min(p, total_len - block_size)  # хотя бы один блок уникального хвоста


def make_prefixes(run_id: str, k: int, prefix_len: int, low: int, high: int) -> list[list[int]]:
    rng = _rng(run_id, "prefixes")
    return [rng.integers(low, high, size=prefix_len).tolist() for _ in range(k)]


def poisson_offsets(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Времена отправки для пуассоновского потока, при rate=inf все сразу."""
    if np.isinf(rate):
        return np.zeros(n)
    gaps = rng.exponential(1.0 / rate, size=n)
    gaps[0] = 0.0
    return np.cumsum(gaps)


def build_requests(
    run_id: str,
    n: int,
    rate: float,
    total_len: int,
    sigma: float,
    n_prefixes: int,
    block_size: int = 16,
    low: int = 1000,
    high: int = 30000,
) -> list[Request]:
    p = prefix_len_for(sigma, total_len, block_size)
    s = total_len - p
    prefixes = make_prefixes(run_id, max(1, n_prefixes), p, low, high)
    rng = _rng(run_id, "requests")
    offsets = poisson_offsets(n, rate, rng)
    out = []
    for i in range(n):
        pid = int(rng.integers(0, len(prefixes)))
        suffix = rng.integers(low, high, size=s).tolist()
        out.append(Request(i, pid, prefixes[pid] + suffix, p, float(offsets[i])))
    return out


def warmup_requests(run_id: str, n_prefixes: int, total_len: int, sigma: float,
                    block_size: int = 16, low: int = 1000, high: int = 30000) -> list[Request]:
    """Прогрев: по одному запросу на префикс, одинаково для on и off."""
    p = prefix_len_for(sigma, total_len, block_size)
    if p == 0:
        return []
    prefixes = make_prefixes(run_id, max(1, n_prefixes), p, low, high)
    rng = _rng(run_id, "warmup")
    return [
        Request(-1 - i, i, pref + rng.integers(low, high, size=total_len - p).tolist(), p, 0.0)
        for i, pref in enumerate(prefixes)
    ]
