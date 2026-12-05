"""Запуск экспериментов: калибровка, E1 (нагрузка и доля префикса), E2 (давление на кэш).

Результаты пишутся в jsonl построчно, поэтому прерванный прогон можно продолжить.
В папке прогона: manifest.json, calibration.json, runs.jsonl, requests.jsonl, logs/.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from . import metrics as M
from .client import http_get, make_payload, stream_completion
from .config import Profile
from .server import HOST, ServerProcess
from .workload import build_requests, prefix_len_for, warmup_requests


@dataclass(frozen=True)
class RunSpec:
    exp: str            # e1 | e2
    cache: bool
    sigma: float
    rho: float          # доля от C_off; для burst = inf
    seed: int
    pressure: float | None = None

    @property
    def burst(self) -> bool:
        return math.isinf(self.rho)

    @property
    def wkey(self) -> str:
        """Ключ без режима кэша, чтобы у on и off были одинаковые запросы."""
        r = "burst" if self.burst else f"{self.rho:g}"
        p = "" if self.pressure is None else f"_p{self.pressure:g}"
        return f"{self.exp}_s{self.sigma:g}_r{r}{p}_seed{self.seed}"

    @property
    def run_id(self) -> str:
        return f"{self.wkey}_{'on' if self.cache else 'off'}"


def plan(profile: Profile, only: set[str] | None = None) -> list[RunSpec]:
    runs = []
    for cache in (False, True):
        if not only or "e1" in only:
            rhos = list(profile.e1.rhos) + ([math.inf] if profile.e1.burst else [])
            for s in profile.e1.sigmas:
                for r in rhos:
                    for seed in profile.seeds:
                        runs.append(RunSpec("e1", cache, s, r, seed))
        if profile.e2 and (not only or "e2" in only):
            for pi in profile.e2.pressures:
                for seed in profile.seeds:
                    runs.append(RunSpec("e2", cache, profile.e2.sigma, profile.e2.rho, seed, pi))
    return runs


def estimate_seconds(profile: Profile, runs: list[RunSpec], c_off: float | None = None) -> float:
    total = 0.0
    for r in runs:
        if r.burst:
            total += 0.3 * profile.duration_s
        else:
            rate = r.rho * (c_off or 1.0)
            total += profile.n_requests(rate) / rate if c_off else profile.duration_s
        total += 5.0
    return total


# --------------------------------------------------------------- окружение ---

def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "time": time.ctime()}
    for pkg in ("vllm", "torch", "transformers"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    try:
        env["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        env["gpu"] = None
    return env


# ------------------------------------------------------------- исполнение ---

async def _fire(reqs, profile: Profile, port: int):
    t0 = time.perf_counter() + 0.05
    model = profile.model

    async def one(r):
        delay = t0 + r.send_at - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        res = await stream_completion(HOST, port, make_payload(model, r.prompt, profile.output_len))
        return r, res

    out = await asyncio.gather(*(one(r) for r in reqs))
    return t0, out


async def _warm(reqs, profile: Profile, port: int, concurrency: int = 8):
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            return await stream_completion(HOST, port, make_payload(profile.model, r.prompt, 1))

    res = await asyncio.gather(*(one(r) for r in reqs))
    bad = [x.error for x in res if not x.ok]
    if bad:
        raise RuntimeError(f"ошибки прогрева: {bad[:3]}")


def _wait_idle(srv: ServerProcess, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = M.snapshot(srv.metrics())
        if s["running"] == 0 and s["waiting"] == 0:
            return
        time.sleep(0.2)


def _pct(a, q):
    a = np.asarray([x for x in a if x == x])
    return float(np.percentile(a, q)) if len(a) else float("nan")


def execute_run(spec_fields: dict, reqs, warm, profile: Profile, srv: ServerProcess,
                run_dir: Path, extra: dict) -> dict:
    _wait_idle(srv)
    if warm:
        asyncio.run(_warm(warm, profile, srv.port))
        _wait_idle(srv)
    before = M.snapshot(srv.metrics())
    t0, results = asyncio.run(_fire(reqs, profile, srv.port))
    after = M.snapshot(srv.metrics())
    d = M.delta(after, before)

    n_disc = int(len(reqs) * profile.discard_frac)
    rows = []
    for r, res in results:
        row = res.to_row()
        row.update(run_id=spec_fields["run_id"], idx=r.idx, prefix_id=r.prefix_id, prefix_len=r.prefix_len,
                   prompt_len=len(r.prompt), t_sched=r.send_at, measured=r.idx >= n_disc)
        for k in ("t_send", "t_first", "t_end"):
            row[k] = row[k] - t0 if row[k] else float("nan")
        rows.append(row)
    with open(run_dir / "requests.jsonl", "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ok = [x for x in rows if x["ok"]]
    meas = [x for x in ok if x["measured"]]
    span = (max(x["t_end"] for x in ok) - min(x["t_send"] for x in ok)) if ok else float("nan")
    out_tok = sum(max(0, x["output_tokens"]) for x in ok)
    in_tok = sum(x["prompt_len"] for x in ok)
    bad_len = sum(1 for x in ok if x["prompt_tokens"] not in (-1, x["prompt_len"]))
    ttft = [x["ttft"] for x in meas]
    summary = {
        **spec_fields, **extra,
        "n": len(rows), "n_ok": len(ok), "n_err": len(rows) - len(ok), "n_measured": len(meas),
        "span_s": span,
        "throughput_rps": len(ok) / span if span and span > 0 else float("nan"),
        "output_tok_s": out_tok / span if span and span > 0 else float("nan"),
        "total_tok_s": (out_tok + in_tok) / span if span and span > 0 else float("nan"),
        "ttft_mean": float(np.nanmean(ttft)) if ttft else float("nan"),
        **{f"ttft_p{q}": _pct(ttft, q) for q in (50, 90, 95, 99)},
        "tpot_p50": _pct([x["tpot"] for x in meas], 50),
        "e2e_p50": _pct([x["e2e"] for x in meas], 50),
        "srv_hit_rate": d["hit_rate"], "srv_queries": d["queries"], "srv_hits": d["hits"],
        "srv_prompt_tokens": d["prompt_tokens"], "srv_preemptions": d["preemptions"],
        "prompt_len_mismatch": bad_len,
        # насколько клиент опаздывает с отправкой
        "send_lag_p99_ms": _pct([(x["t_send"] - x["t_sched"]) * 1e3 for x in ok], 99),
        "errors_sample": [x["error"] for x in rows if not x["ok"]][:3],
    }
    return summary


def _done_ids(run_dir: Path) -> set[str]:
    p = run_dir / "runs.jsonl"
    if not p.exists():
        return set()
    return {json.loads(ln)["run_id"] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}


def _append_run(run_dir: Path, row: dict) -> None:
    with open(run_dir / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _fmt(row: dict) -> str:
    return (f"n_ok={row['n_ok']}/{row['n']}  thr={row['throughput_rps']:.2f} req/s  "
            f"TTFT p50={row['ttft_p50'] * 1e3:.1f} ms p95={row['ttft_p95'] * 1e3:.1f} ms  "
            f"hit={row['srv_hit_rate']:.3f}")


def calibrate(profile: Profile, srv: ServerProcess, run_dir: Path, exp: str) -> float:
    """Макс. пропускная способность без кэша (все запросы сразу, sigma=0)."""
    c = profile.calibration
    total_len = profile.e1.total_len if exp == "e1" else profile.e2.total_len
    reqs = build_requests(f"{profile.name}_calib_{exp}", c.burst_requests, math.inf, total_len, 0.0, 1,
                          profile.block_size, profile.token_low, profile.token_high)
    fields = {"run_id": f"calibration_{exp}", "exp": "calib", "cache": False, "sigma": 0.0,
              "rho": "burst", "seed": 0, "total_len": total_len}
    row = execute_run(fields, reqs, [], profile, srv, run_dir, {})
    if row["n_err"]:
        raise RuntimeError(f"ошибки в калибровке: {row['errors_sample']}")
    c_off = row["throughput_rps"]
    path = run_dir / "calibration.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[exp] = {"c_off_rps": c_off, "row": row}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    print(f"[calibration {exp}] C_off = {c_off:.2f} req/s  ({_fmt(row)})", flush=True)
    return c_off


def run_all(profile: Profile, run_dir: Path, only: set[str] | None = None, resume: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    man_path = run_dir / "manifest.json"
    if not man_path.exists():
        man_path.write_text(json.dumps({"profile": dataclasses.asdict(profile), "env": environment()},
                                       indent=2, ensure_ascii=False))
    done = _done_ids(run_dir) if resume else set()
    runs = plan(profile, only)
    random.Random(f"order-{profile.name}").shuffle(runs)   # перемешиваем порядок прогонов

    calib_path = run_dir / "calibration.json"
    calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}

    groups = [("e1", False), ("e1", True), ("e2", False), ("e2", True)]
    for exp, cache in groups:
        todo = [r for r in runs if r.exp == exp and r.cache == cache and r.run_id not in done]
        need_calib = exp not in calib and not cache
        if not todo:
            continue
        if exp not in calib and cache:
            raise RuntimeError(f"нет калибровки для {exp}: группа {exp}/off должна идти первой")
        extra_args = profile.e2.extra_args if exp == "e2" and profile.e2 else []
        log = run_dir / "logs" / f"server_{exp}_{'on' if cache else 'off'}.log"
        print(f"\n=== {exp} cache={'ON' if cache else 'OFF'}: {len(todo)} прогонов; запуск сервера ===", flush=True)
        with ServerProcess(profile, cache, extra_args, log) as srv:
            text = srv.metrics()
            kv_tokens = M.kv_capacity_tokens(text)
            info = M.cache_info(text)
            # прогрев сервера
            asyncio.run(_warm(build_requests(f"{profile.name}_gw_{exp}", 16, math.inf, 512, 0.0, 1,
                                             profile.block_size, profile.token_low, profile.token_high),
                              profile, srv.port))
            if need_calib:
                calib[exp] = {"c_off_rps": calibrate(profile, srv, run_dir, exp)}
            c_off = calib[exp]["c_off_rps"]
            for i, spec in enumerate(todo, 1):
                total_len = profile.e1.total_len if exp == "e1" else profile.e2.total_len
                p_len = prefix_len_for(spec.sigma, total_len, profile.block_size)
                if exp == "e1":
                    k = profile.e1.n_prefixes
                else:
                    if not kv_tokens:
                        raise RuntimeError("нет vllm:cache_config_info, не получится посчитать размер KV-кэша для E2")
                    k = max(1, round(spec.pressure * kv_tokens / max(p_len, 1)))
                rate = math.inf if spec.burst else spec.rho * c_off
                n = profile.calibration.burst_requests if spec.burst else profile.n_requests(rate)
                reqs = build_requests(spec.wkey, n, rate, total_len, spec.sigma, k,
                                      profile.block_size, profile.token_low, profile.token_high)
                warm = warmup_requests(spec.wkey, k, total_len, spec.sigma,
                                       profile.block_size, profile.token_low, profile.token_high)
                fields = {"run_id": spec.run_id, "wkey": spec.wkey, "exp": exp, "cache": cache,
                          "sigma": spec.sigma, "rho": "burst" if spec.burst else spec.rho,
                          "pressure": spec.pressure, "seed": spec.seed, "total_len": total_len,
                          "prefix_len": p_len, "n_prefixes": k}
                extra = {"offered_rps": rate if not spec.burst else None, "c_off_rps": c_off,
                         "kv_capacity_tokens": kv_tokens,
                         "server_prefix_caching": info.get("enable_prefix_caching")}
                t = time.time()
                row = execute_run(fields, reqs, warm, profile, srv, run_dir, extra)
                _append_run(run_dir, row)
                print(f"[{exp} {'on ' if cache else 'off'} {i}/{len(todo)}] {spec.wkey}: {_fmt(row)}  "
                      f"({time.time() - t:.0f} s)", flush=True)
    print("\nГотово:", run_dir, flush=True)


def doctor(profile: Profile) -> list[str]:
    """Проверка окружения."""
    problems = []
    env = environment()
    print(json.dumps(env, indent=2, ensure_ascii=False))
    if profile.backend == "vllm":
        if not env.get("vllm"):
            problems.append("vllm не установлен: pip install vllm")
        if not env.get("gpu"):
            problems.append("nvidia-smi не найден, похоже нет GPU")
        try:
            help_text = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True,
                                       timeout=300).stdout
            if help_text:
                for flag in ("--no-enable-prefix-caching", "--num-gpu-blocks-override"):
                    if flag.lstrip("-").replace("no-", "") not in help_text:
                        problems.append(f"флаг {flag} не найден в `vllm serve --help`, проверьте версию vllm")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    if http_get(HOST, profile.server.port, "/health")[0] == 200:
        problems.append(f"порт {profile.server.port} занят работающим сервером")
    for p in problems:
        print("ПРОБЛЕМА:", p)
    if not problems:
        print("OK")
    return problems
