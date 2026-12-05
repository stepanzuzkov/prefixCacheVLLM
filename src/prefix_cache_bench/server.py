"""Запуск и остановка vllm serve (или заглушки)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .client import http_get
from .config import Profile

HOST = "127.0.0.1"


def build_command(profile: Profile, cache_on: bool, extra_args: list[str]) -> list[str]:
    s = profile.server
    flag = "--enable-prefix-caching" if cache_on else "--no-enable-prefix-caching"
    if profile.backend == "mock":
        return [sys.executable, "-m", "prefix_cache_bench.mock_server", "--port", str(s.port), flag, *extra_args]
    if profile.backend != "vllm":
        raise ValueError(f"неизвестный backend {profile.backend}")
    exe = shutil.which("vllm")
    base = [exe, "serve"] if exe else [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
    return [
        *base, profile.model,
        "--host", HOST, "--port", str(s.port),
        "--max-model-len", str(s.max_model_len),
        "--dtype", s.dtype,
        "--gpu-memory-utilization", str(s.gpu_memory_utilization),
        "--seed", "0",
        flag,
        *s.extra_args, *extra_args,
    ]


class ServerProcess:
    def __init__(self, profile: Profile, cache_on: bool, extra_args: list[str], log_path: Path):
        self.profile, self.cache_on = profile, cache_on
        self.cmd = build_command(profile, cache_on, extra_args)
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    @property
    def port(self) -> int:
        return self.profile.server.port

    def start(self, timeout: float = 1800.0) -> None:
        if http_get(HOST, self.port, "/health")[0] == 200:
            raise RuntimeError(f"порт {self.port} уже занят, остановите сервер")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n# {time.ctime()}  {' '.join(self.cmd)}\n")
        log.flush()
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"сервер завершился с кодом {self.proc.returncode}; лог: {self.log_path}")
            if http_get(HOST, self.port, "/health", timeout=2)[0] == 200:
                return
            time.sleep(1.0 if self.profile.backend == "vllm" else 0.1)
        self.stop()
        raise TimeoutError(f"сервер не поднялся за {timeout} с; лог: {self.log_path}")

    def metrics(self) -> str:
        return http_get(HOST, self.port, "/metrics")[1]

    def stop(self) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=60)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=30)
        # дождаться освобождения порта
        for _ in range(100):
            if http_get(HOST, self.port, "/health", timeout=1)[0] == 0:
                break
            time.sleep(0.2)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
