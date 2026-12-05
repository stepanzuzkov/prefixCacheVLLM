"""Чтение профилей из configs/profiles.toml."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = ROOT / "configs" / "profiles.toml"


@dataclass
class ServerCfg:
    port: int = 8000
    max_model_len: int = 4096
    dtype: str = "auto"
    gpu_memory_utilization: float = 0.90
    extra_args: list[str] = field(default_factory=list)


@dataclass
class CalibrationCfg:
    total_len: int = 2048
    burst_requests: int = 256


@dataclass
class E1Cfg:
    total_len: int = 2048
    sigmas: list[float] = field(default_factory=lambda: [0.0, 0.9])
    rhos: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    n_prefixes: int = 4
    burst: bool = True


@dataclass
class E2Cfg:
    total_len: int = 2048
    sigma: float = 0.9
    rho: float = 0.5
    pressures: list[float] = field(default_factory=lambda: [0.5, 2.0])
    extra_args: list[str] = field(default_factory=list)


@dataclass
class Profile:
    name: str
    backend: str
    model: str
    seeds: list[int]
    duration_s: float
    min_requests: int
    max_requests: int
    discard_frac: float
    output_len: int
    server: ServerCfg
    calibration: CalibrationCfg
    e1: E1Cfg
    e2: E2Cfg | None
    block_size: int = 16
    token_low: int = 1000      # диапазон id токенов для синтетических промптов:
    token_high: int = 30000    # обычные токены, далеко от служебных в конце словаря

    def n_requests(self, rate: float) -> int:
        n = int(round(rate * self.duration_s))
        return max(self.min_requests, min(self.max_requests, n))


def load_profile(name: str, path: Path | str | None = None, *,
                 model: str | None = None, port: int | None = None,
                 dtype: str | None = None) -> Profile:
    path = Path(path) if path else DEFAULT_PROFILES
    with open(path, "rb") as f:
        data = tomllib.load(f)
    if name not in data:
        raise KeyError(f"Профиль '{name}' не найден в {path}. Есть: {list(data)}")
    d = dict(data[name])
    server = ServerCfg(**d.pop("server", {}))
    calib = CalibrationCfg(**d.pop("calibration", {}))
    e1 = E1Cfg(**d.pop("e1", {}))
    e2_raw = d.pop("e2", None)
    e2 = E2Cfg(**e2_raw) if e2_raw else None
    if model:
        d["model"] = model
    if port:
        server.port = port
    if dtype:
        server.dtype = dtype
    return Profile(name=name, server=server, calibration=calib, e1=e1, e2=e2, **d)
