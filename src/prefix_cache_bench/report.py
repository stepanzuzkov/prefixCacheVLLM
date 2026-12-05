"""Сборка отчёта research.md и csv-таблиц."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import plots as P


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    if df is None or df.empty:
        return "_нет данных_\n"
    fmt = fmt or {}
    cols = list(df.columns)

    def cell(c, v):
        if isinstance(v, (float, np.floating)):
            if not math.isfinite(v):
                return "-"
            return format(v, fmt.get(c, ".3g"))
        if isinstance(v, (bool, np.bool_)):
            return "on" if v else "off"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell(c, row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, slo_ms: float | None = None, n_boot: int = 2000) -> Path:
    run_dir = Path(run_dir)
    res = A.analyze(run_dir, slo_ms, n_boot)
    out = run_dir / "report"
    figs = P.make_all(res, out / "figures")
    for name in ("summary", "e1", "capacity", "slo_capacity", "e2"):
        df = res[name]
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(out / f"{name}.csv", index=False)

    man = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    env, prof = man.get("env", {}), man.get("profile", {})
    is_mock = prof.get("backend") == "mock"
    L = []
    if is_mock:
        L.append("> Данные с заглушки (mock), не настоящие результаты.\n")
    L.append("# Влияние кэширования общих префиксов на TTFT и пропускную способность vLLM\n")
    L.append("## Окружение\n")
    L.append(f"- Профиль: `{prof.get('name')}`, backend: `{prof.get('backend')}`, модель: `{prof.get('model')}`")
    L.append(f"- GPU: {env.get('gpu')}; vLLM {env.get('vllm')}; torch {env.get('torch')}; Python {env.get('python')}")
    calib = res["calib"]
    for k, v in calib.items():
        L.append(f"- Калибровка {k}: C_off = {v['c_off_rps']:.2f} req/s ")
    L.append(f"- Повторов (seeds): {prof.get('seeds')}; длина ответа: {prof.get('output_len')} токенов (ignore_eos)")
    L.append(f"- Ошибок запросов: {res['errors']}; расхождений длины промпта: {res['prompt_len_mismatch']}")
    rr = res["runs"]
    lag = rr.loc[~rr["burst"], "send_lag_p99_ms"] if "send_lag_p99_ms" in rr else None
    if lag is not None and len(lag):
        L.append(f"- Опоздание отправки клиента p99 (max по прогонам): {lag.max():.1f} мс "
                 "")
    L.append(f"- SLO для ёмкости: p95 TTFT ≤ {res['slo_s'] * 1e3:.1f} мс\n")

    L.append("## E1. TTFT: кэш выключен vs включён\n")
    L.append("speedup = TTFT без кэша / TTFT с кэшем, ДИ 95% бутстрэпом, p - Манна-Уитни с поправкой Холма.\n")
    e1 = res["e1"]
    if not e1.empty:
        t = e1[["sigma", "rho", "ttft_p50_off_ms", "ttft_p50_on_ms", "speedup_p50", "speedup_p50_lo",
                "speedup_p50_hi", "ttft_p95_off_ms", "ttft_p95_on_ms", "speedup_p95", "hit_rate_on",
                "mw_p_holm"]].copy()
        L.append(md_table(t, {"ttft_p50_off_ms": ".1f", "ttft_p50_on_ms": ".1f", "ttft_p95_off_ms": ".1f",
                              "ttft_p95_on_ms": ".1f", "speedup_p50": ".2f", "speedup_p50_lo": ".2f",
                              "speedup_p50_hi": ".2f", "speedup_p95": ".2f", "hit_rate_on": ".3f",
                              "mw_p_holm": ".2g"}))
    for k in ("ttft_vs_load", "speedup", "cdf", "throughput"):
        if k in figs:
            L.append(f"![{k}](figures/{figs[k].name})\n")

    L.append("## Ёмкость: максимальная пропускная способность\n")
    L.append(md_table(res["capacity"], {"c_off": ".2f", "c_on": ".2f", "c_off_sd": ".2f", "c_on_sd": ".2f",
                                        "gain": ".2f", "gain_min": ".2f", "gain_max": ".2f",
                                        "hit_rate_on": ".3f", "tok_s_off": ".0f", "tok_s_on": ".0f"}))
    am = res["amdahl"]
    if am:
        L.append(f"Модель Амдала: f = {am['f']:.3f}. "
                 "Leave-one-out:\n")
        L.append(md_table(pd.DataFrame(am["loo"]), {"h": ".3f", "gain": ".2f", "f_others": ".3f",
                                                     "pred": ".2f", "rel_err": "+.1%"}))
    if "capacity" in figs:
        L.append(f"![capacity](figures/{figs['capacity'].name})\n")
    L.append("Ёмкость под SLO (макс. предложенная нагрузка, при которой p95 TTFT ≤ SLO):\n")
    L.append(md_table(res["slo_capacity"], {"slo_rps_off": ".2f", "slo_rps_on": ".2f", "slo_gain": ".2f"}))

    fit = res["lowload_fit"]
    if fit:
        L.append("## Модель TTFT при низкой нагрузке\n")
        L.append(f"TTFT_p50 = a + b·u, u - пересчитанные токены: a = {fit['a'] * 1e3:.2f} мс, "
                 f"b = {fit['b'] * 1e6:.3f} мкс/токен, R² = {fit['r2']:.3f}, n = {fit['n']} прогонов (ρ = {fit['rho']:g}).\n")
        if "lowload" in figs:
            L.append(f"![lowload](figures/{figs['lowload'].name})\n")

    if not res["e2"].empty:
        L.append("## E2. Давление на KV-кэш\n")
        L.append(md_table(res["e2"], {"hit_rate": ".3f", "hit_rate_theory": ".3f", "ttft_p50": ".4f",
                                      "ttft_p95": ".4f", "throughput": ".2f"}))
        if "e2" in figs:
            L.append(f"![e2](figures/{figs['e2'].name})\n")

    L.append("## Полная сводка по конфигурациям\n")
    L.append(md_table(res["summary"], {"throughput_rps": ".2f", "output_tok_s": ".0f", "ttft_p50": ".4f",
                                       "ttft_p95": ".4f", "ttft_p99": ".4f", "tpot_p50": ".4f",
                                       "e2e_p50": ".3f", "srv_hit_rate": ".3f"}))
    L.append("\n## Выводы\n\nTODO\n")
    path = out / "research.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
