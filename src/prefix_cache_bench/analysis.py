"""Анализ результатов: сводные таблицы, сравнение on/off, ёмкость."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from . import model as MD


# ------------------------------------------------------------------ загрузка ---

def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    run_dir = Path(run_dir)
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    reqs = pd.read_json(run_dir / "requests.jsonl", lines=True)
    keep = ["run_id", "exp", "cache", "sigma", "rho", "pressure", "seed", "total_len", "n_prefixes"]
    reqs = reqs.merge(runs[[c for c in keep if c in runs]], on="run_id", how="inner", suffixes=("_req", ""))
    calib = json.loads((run_dir / "calibration.json").read_text()) if (run_dir / "calibration.json").exists() else {}
    for df in (runs, reqs):
        df["burst"] = df["rho"].astype(str) == "burst"
        df["rho_num"] = pd.to_numeric(df["rho"], errors="coerce")
    return runs, reqs, calib


# --------------------------------------------------------------- статистика ---

def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[ok][i]))
        adj[i] = running
    out[ok] = adj
    return out


def hier_bootstrap_ratio(off: list[np.ndarray], on: list[np.ndarray], q: float = 50,
                         n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Отношение квантилей off/on, ДИ через бутстрэп (сначала сиды, потом запросы)."""
    point = np.percentile(np.concatenate(off), q) / np.percentile(np.concatenate(on), q)
    rng = np.random.default_rng(seed)
    k = len(off)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k) if k > 1 else np.zeros(1, int)
        a = np.concatenate([rng.choice(off[i], size=len(off[i])) for i in pick])
        c = np.concatenate([rng.choice(on[i], size=len(on[i])) for i in pick])
        stats[b] = np.percentile(a, q) / np.percentile(c, q)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _ttft_by_seed(reqs: pd.DataFrame, mask) -> list[np.ndarray]:
    sub = reqs[mask & reqs["ok"] & reqs["measured"]]
    return [g["ttft"].to_numpy() for _, g in sub.groupby("seed")]


# ------------------------------------------------------------------- сводки ---

def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["throughput_rps", "output_tok_s", "ttft_p50", "ttft_p95", "ttft_p99", "tpot_p50",
            "e2e_p50", "srv_hit_rate", "n_err", "srv_preemptions"]
    g = runs[runs["exp"] != "calib"].groupby(["exp", "sigma", "rho", "pressure", "cache"], dropna=False)
    out = g[cols].mean()
    out["n_seeds"] = g.size()
    return out.reset_index()


def e1_comparisons(runs, reqs, n_boot=2000) -> pd.DataFrame:
    e1 = reqs[(reqs["exp"] == "e1") & ~reqs["burst"]]
    rows = []
    for (s, r), _ in e1.groupby(["sigma", "rho_num"]):
        base = (e1["sigma"] == s) & (e1["rho_num"] == r)
        off, on = _ttft_by_seed(e1, base & ~e1["cache"]), _ttft_by_seed(e1, base & e1["cache"])
        if not off or not on or len(off) != len(on):
            continue
        p50 = hier_bootstrap_ratio(off, on, 50, n_boot)
        p95 = hier_bootstrap_ratio(off, on, 95, n_boot)
        u = mannwhitneyu(np.concatenate(off), np.concatenate(on), alternative="two-sided")
        rr = runs[(runs["exp"] == "e1") & (runs["sigma"] == s) & (pd.to_numeric(runs["rho"], errors="coerce") == r)]
        rows.append({
            "sigma": s, "rho": r,
            "ttft_p50_off_ms": np.median(np.concatenate(off)) * 1e3,
            "ttft_p50_on_ms": np.median(np.concatenate(on)) * 1e3,
            "speedup_p50": p50[0], "speedup_p50_lo": p50[1], "speedup_p50_hi": p50[2],
            "ttft_p95_off_ms": np.percentile(np.concatenate(off), 95) * 1e3,
            "ttft_p95_on_ms": np.percentile(np.concatenate(on), 95) * 1e3,
            "speedup_p95": p95[0], "speedup_p95_lo": p95[1], "speedup_p95_hi": p95[2],
            "hit_rate_on": rr[rr["cache"]]["srv_hit_rate"].mean(),
            "thr_off": rr[~rr["cache"]]["throughput_rps"].mean(),
            "thr_on": rr[rr["cache"]]["throughput_rps"].mean(),
            "mw_p": u.pvalue, "n_off": sum(map(len, off)), "n_on": sum(map(len, on)),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["mw_p_holm"] = holm(df["mw_p"])
    return df


def capacity(runs) -> pd.DataFrame:
    b = runs[(runs["exp"] == "e1") & runs["burst"]]
    rows = []
    for s, g in b.groupby("sigma"):
        off = g[~g["cache"]].set_index("seed")["throughput_rps"]
        on = g[g["cache"]].set_index("seed")["throughput_rps"]
        common = off.index.intersection(on.index)
        ratios = (on[common] / off[common]).to_numpy()
        rows.append({"sigma": s, "c_off": off.mean(), "c_off_sd": off.std(ddof=1) if len(off) > 1 else np.nan,
                     "c_on": on.mean(), "c_on_sd": on.std(ddof=1) if len(on) > 1 else np.nan,
                     "gain": ratios.mean() if len(ratios) else np.nan,
                     "gain_min": ratios.min() if len(ratios) else np.nan,
                     "gain_max": ratios.max() if len(ratios) else np.nan,
                     "hit_rate_on": g[g["cache"]]["srv_hit_rate"].mean(),
                     "tok_s_off": g[~g["cache"]]["output_tok_s"].mean(),
                     "tok_s_on": g[g["cache"]]["output_tok_s"].mean()})
    return pd.DataFrame(rows)


def slo_capacity(runs, slo_s: float) -> pd.DataFrame:
    """Макс. нагрузка (req/s), при которой p95 TTFT <= SLO."""
    e = runs[(runs["exp"] == "e1") & ~runs["burst"]].copy()
    e["rho_num"] = pd.to_numeric(e["rho"])
    rows = []
    for (s, c), g in e.groupby(["sigma", "cache"]):
        cur = g.groupby("offered_rps")["ttft_p95"].mean().sort_index()
        x, y = cur.index.to_numpy(), cur.to_numpy()
        ok = y <= slo_s
        if not ok.any():
            val, note = 0.0, "SLO не выполняется даже при мин. нагрузке"
        elif ok.all():
            val, note = float(x[-1]), "≥ (SLO выполняется во всей сетке)"
        else:
            i = int(np.argmax(~ok))       # первая точка, где SLO нарушен
            if i == 0:
                val, note = 0.0, "SLO нарушен при мин. нагрузке"
            else:
                x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
                val, note = float(x0 + (slo_s - y0) * (x1 - x0) / (y1 - y0)), ""
        rows.append({"sigma": s, "cache": c, "slo_rps": val, "note": note})
    df = pd.DataFrame(rows)
    if len(df):
        piv = df.pivot(index="sigma", columns="cache", values="slo_rps")
        piv.columns = ["slo_rps_off" if not c else "slo_rps_on" for c in piv.columns]
        piv["slo_gain"] = piv.get("slo_rps_on") / piv.get("slo_rps_off")
        return piv.reset_index()
    return df


def lowload_model(runs) -> tuple[dict, pd.DataFrame]:
    """TTFT при минимальной нагрузке от числа пересчитанных токенов."""
    e = runs[(runs["exp"] == "e1") & ~runs["burst"]].copy()
    if e.empty:
        return {}, e
    e["rho_num"] = pd.to_numeric(e["rho"])
    low = e[e["rho_num"] == e["rho_num"].min()].copy()
    h = low["srv_hit_rate"].fillna(0.0).where(low["cache"], 0.0)
    low["uncached_tokens"] = (1 - h) * low["total_len"]
    fit = MD.fit_linear(low["uncached_tokens"], low["ttft_p50"])
    fit["rho"] = float(low["rho_num"].iloc[0])
    return fit, low


def amdahl(cap: pd.DataFrame) -> dict:
    c = cap[cap["sigma"] > 0].dropna(subset=["gain", "hit_rate_on"])
    if c.empty:
        return {}
    f = MD.fit_amdahl(c["hit_rate_on"], c["gain"])
    return {"f": f, "loo": MD.amdahl_loo(c["hit_rate_on"], c["gain"])}


def e2_table(runs) -> pd.DataFrame:
    e = runs[runs["exp"] == "e2"]
    if e.empty:
        return e
    g = e.groupby(["pressure", "cache"]).agg(
        n_prefixes=("n_prefixes", "first"), kv_tokens=("kv_capacity_tokens", "first"),
        prefix_len=("prefix_len", "first"), total_len=("total_len", "first"),
        hit_rate=("srv_hit_rate", "mean"), ttft_p50=("ttft_p50", "mean"), ttft_p95=("ttft_p95", "mean"),
        throughput=("throughput_rps", "mean")).reset_index()
    g["hit_rate_theory"] = MD.lru_token_hit(g["pressure"], g["prefix_len"], g["total_len"])
    g.loc[~g["cache"], "hit_rate_theory"] = 0.0
    return g


def default_slo(runs) -> float:
    """SLO по умолчанию: 3 * p95 TTFT без кэша при sigma=0 и мин. нагрузке."""
    e = runs[(runs["exp"] == "e1") & ~runs["burst"] & ~runs["cache"] & (runs["sigma"] == 0)].copy()
    if e.empty:
        return math.nan
    e["rho_num"] = pd.to_numeric(e["rho"])
    return float(3 * e[e["rho_num"] == e["rho_num"].min()]["ttft_p95"].mean())


def analyze(run_dir: Path, slo_ms: float | None = None, n_boot: int = 2000) -> dict:
    runs, reqs, calib = load(run_dir)
    slo = slo_ms / 1e3 if slo_ms else default_slo(runs)
    cap = capacity(runs)
    fit, low = lowload_model(runs)
    res = {
        "runs": runs, "reqs": reqs, "calib": calib, "slo_s": slo,
        "summary": summary_table(runs),
        "e1": e1_comparisons(runs, reqs, n_boot),
        "capacity": cap,
        "slo_capacity": slo_capacity(runs, slo) if np.isfinite(slo) else pd.DataFrame(),
        "lowload_fit": fit, "lowload_points": low,
        "amdahl": amdahl(cap),
        "e2": e2_table(runs),
        "errors": int(runs["n_err"].sum()),
        "prompt_len_mismatch": int(runs.get("prompt_len_mismatch", pd.Series([0])).sum()),
    }
    return res
