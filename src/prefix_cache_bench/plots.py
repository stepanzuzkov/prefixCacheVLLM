"""Графики для отчёта."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import model as MD  # noqa: E402

OFF, ON = "#257de0", "#f47230"          # off / on
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlecolor": INK, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def _label(cache: bool) -> str:
    return "с кэшем префиксов" if cache else "без кэша"


def ttft_vs_load(runs: pd.DataFrame, out: Path):
    e = runs[(runs["exp"] == "e1") & ~runs["burst"]].copy()
    if e.empty:
        return None
    e["rho_num"] = pd.to_numeric(e["rho"])
    sigmas = sorted(e["sigma"].unique())
    fig, axes = plt.subplots(1, len(sigmas), figsize=(3.4 * len(sigmas), 3.4), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sigmas):
        for cache, col in ((False, OFF), (True, ON)):
            g = e[(e["sigma"] == s) & (e["cache"] == cache)].groupby("rho_num")[["ttft_p50", "ttft_p95"]].mean()
            ax.plot(g.index, g["ttft_p50"] * 1e3, "-o", color=col, label=f"{_label(cache)}, p50")
            ax.plot(g.index, g["ttft_p95"] * 1e3, "--s", color=col, alpha=0.8, label=f"{_label(cache)}, p95")
        ax.set_yscale("log")
        ax.set_title(f"σ = {s:g}")
        ax.set_xlabel("нагрузка ρ = λ / C_off")
    axes[0][0].set_ylabel("TTFT, мс (лог.)")
    axes[0][-1].legend(fontsize=8, loc="upper left")
    fig.suptitle("TTFT от нагрузки", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def throughput_vs_load(runs: pd.DataFrame, out: Path):
    e = runs[(runs["exp"] == "e1") & ~runs["burst"]].copy()
    if e.empty:
        return None
    sigmas = sorted(e["sigma"].unique())
    fig, axes = plt.subplots(1, len(sigmas), figsize=(3.4 * len(sigmas), 3.4), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sigmas):
        mx = 0
        for cache, col in ((False, OFF), (True, ON)):
            g = e[(e["sigma"] == s) & (e["cache"] == cache)].groupby("offered_rps")["throughput_rps"].mean()
            ax.plot(g.index, g.values, "-o", color=col, label=_label(cache))
            mx = max(mx, g.index.max(), g.max())
        ax.plot([0, mx], [0, mx], ":", color=INK2, linewidth=1, label="обслужено = предложено")
        ax.set_title(f"σ = {s:g}")
        ax.set_xlabel("предложенная нагрузка, req/s")
    axes[0][0].set_ylabel("обслуженная нагрузка, req/s")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Пропускная способность", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def speedup_heatmap(cmp: pd.DataFrame, out: Path):
    if cmp is None or cmp.empty:
        return None
    piv = cmp.pivot(index="sigma", columns="rho", values="speedup_p50").sort_index(ascending=False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * piv.shape[1], 0.8 + 0.6 * piv.shape[0]))
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{i:g}" for i in piv.index])
    ax.set_xlabel("нагрузка ρ")
    ax.set_ylabel("доля общего префикса σ")
    ax.grid(False)
    vmax = np.nanmax(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}×", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.6 * vmax else INK)
    fig.colorbar(im, ax=ax, label="speedup")
    ax.set_title("Ускорение TTFT p50 (off / on)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def capacity_plot(cap: pd.DataFrame, am: dict, out: Path):
    if cap is None or cap.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.errorbar(cap["sigma"], cap["c_off"], yerr=cap["c_off_sd"], fmt="-o", color=OFF, label=_label(False), capsize=3)
    ax.errorbar(cap["sigma"], cap["c_on"], yerr=cap["c_on_sd"], fmt="-o", color=ON, label=_label(True), capsize=3)
    if am and np.isfinite(am.get("f", np.nan)):
        h = np.linspace(0, cap["hit_rate_on"].max(), 50)
        ax.plot(h, cap["c_off"].mean() * MD.amdahl_gain(h, am["f"]), ":", color=INK2, linewidth=1.5,
                label=f"Амдал, f = {am['f']:.2f} (x = доля попаданий)")
    ax.set_xlabel("доля общего префикса σ")
    ax.set_ylabel("макс. пропускная способность, req/s")
    ax.set_title("Макс. пропускная способность (burst)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def lowload_plot(fit: dict, low: pd.DataFrame, out: Path):
    if low is None or low.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for cache, col in ((False, OFF), (True, ON)):
        g = low[low["cache"] == cache]
        ax.plot(g["uncached_tokens"], g["ttft_p50"] * 1e3, "o", color=col, label=_label(cache),
                markeredgecolor="white", markeredgewidth=1)
    if np.isfinite(fit.get("b", np.nan)):
        x = np.linspace(0, low["uncached_tokens"].max() * 1.05, 20)
        ax.plot(x, (fit["a"] + fit["b"] * x) * 1e3, "-", color=INK2, linewidth=1.2,
                label=f"TTFT = {fit['a'] * 1e3:.1f} мс + {fit['b'] * 1e6:.2f} мкс·u   (R² = {fit['r2']:.3f})")
    ax.set_xlabel("некэшированных токенов в промпте, u = (1 − h)·L")
    ax.set_ylabel("медианный TTFT, мс")
    ax.set_title(f"TTFT при ρ = {fit.get('rho', float('nan')):g}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def e2_plot(e2: pd.DataFrame, out: Path):
    if e2 is None or e2.empty:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for cache, col in ((False, OFF), (True, ON)):
        g = e2[e2["cache"] == cache].sort_values("pressure")
        a1.plot(g["pressure"], g["hit_rate"], "-o", color=col, label=_label(cache))
        a2.plot(g["pressure"], g["ttft_p50"] * 1e3, "-o", color=col, label=f"{_label(cache)}, p50")
        a2.plot(g["pressure"], g["ttft_p95"] * 1e3, "--s", color=col, alpha=0.8, label=f"{_label(cache)}, p95")
    g = e2[e2["cache"]].sort_values("pressure")
    a1.plot(g["pressure"], g["hit_rate_theory"], ":", color=INK2, linewidth=1.5, label="LRU-оценка min(1, 1/π)·P/L")
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xlabel("давление на кэш π = K·P / ёмкость KV")
        a.axvline(1.0, color=GRID, linewidth=1.5, zorder=0)
    a1.set_ylabel("доля токенов из кэша")
    a2.set_ylabel("TTFT, мс")
    a1.set_title("Попадания в кэш")
    a2.set_title("TTFT при вытеснении")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def ttft_cdf(reqs: pd.DataFrame, out: Path):
    e = reqs[(reqs["exp"] == "e1") & ~reqs["burst"] & reqs["ok"] & reqs["measured"]]
    if e.empty:
        return None
    s = e["sigma"].max()
    rhos = sorted(e["rho_num"].dropna().unique())
    pick = [rhos[0], rhos[len(rhos) // 2], rhos[-1]] if len(rhos) >= 3 else rhos
    fig, axes = plt.subplots(1, len(pick), figsize=(3.4 * len(pick), 3.2), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], pick):
        for cache, col in ((False, OFF), (True, ON)):
            x = np.sort(e[(e["sigma"] == s) & (e["rho_num"] == r) & (e["cache"] == cache)]["ttft"].to_numpy()) * 1e3
            if len(x):
                ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, label=_label(cache))
        ax.set_xscale("log")
        ax.set_title(f"σ = {s:g}, ρ = {r:g}")
        ax.set_xlabel("TTFT, мс (лог.)")
    axes[0][0].set_ylabel("доля запросов")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("CDF TTFT", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def make_all(res: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {
        "ttft_vs_load": ttft_vs_load(res["runs"], out_dir / "fig1_ttft_vs_load.png"),
        "throughput": throughput_vs_load(res["runs"], out_dir / "fig2_throughput_vs_load.png"),
        "speedup": speedup_heatmap(res["e1"], out_dir / "fig3_speedup_heatmap.png"),
        "capacity": capacity_plot(res["capacity"], res["amdahl"], out_dir / "fig4_capacity.png"),
        "lowload": lowload_plot(res["lowload_fit"], res["lowload_points"], out_dir / "fig5_ttft_vs_uncached.png"),
        "e2": e2_plot(res["e2"], out_dir / "fig6_cache_pressure.png"),
        "cdf": ttft_cdf(res["reqs"], out_dir / "fig7_ttft_cdf.png"),
    }
    return {k: v for k, v in figs.items() if v}
