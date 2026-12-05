"""Простые модели для проверки гипотез.

1. При низкой нагрузке TTFT = a + b*u, u - сколько токенов промпта пересчитано.
2. Закон Амдала для ёмкости: C_on / C_off = 1 / ((1 - f) + f*(1 - h)),
   f - доля времени на prefill, h - доля токенов из кэша.
3. LRU при равновероятном выборе из K префиксов: попадания примерно min(1, 1/pi).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def fit_linear(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 2 or np.ptp(x) == 0:
        return {"a": float("nan"), "b": float("nan"), "r2": float("nan"), "n": int(len(x))}
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"a": float(a), "b": float(b), "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "n": int(len(x))}


def amdahl_gain(h, f):
    h = np.asarray(h, float)
    return 1.0 / ((1.0 - f) + f * (1.0 - h))


def fit_amdahl(h, gain) -> float:
    h, gain = np.asarray(h, float), np.asarray(gain, float)
    m = np.isfinite(h) & np.isfinite(gain)
    if m.sum() == 0:
        return float("nan")
    res = minimize_scalar(lambda f: float(((amdahl_gain(h[m], f) - gain[m]) ** 2).sum()),
                          bounds=(0.0, 1.0), method="bounded")
    return float(res.x)


def amdahl_loo(h, gain) -> list[dict]:
    """Leave-one-out проверка."""
    h, gain = list(map(float, h)), list(map(float, gain))
    out = []
    for i in range(len(h)):
        hs, gs = h[:i] + h[i + 1:], gain[:i] + gain[i + 1:]
        if not hs:
            continue
        f = fit_amdahl(hs, gs)
        pred = float(amdahl_gain(h[i], f))
        out.append({"h": h[i], "gain": gain[i], "f_others": f, "pred": pred,
                    "rel_err": (pred - gain[i]) / gain[i]})
    return out


def lru_token_hit(pressure, prefix_len: int, total_len: int):
    p = np.asarray(pressure, float)
    return np.minimum(1.0, 1.0 / p) * prefix_len / total_len
