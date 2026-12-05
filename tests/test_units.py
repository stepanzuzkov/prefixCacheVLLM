import math

import numpy as np
import pytest

from prefix_cache_bench import metrics as M
from prefix_cache_bench import model as MD
from prefix_cache_bench.analysis import hier_bootstrap_ratio, holm
from prefix_cache_bench.client import SSEParser
from prefix_cache_bench.config import load_profile
from prefix_cache_bench.runner import RunSpec, plan
from prefix_cache_bench.workload import build_requests, prefix_len_for, warmup_requests


# ---------------------------------------------------------------- workload ---

def test_prefix_len_block_aligned():
    assert prefix_len_for(0.0, 2048) == 0
    assert prefix_len_for(0.9, 2048) == 1840          # 1843 округляется до 1840
    assert prefix_len_for(0.9, 2048) % 16 == 0
    assert prefix_len_for(0.999, 64) == 48            
    with pytest.raises(ValueError):
        prefix_len_for(1.0, 2048)


def test_requests_share_prefix_and_have_unique_suffix():
    reqs = build_requests("r", 50, 10.0, 512, 0.75, 3)
    p = reqs[0].prefix_len
    assert all(len(r.prompt) == 512 for r in reqs)
    by_pid = {}
    for r in reqs:
        by_pid.setdefault(r.prefix_id, []).append(r)
    for group in by_pid.values():
        assert all(g.prompt[:p] == group[0].prompt[:p] for g in group)
    suffixes = {tuple(r.prompt[p:p + 16]) for r in reqs}
    assert len(suffixes) == len(reqs)
    assert len({tuple(g[0].prompt[:p]) for g in by_pid.values()}) == len(by_pid)


def test_workload_deterministic_and_fresh_per_run():
    a = build_requests("run-A", 10, 5.0, 256, 0.5, 2)
    b = build_requests("run-A", 10, 5.0, 256, 0.5, 2)
    c = build_requests("run-B", 10, 5.0, 256, 0.5, 2)
    assert [r.prompt for r in a] == [r.prompt for r in b]
    assert [r.send_at for r in a] == [r.send_at for r in b]
    assert a[0].prompt[:128] != c[0].prompt[:128]      # другой прогон - другие префиксы


def test_poisson_rate_and_burst():
    reqs = build_requests("p", 4000, 20.0, 32, 0.0, 1)
    gaps = np.diff([r.send_at for r in reqs])
    assert abs(1 / gaps.mean() - 20.0) < 1.5
    burst = build_requests("p", 10, math.inf, 32, 0.0, 1)
    assert all(r.send_at == 0 for r in burst)


def test_warmup_uses_same_prefixes():
    reqs = build_requests("w", 30, 5.0, 256, 0.5, 3)
    warm = warmup_requests("w", 3, 256, 0.5)
    p = reqs[0].prefix_len
    assert {tuple(w.prompt[:p]) for w in warm} >= {tuple(r.prompt[:p]) for r in reqs}
    assert warmup_requests("w", 3, 256, 0.0) == []


def test_token_ids_in_safe_range():
    reqs = build_requests("t", 5, 1.0, 128, 0.5, 1, low=1000, high=30000)
    flat = [t for r in reqs for t in r.prompt]
    assert min(flat) >= 1000 and max(flat) < 30000


# --------------------------------------------------------------- metrics -----

PROM = """# HELP vllm:prefix_cache_queries
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 600.0
vllm:prompt_tokens_total{model_name="m"} 1000
vllm:generation_tokens_total{model_name="m"} 50
vllm:num_requests_running{model_name="m"} 2
vllm:cache_config_info{block_size="16",num_gpu_blocks="4096",enable_prefix_caching="True"} 1.0
"""


def test_metrics_snapshot_delta_and_capacity():
    before = M.snapshot(PROM)
    after = M.snapshot(PROM.replace("1000.0", "2000.0").replace("600.0", "1500.0"))
    d = M.delta(after, before)
    assert d["queries"] == 1000 and d["hits"] == 900
    assert d["hit_rate"] == pytest.approx(0.9)
    assert before["running"] == 2
    assert M.kv_capacity_tokens(PROM) == 4096 * 16
    assert M.cache_info(PROM)["enable_prefix_caching"] == "True"


def test_metrics_without_total_suffix():
    s = M.snapshot('vllm:prefix_cache_hits{a="b"} 5\nvllm:prefix_cache_queries{a="b"} 10\n')
    assert s["hits"] == 5 and s["queries"] == 10


# ------------------------------------------------------------------- SSE -----

def test_sse_parser_handles_split_events_and_crlf():
    p = SSEParser()
    assert p.feed(b'data: {"a"') == []
    assert p.feed(b': 1}\n\ndata: [DO') == ['{"a": 1}']
    assert p.feed(b"NE]\r\n\r\n") == ["[DONE]"]


# ----------------------------------------------------------------- stats -----

def test_holm():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)              
    assert adj[3] == pytest.approx(0.5)


def test_bootstrap_ratio_recovers_known_speedup():
    rng = np.random.default_rng(0)
    off = [rng.lognormal(np.log(100), 0.2, 300) for _ in range(3)]
    on = [rng.lognormal(np.log(25), 0.2, 300) for _ in range(3)]
    point, lo, hi = hier_bootstrap_ratio(off, on, 50, n_boot=300)
    assert lo < 4.0 < hi and lo > 3.0 and hi < 5.0


# ----------------------------------------------------------------- models ----

def test_linear_fit():
    x = np.array([0, 500, 1000, 2000])
    fit = MD.fit_linear(x, 0.01 + 2e-5 * x)
    assert fit["a"] == pytest.approx(0.01) and fit["b"] == pytest.approx(2e-5) and fit["r2"] == pytest.approx(1)


def test_amdahl_fit_and_loo():
    h = np.array([0.25, 0.5, 0.9])
    g = MD.amdahl_gain(h, 0.7)
    assert MD.fit_amdahl(h, g) == pytest.approx(0.7, abs=1e-3)
    assert all(abs(x["rel_err"]) < 1e-3 for x in MD.amdahl_loo(h, g))
    assert MD.amdahl_gain(0.0, 0.7) == pytest.approx(1.0)


def test_lru_theory():
    assert MD.lru_token_hit(0.5, 90, 100) == pytest.approx(0.9)
    assert MD.lru_token_hit(4.0, 90, 100) == pytest.approx(0.225)


# ---------------------------------------------------------------- planning ---

def test_plan_pairs_on_off_with_identical_workload():
    prof = load_profile("full")
    runs = plan(prof)
    off = {r.wkey for r in runs if not r.cache}
    on = {r.wkey for r in runs if r.cache}
    assert off == on
    assert len({r.run_id for r in runs}) == len(runs)
    n_e1 = len(prof.e1.sigmas) * (len(prof.e1.rhos) + 1) * len(prof.seeds) * 2
    assert sum(r.exp == "e1" for r in runs) == n_e1


def test_runspec_ids():
    r = RunSpec("e1", True, 0.5, math.inf, 2)
    assert r.burst and r.wkey == "e1_s0.5_rburst_seed2" and r.run_id.endswith("_on")


def test_profiles_load():
    for name in ("smoke", "pilot", "full"):
        p = load_profile(name)
        assert p.seeds and p.e1.sigmas and p.n_requests(1e9) == p.max_requests
    assert load_profile("pilot", model="x/y").model == "x/y"
