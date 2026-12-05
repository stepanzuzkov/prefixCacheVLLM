"""Тест всего пайплайна на заглушке: run, resume, analyze."""
import json
from dataclasses import replace

import pytest

from prefix_cache_bench.config import load_profile
from prefix_cache_bench.report import write_report
from prefix_cache_bench.runner import run_all


@pytest.fixture(scope="module")
def tiny_profile():
    p = load_profile("smoke", port=8791)
    e1 = replace(p.e1, sigmas=[0.0, 0.9], rhos=[0.3], burst=True)
    e2 = replace(p.e2, pressures=[0.5, 4.0])
    return replace(p, seeds=[1], duration_s=1.5, min_requests=20, max_requests=40, e1=e1, e2=e2,
                   calibration=replace(p.calibration, burst_requests=24))


@pytest.fixture(scope="module")
def run_dir(tiny_profile, tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    run_all(tiny_profile, d)
    return d


def _runs(d):
    return [json.loads(x) for x in (d / "runs.jsonl").read_text().splitlines()]


def test_all_runs_done_without_errors(run_dir):
    runs = _runs(run_dir)
    assert len(runs) == 2 * 2 * 2 + 2 * 2      # e1: 2*2*2, e2: 2*2
    assert all(r["n_err"] == 0 for r in runs)
    assert all(r["prompt_len_mismatch"] == 0 for r in runs)
    assert set(json.loads((run_dir / "calibration.json").read_text())) == {"e1", "e2"}


def test_cache_effect_visible(run_dir):
    runs = {r["run_id"]: r for r in _runs(run_dir)}
    on, off = runs["e1_s0.9_r0.3_seed1_on"], runs["e1_s0.9_r0.3_seed1_off"]
    assert off["srv_hit_rate"] == 0
    assert on["srv_hit_rate"] == pytest.approx(0.89, abs=0.02)
    assert on["ttft_p50"] < off["ttft_p50"]
    assert runs["e1_s0_r0.3_seed1_on"]["srv_hit_rate"] == 0
    # при pressure=4 попаданий меньше, чем при 0.5
    assert runs["e2_s0.9_r0.5_p4_seed1_on"]["srv_hit_rate"] < runs["e2_s0.9_r0.5_p0.5_seed1_on"]["srv_hit_rate"]


def test_resume_skips_done(run_dir, tiny_profile):
    before = len(_runs(run_dir))
    run_all(tiny_profile, run_dir)                 # всё уже посчитано, ничего не запускается
    assert len(_runs(run_dir)) == before


def test_report(run_dir):
    path = write_report(run_dir, n_boot=100)
    text = path.read_text()
    assert "mock" in text and "Ёмкость" in text
    assert len(list((run_dir / "report" / "figures").glob("*.png"))) >= 6
