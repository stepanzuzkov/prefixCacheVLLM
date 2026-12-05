"""CLI:  python -m prefix_cache_bench {doctor,plan,run,analyze,mock} ..."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ROOT, load_profile


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prefix_cache_bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--profile", default="pilot")
        p.add_argument("--profiles-file", default=None)
        p.add_argument("--model", default=None, help="переопределить модель из профиля")
        p.add_argument("--port", type=int, default=None)
        p.add_argument("--dtype", default=None, help="half для T4 (нет bf16)")

    p = sub.add_parser("doctor", help="проверить окружение")
    common(p)
    p = sub.add_parser("plan", help="показать план прогонов и оценку времени")
    common(p)
    p.add_argument("--c-off", type=float, default=None, help="известная C_off (req/s) для точной оценки")
    p = sub.add_parser("run", help="провести эксперимент")
    common(p)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--only", nargs="*", choices=["e1", "e2"], default=None)
    p.add_argument("--no-resume", action="store_true")
    p = sub.add_parser("analyze", help="анализ, графики и отчёт")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--slo-ms", type=float, default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    p = sub.add_parser("mock", help="запустить мок-сервер (только для проверки конвейера)")
    p.add_argument("args", nargs=argparse.REMAINDER)

    a = ap.parse_args(argv)
    if a.cmd == "mock":
        from .mock_server import main as mock_main
        return mock_main(a.args)
    if a.cmd == "analyze":
        from .report import write_report
        path = write_report(Path(a.run_dir), a.slo_ms, a.n_boot)
        print("Отчёт:", path)
        return 0

    prof = load_profile(a.profile, a.profiles_file, model=a.model, port=a.port, dtype=a.dtype)
    from . import runner as R
    if a.cmd == "doctor":
        return 1 if R.doctor(prof) else 0
    if a.cmd == "plan":
        runs = R.plan(prof)
        by = {}
        for r in runs:
            by[(r.exp, r.cache)] = by.get((r.exp, r.cache), 0) + 1
        print(json.dumps({f"{e}/{'on' if c else 'off'}": n for (e, c), n in by.items()}, indent=1))
        sec = R.estimate_seconds(prof, runs, a.c_off)
        print(f"Всего прогонов: {len(runs)}; оценка времени: ~{sec / 60:.0f} мин "
              f"{'(по C_off)' if a.c_off else '(грубо, без C_off)'} + запуск серверов")
        return 0
    if a.cmd == "run":
        run_dir = Path(a.run_dir) if a.run_dir else ROOT / "results" / prof.name / time.strftime("%Y%m%d-%H%M%S")
        R.run_all(prof, run_dir, set(a.only) if a.only else None, resume=not a.no_resume)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
