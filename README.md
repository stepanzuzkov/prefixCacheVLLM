# prefixCacheVLLM

Влияние кэширования общих префиксов на время до первого токена (TTFT) и пропускную способность vLLM при разной нагрузке.

Сравниваю vLLM с выключенным и включённым prefix caching. Меняю долю общего префикса в промпте (sigma), нагрузку (rho) и число разных префиксов (чтобы они переставали помещаться в KV-кэш). Подробнее про методику в [docs/methodology.md](docs/methodology.md).

## Эксперименты

- Калибровка: максимальная пропускная способность без кэша C_off. Дальше нагрузка задаётся как rho = rate / C_off, так результаты не привязаны к конкретной видеокарте.
- E1: кэш off/on, sigma от 0 до 0.9, rho от 0.1 до 1.2 плюс burst (все запросы сразу), 3 повтора. Смотрю TTFT p50/p95/p99, пропускную способность, hit rate.
- E2: кэш off/on, давление на кэш K*P / размер KV-кэша от 0.25 до 4. Смотрю, как падает hit rate и выигрыш по TTFT.

## Структура

```
configs/profiles.toml      профили smoke / pilot / full
src/prefix_cache_bench/
  workload.py              генерация запросов с общим префиксом
  client.py                клиент со стримингом, замер TTFT
  metrics.py               метрики vLLM (/metrics)
  server.py                запуск vllm serve
  runner.py                проведение экспериментов
  analysis.py              статистика
  model.py                 модели для проверки гипотез
  plots.py, report.py      графики и отчёт
  mock_server.py           заглушка вместо vLLM для тестов без GPU
notebooks/colab_run.ipynb  запуск в Colab
tests/
docs/methodology.md
```

## Запуск

Проверка без GPU (на заглушке, цифры не настоящие):
```bash
pip install numpy pandas scipy matplotlib pytest
export PYTHONPATH=src
python -m pytest -q
python -m prefix_cache_bench run --profile smoke --run-dir results/smoke
python -m prefix_cache_bench analyze --run-dir results/smoke
```

На GPU (или через `notebooks/colab_run.ipynb`):
```bash
pip install vllm
export PYTHONPATH=src
python -m prefix_cache_bench doctor --profile pilot
python -m prefix_cache_bench run --profile pilot --run-dir results/pilot
python -m prefix_cache_bench analyze --run-dir results/pilot
python -m prefix_cache_bench plan --profile full --c-off <C_off из pilot>
python -m prefix_cache_bench run --profile full --run-dir results/full
python -m prefix_cache_bench analyze --run-dir results/full
```

Если прогон прервался, тот же `run` с тем же `--run-dir` продолжит с места остановки. Другие флаги: `--model`, `--dtype half` (для T4), `--only e1` / `--only e2`, `--port`.

После analyze в `results/<профиль>/report/` лежат `research.md`, csv-таблицы и графики.
