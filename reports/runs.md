# Журнал запусков: что, чем и куда

Все команды — из корня проекта, в окружении uv (`uv sync`). GPU RTX 5070 Ti, версии — `environment.json`.
Замеры скорости запускались по одному, без параллельной нагрузки на GPU; частоты GPU не фиксировались.

| Эксперимент | Команда | Результат |
|---|---|---|
| Тесты | `uv run pytest -q` | 194 passed, 4 skipped |
| Окружение | `uv run python collect_env.py` | `environment.json` |
| Точность GEMM и память | `uv run python verify_step2.py` | `results/step2.json` |
| GEMM, основная схема | `uv run python bench_gemm.py --m 1 16 128 512 2048` | `results/gemm.csv` |
| GEMM до оптимизации малых M | та же команда на кернеле v4, сохранённая копия | `results/gemm_baseline.csv` |
| Малые M по путям | `uv run python bench_gemv.py` | `results/gemv.csv` |
| Модель bf16 / int4 g128 | `uv run python bench_model.py` | `results/model.csv`, `results/generations.md` |
| Perplexity по группам | `uv run python eval_ppl.py --runs bf16 int4:128 fake4:128 int4:64 int4:32 int4:-1` | `results/ppl.csv` |
| Perplexity по схемам, кернель против fake-quant | `uv run python eval_ppl.py --out results/ppl_schemes.csv --runs bf16 int4:128:asym fake4:128:asym fake4:128:asym-mse fake4:128:sym fake4:128:sym-mse fake4:-1:asym fake4:-1:asym-mse fake4:-1:sym fake4:-1:sym-mse int4:-1:sym int4:-1:sym-mse int4:128:asym-mse` | `results/ppl_schemes.csv` |
| Сетка схема × группа (PPL, ошибка весов) | `uv run python sweep_schemes.py` | `results/sweep.csv` |
| GEMM: шкала в цикле / после цикла | `uv run python bench_gemm.py --m 1 16 128 512 2048 --sym --out results/gemm_sym.csv` | `results/gemm_sym.csv` |
| Модель по размерам группы и схемам | `uv run python bench_model.py --modes bf16 int4:32:asym int4:64:asym int4:128:asym int4:256:asym int4:-1:asym int4:-1:sym-mse --out results/model_groups.csv --gen-out results/generations_groups.md` | `results/model_groups.csv`, `results/generations_groups.md` |
| Сводка | `uv run python make_report.py` | `results/summary.md`, `results/figures/*.png` |

`eval_ppl.py` дописывает строки в существующий CSV; для чистого перезапуска сначала удалить файл.

## Как меряли

- Время GEMM: `triton.testing.do_bench`, медиана, L2 очищается перед каждым повтором. Шаг таймера 1.024 мкс.
- Генерация: `StaticCache` + CUDA graph на один шаг, 127 шагов после prefill.
- Prefill: медиана 10 forward после 3 прогревочных, `logits_to_keep=1`, eager.
- Perplexity: wikitext-2-raw test, склейка через `\n\n`, 141 непересекающееся окно по 2048 токенов.
