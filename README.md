# INT4-квантизация весов Llama-3.2-1B-Instruct на Triton

Triton-кернели для квантизации весов LLM в int4 и для умножения bf16-активаций на int4-веса (`X16 @ W4ᵀ`), квантизованный линейный слой на их основе и замеры на [Llama-3.2-1B-Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct): скорость отдельных умножений, скорость и память модели, perplexity на wikitext2.

## Задание

1. Кернель квантизации 2D-матрицы из fp16/bf16 в int4 с упаковкой в int32; память должна уменьшиться в 4 раза.
2. Кернель умножения матрицы bf16 на квантизованную int4-матрицу: `X16 @ W4ᵀ`.
3. Сравнение скорости `X16 @ W4ᵀ` и `X16 @ W16ᵀ` на формах весов Llama-3.2-1B-Instruct при M = 128, 512, 2048 строк в X.
4. Квантизованный линейный слой и его применение ко всем линейным слоям модели.
5. Скорость модели и perplexity на wikitext2.

## Основные результаты

RTX 5070 Ti (sm_120, 70 SM, 16 GB), torch 2.14.1+cu132, triton 3.8.0. Основная схема — асимметричное округление (RTN) с группой 128, 4.25 бита на вес.

| Метрика | bf16 | int4 g128 | int4 / bf16 |
|---|---:|---:|---:|
| Память модели | 2357 MiB | 994 MiB | в 2.37 раза меньше |
| Линейные слои (112 шт.) | 1856 MiB | 493 MiB | в 3.76 раза меньше |
| Генерация (decode), CUDA graphs | 239 ток/с | 380 ток/с | ×1.59 |
| Генерация, обычный `model.generate` | 161 ток/с | 100 ток/с | ×0.62 |
| Prefill 2048 токенов | 56.2 мс | 61.4 мс | ×0.92 |
| Умножение, M = 1 (среднее по 4 формам) | | | ×2.44 |
| Умножение, M = 128 / 512 / 2048 | | | ×0.84 / ×0.84 / ×0.89 |
| Perplexity, wikitext2 | 13.16 | 16.46 | +25% |

- **Decode ускоряется, prefill — нет.** При генерации время определяет чтение весов из памяти, и 4 бита вместо 16 дают выигрыш. При больших M упираемся в вычисления: сжатие весов не помогает, а распаковка добавляет работу.
- **Кернель умножения ускорен в 7.3 раза** от первой версии до текущей (down_proj, M = 1: 149.5 → 20.5 мкс). Основные шаги: подгрузка шкал на итерацию вперёд, split-K, распаковка через `tl.join` (регистров 255 → 153), подсказка выравнивания и отдельный GEMV-кернель для M = 1.
- **Вокруг кернеля:** путь выбирается замером, скомпилированное ядро вызывается напрямую (35 → 15 мкс CPU на вызов), шаг генерации записан в CUDA graph.
- **Качество теряется на округлении весов, а не в кернелях:** те же int4-веса через cuBLAS дают perplexity 16.455, через наши кернели — 16.458. Группа 64 даёт +17%, группа 32 — +13%, одна шкала на строку — +74%.
- **Симметричная схема с одной шкалой на строку** ускоряет умножение в 1.08–1.32 раза, но генерацию модели только на 2%, а perplexity растёт до 18.6 даже с клиппингом по MSE. Основной осталась асимметричная g128.

Не получилось: обогнать cuBLAS bf16 при M ≥ 128 (0.75–0.99 от его скорости); ускорить обычный `generate` без CUDA graphs; приблизиться к теоретическому ×3.76 на decode — `lm_head` и внимание не квантизуются, а у коротких кернелей заметную долю времени занимает запуск. Путь split-K недетерминирован: две greedy-генерации с одинаковым входом могут разойтись.

## Где что лежит

| Что | Где |
|---|---|
| Кернель квантизации и упаковки | [quant/quantize.py](quant/quantize.py) — `quantize_int4`, `dequantize_int4`, эталон на torch `quantize_ref` |
| Кернель умножения `X16 @ W4ᵀ` | [quant/matmul_int4.py](quant/matmul_int4.py) — `int4_matmul`: пути `tl.dot`, split-K и GEMV, автотюн, выбор пути замером, быстрый запуск |
| Альтернативные схемы (симметричная, клиппинг по MSE) | [quant/schemes.py](quant/schemes.py) |
| Квантизованный линейный слой | [quant/qlinear.py](quant/qlinear.py) — `QuantLinear`, `quantize_model` |
| Тесты корректности | [tests/test_kernels.py](tests/test_kernels.py) |
| Итоговый отчёт | [reports/final.md](reports/final.md) |
| Отчёты по шагам | [step2](reports/step2.md) — корректность умножения и память, [step3](reports/step3.md) — скорость умножения и оптимизации кернеля, [step4](reports/step4.md) — модель: память и скорость, [step5](reports/step5.md) — perplexity, [step6_schemes](reports/step6_schemes.md) — симметричная схема |
| Журнал всех запусков | [reports/runs.md](reports/runs.md) |
| Сводные таблицы и графики | [results/summary.md](results/summary.md), [results/figures/](results/figures/) |
| Сырые результаты | [results/](results/) — CSV по каждому эксперименту |
| Железо и версии библиотек | [environment.json](environment.json) |


## Структура проекта

```
quant/                    библиотека
  quantize.py             квантизация fp16/bf16 -> int4 (группы вдоль K, шкала и ноль в bf16, 8 значений в int32)
  matmul_int4.py          умножение X(bf16) @ W(int4)^T
  schemes.py              симметричная схема и клиппинг по MSE
  qlinear.py              QuantLinear и замена nn.Linear в модели
tests/test_kernels.py     194 теста: побитовое совпадение с эталоном, точность умножения, все пути кернеля, слой
verify_step2.py           точность умножения и сжатие памяти         -> results/step2.json
bench_gemm.py             скорость умножения на формах Llama          -> results/gemm.csv, gemm_sym.csv
bench_gemv.py             малые M по каждому пути кернеля             -> results/gemv.csv
bench_model.py            память, prefill, decode модели              -> results/model.csv, model_groups.csv
eval_ppl.py               perplexity на wikitext2                     -> results/ppl.csv, ppl_schemes.csv
sweep_schemes.py          сетка «схема × размер группы»               -> results/sweep.csv
make_report.py            сводные таблицы и графики из CSV            -> results/summary.md, results/figures/
collect_env.py            железо и версии                             -> environment.json
reports/                  отчёты и презентация (presentation.pptx)
results/                  результаты замеров
```

## Установка

Нужны NVIDIA GPU с драйвером под CUDA 13.2, Python 3.13 и [uv](https://docs.astral.sh/uv/). Модель и датасет скачиваются с Hugging Face при первом запуске, токен не нужен.

```bash
uv sync
uv run pytest -q                 # 194 passed, 4 skipped; около 9 минут
```

## Воспроизведение

Все команды запускаются из корня проекта. Замеры скорости запускайте по одному, без другой нагрузки на GPU.

```bash
# окружение
uv run python collect_env.py

# п.1–2: точность умножения и сжатие памяти
uv run python verify_step2.py

# п.3: скорость умножения int4 против bf16 (M = 1 и 16 — режим генерации)
uv run python bench_gemm.py --m 1 16 128 512 2048
uv run python bench_gemv.py                        # M = 1…16 по каждому пути кернеля

# п.4–5: модель bf16 и int4 g128 — память, prefill, decode, примеры генераций
uv run python bench_model.py

# п.5: perplexity; fake4 — те же int4-веса, деквантизованные в обычный nn.Linear (контроль кернелей)
uv run python eval_ppl.py --runs bf16 int4:128 fake4:128 int4:64 int4:32 int4:-1

# сводные таблицы и графики (GPU не нужен)
uv run python make_report.py
```

Эксперимент со схемами квантизации:

```bash
uv run python sweep_schemes.py
uv run python bench_gemm.py --m 1 16 128 512 2048 --sym --out results/gemm_sym.csv
uv run python eval_ppl.py --out results/ppl_schemes.csv --runs bf16 int4:128:asym fake4:128:asym \
    fake4:128:asym-mse fake4:128:sym fake4:128:sym-mse fake4:-1:asym fake4:-1:asym-mse fake4:-1:sym \
    fake4:-1:sym-mse int4:-1:sym int4:-1:sym-mse int4:128:asym-mse
uv run python bench_model.py --modes bf16 int4:32:asym int4:64:asym int4:128:asym int4:256:asym \
    int4:-1:asym int4:-1:sym-mse --out results/model_groups.csv --gen-out results/generations_groups.md
```

Формат режима: `int4[:G[:схема]]`, где `G` — размер группы (`-1` — одна шкала на строку), схема — `asym`, `asym-mse`, `sym` или `sym-mse`. `eval_ppl.py` дописывает строки в существующий CSV, поэтому для чистого перезапуска сначала удалите файл.

Методика:
- **Умножение:** `triton.testing.do_bench`, медиана, кэш L2 очищается перед каждым повтором.
- **Генерация:** `StaticCache` и CUDA graph на один шаг.
- **Perplexity:** wikitext-2-raw-v1 test, 141 непересекающееся окно по 2048 токенов.

Подробности — в [reports/runs.md](reports/runs.md).

## Источники

Triton и PyTorch:
- Triton, учебник по матричному умножению: тайлы, сгруппированный порядок программ, автотюн — https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
- Triton Language API (`tl.dot`, `tl.join`, `tl.split`, `tl.multiple_of`) — https://triton-lang.org/main/python-api/triton.language.html
- KV-кэш и `StaticCache` в transformers — https://huggingface.co/docs/transformers/kv_cache


Квантизация и кернели:
- Hoque et al. Accelerating a Triton Fused Kernel for W4A16 Quantized Inference with SplitK Work Decomposition, 2024 — https://arxiv.org/abs/2402.00025
- Yao et al. ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers, NeurIPS 2022 — https://arxiv.org/abs/2206.01861
- A Comprehensive Evaluation on Quantization Techniques for LLMs, 2025 — https://arxiv.org/abs/2507.17417
- Frantar et al. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models, 2024 — https://arxiv.org/abs/2408.11743
- Williams, Waterman, Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures, 2009 — https://doi.org/10.1145/1498765.1498785
