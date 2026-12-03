Нужно **8 программ**: 3 модуля с кодом (библиотека) и 5 скриптов, которые её запускают. Можно уложиться и в 3–4 файла, но так тесты, бенчмарк и eval проще отлаживать по отдельности.

## Структура проекта

```
int4_llama/
├── quant/
│   ├── quantize.py        # 1. кернель квантизации + упаковки
│   ├── matmul_int4.py     # 2. GEMM-кернель X16 @ W4^T
│   └── qlinear.py         # 3. QuantLinear + замена слоёв в модели
├── tests/
│   └── test_kernels.py    # 4. проверка корректности
├── bench_gemm.py          # 5. микробенчмарк GEMM (п.3 задания)
├── eval_ppl.py            # 6. perplexity на wikitext2
├── bench_model.py         # 7. скорость и память всей модели
└── make_report.py         # 8. таблицы и графики (опционально)
```

Примерный объём: около 600–900 строк, из них на кернели приходится примерно 250–350.

---

## Библиотека (п.1, 2, 4 задания)

### 1. `quant/quantize.py`: квантизация fp16/bf16 → int4
Около 120–150 строк. Что внутри:
- `@triton.jit _quantize_kernel(W, Q, S, Z, N, K, GROUP, ...)`: один program обрабатывает блок строк × группу. Он считает min/max, затем scale и zero, округляет и обрезает до [0, 15], пакует по 8 значений в int32 (`q << 4*i`) и записывает результат.
- `quantize_int4(W, group_size=128) -> (qweight[N, K//8] int32, scales, zeros)`: Python-обёртка, которая проверяет формы и запускает grid.
- `dequantize_int4(...)`: простой Triton- или torch-кернель для проверки и для варианта «dequant + matmul» в бенчмарке.
- `quantize_ref(...)` / `dequantize_ref(...)`: эталонная реализация на чистом torch для тестов.
- `memory_report(W, qweight, scales, zeros)`: печатает размеры и коэффициент сжатия (≈4× для одних весов и ≈3.76× вместе с метаданными).

### 2. `quant/matmul_int4.py`: GEMM X @ W4ᵀ
Около 120–180 строк, это самая сложная часть. Что внутри:
- `@triton.autotune(configs=[...], key=["M","N","K"])`: 8–15 конфигов, перебор BM/BN/BK, `num_warps` и `num_stages`.
- `@triton.jit _int4_matmul_kernel(X, Qw, S, Z, Y, M, N, K, strides..., GROUP, BM, BN, BK)`. Цикл по K:
  1. загрузка тайла X;
  2. загрузка упакованного W;
  3. распаковка `(w >> ((k % 8) * 4)) & 0xF`;
  4. `(q - z) * s` и приведение к bf16;
  5. `tl.dot` в fp32-аккумулятор.
- `int4_matmul(x, qweight, scales, zeros) -> y`: обёртка с проверкой dtype и contiguous и вычислением grid.

### 3. `quant/qlinear.py`: квантизованный линейный слой
Около 60–80 строк. Что внутри:
- `class QuantLinear(nn.Module)`:
  - `register_buffer` для qweight, scales и zeros;
  - `from_linear(lin, group_size)` вызывает `quantize_int4`;
  - `forward` делает reshape 3D → 2D, вызывает `int4_matmul` и делает reshape обратно.
- `quantize_model(model, group_size, skip=("lm_head",))`: обходит `model.model.layers` и заменяет все 112 `nn.Linear`, освобождая оригиналы по ходу.
- `model_size_bytes(model)`: суммирует параметры и буферы.

---

## Скрипты

### 4. `tests/test_kernels.py`: корректность
Около 80–100 строк, pytest. Тесты:
- квантизация через Triton совпадает с `quantize_ref` побитово;
- ошибка `dequant(quant(W))` против W (MSE и max abs) укладывается в ожидаемые границы;
- `int4_matmul` сходится с `x @ dequant(W).T` с допуском около 1e-2. Параметризация: 4 формы Llama × M ∈ {1, 7, 128, 512, 2048}, причём «неровные» M проверяют маски;
- `QuantLinear` даёт тот же результат на 3D-входе.

### 5. `bench_gemm.py`: п.3 задания
Около 80–100 строк. Что делает:
- проходит по 4 формам W × M ∈ {128, 512, 2048}, а также, по желанию, M ∈ {1, 16};
- сравнивает варианты: `F.linear` bf16, `int4_matmul` и, по желанию, `dequant + F.linear`;
- меряет через `triton.testing.do_bench` время в мс, TFLOPS, GB/s и speedup;
- выводит таблицу в консоль и `results/gemm.csv`. Это 24 обязательных замера.

### 6. `eval_ppl.py`: perplexity на wikitext2
Около 70–90 строк. Что делает:
- принимает аргументы `--mode {bf16,int4} --group-size 128 --seqlen 2048`;
- загружает модель и, при mode=int4, вызывает `quantize_model`;
- загружает `wikitext-2-raw-v1` test, склеивает текст, токенизирует и режет на окна по 2048;
- считает NLL по окнам, затем PPL = exp(mean), и общее время прогона;
- дописывает результат в `results/ppl.csv`.

Запусков минимум 2 (bf16 и int4 g128), с абляциями 4–6 (per-channel, g64/g32).

### 7. `bench_model.py`: скорость и память всей модели
Около 80–100 строк. Что меряет:
- prefill: forward для batch=1 × {128, 512, 2048} токенов, bf16 против int4;
- decode: `generate` на 128–256 новых токенов, результат в tokens/s;
- память: `memory_allocated` модели и `max_memory_allocated` на прогоне;
- sanity-check: печатает ответ модели на 2–3 промпта, чтобы глазами убедиться, что текст осмысленный.

Результат пишет в `results/model.csv`.

### 8. `make_report.py`: опционально
Около 50 строк. Читает CSV из `results/` и строит:
- график speedup от M для каждой формы;
- сводную таблицу памяти, PPL и скорости в markdown.

---

## Порядок работы

1. `quantize.py`, затем тесты квантизации из `test_kernels.py`.
2. `matmul_int4.py`, затем тесты GEMM. Пока тесты не проходят, к бенчмаркам не переходить.
3. `bench_gemm.py`.
4. `qlinear.py`, затем sanity-check генерации.
5. `eval_ppl.py` и `bench_model.py`.
6. `make_report.py`.

Могу сразу написать эти файлы. Начать лучше с `quantize.py` и `matmul_int4.py` вместе с тестами: это основа, на которой держится всё остальное.