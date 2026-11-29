"""Llama-3.2-1B-Instruct целиком: bf16 (бейзлайн) против int4 — память, prefill, decode, sanity-check.

uv run python bench_model.py                         # -> results/model.csv, results/generations.md
uv run python bench_model.py --modes int4 --group-size 64
uv run python bench_model.py --modes bf16 int4:32:asym int4:-1:sym-mse --out results/model_groups.csv \
    --gen-out results/generations_groups.md           # режим int4[:G[:схема]], схемы - quant/schemes.py
"""

import argparse
import csv
import gc
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from quant import model_size_bytes, quantize_model

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Explain in two sentences what quantization of neural network weights is.",
    "Write a Python function that returns the n-th Fibonacci number.",
]
MiB = 2**20


def gpu_util() -> str:
    # GPU общий: на нём крутится чужой сервис, фиксируем загрузку на момент замера
    return subprocess.run("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits",
                          shell=True, capture_output=True, text=True).stdout.strip()


def cuda_ms(fn, warmup=3, iters=10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def wall_s(fn) -> float:
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t


def capture(fn):
    """CUDA graph для fn: прогрев на отдельном стриме, затем захват. Возвращает (graph, выход)."""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def graph_ms(g, iters=20) -> float:
    return cuda_ms(g.replay, warmup=3, iters=iters)


@torch.no_grad()
def static_decode(model, ids, n, graph):
    """Greedy decode со StaticCache; graph=True - каждый шаг одним replay CUDA graph (без накладных расходов CPU).

    Возвращает (токены, мс на токен). Маска внимания - статическая 4D, её HF передаёт в SDPA как есть.
    """
    L = ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=L + n + 8)
    out = model(ids, past_key_values=cache, cache_position=torch.arange(L, device="cuda"), use_cache=True,
                logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    mask = torch.zeros(1, 1, 1, L + n + 8, dtype=torch.bool, device="cuda")
    mask[..., :L + 1] = True
    s_in, s_pos = nxt.clone(), torch.tensor([L], device="cuda")

    def step():
        return model(s_in, attention_mask=mask, past_key_values=cache, cache_position=s_pos,
                     use_cache=True).logits[:, -1].argmax(-1, keepdim=True)

    if graph:
        g, s_out = capture(step)
        # StaticLayer пишет по своему счётчику cumulative_length (тензор на GPU); прогрев его сдвинул
        for layer in cache.layers:
            layer.cumulative_length.fill_(L)
        run = lambda: (g.replay(), s_out)[1]  # noqa: E731
    else:
        run = step
    toks = [nxt]
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n - 1):
        o = run()
        toks.append(o.clone())
        s_in.copy_(o)
        s_pos.add_(1)
        mask.index_fill_(3, s_pos, True)
    torch.cuda.synchronize()
    return torch.cat(toks, 1), (time.perf_counter() - t) / (n - 1) * 1e3


def load(model_id):
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    return m.to("cuda").eval()


@torch.no_grad()
def run_mode(mode, args, tok, ref_logprobs):
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    model = load(args.model)
    kind, _, rest = mode.partition(":")
    g, _, scheme = rest.partition(":")
    group = int(g) if g else args.group_size
    scheme = scheme or "asym"
    r = {"mode": kind, "group_size": group if kind == "int4" else "", "scheme": scheme if kind == "int4" else ""}
    if kind == "int4":
        t = time.perf_counter()
        r["n_quantized"] = quantize_model(model, group, scheme=scheme)
        torch.cuda.synchronize()
        r["quantize_s"] = time.perf_counter() - t
    gc.collect()
    torch.cuda.empty_cache()
    r["model_bytes"] = model_size_bytes(model)
    r["allocated_bytes"] = torch.cuda.memory_allocated() - base

    # prefill: один forward, logits только для последнего токена (как в generate)
    g = torch.Generator().manual_seed(0)
    for L in args.prefill:
        ids = torch.randint(0, tok.vocab_size, (1, L), generator=g).cuda()
        torch.cuda.reset_peak_memory_stats()
        r[f"prefill_{L}_ms"] = cuda_ms(lambda: model(ids, use_cache=False, logits_to_keep=1))
        r[f"prefill_{L}_peak_bytes"] = torch.cuda.max_memory_allocated() - base
        r[f"prefill_{L}_gpu_util"] = gpu_util()
        graph, _ = capture(lambda: model(ids, use_cache=False, logits_to_keep=1))
        r[f"prefill_{L}_graph_ms"] = graph_ms(graph)
        del graph

    # decode: время на токен = (t(N токенов) - t(1 токен)) / (N - 1), prefill промпта вычитается
    msgs = [{"role": "user", "content": "Write a long story about a robot who learns to paint."}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    prompt = {k: v.cuda() for k, v in prompt.items()}
    gen = lambda n: model.generate(**prompt, max_new_tokens=n, min_new_tokens=n, do_sample=False,  # noqa: E731
                                   pad_token_id=tok.eos_token_id)
    gen(8)  # прогрев: автотюн для M=1 и длины промпта
    N = args.new_tokens
    t1 = statistics.median(wall_s(lambda: gen(1)) for _ in range(3))
    torch.cuda.reset_peak_memory_stats()
    tN = statistics.median(wall_s(lambda: gen(N)) for _ in range(3))
    r["decode_peak_bytes"] = torch.cuda.max_memory_allocated() - base
    r["decode_ms_per_token"] = (tN - t1) / (N - 1) * 1e3
    r["decode_tok_s"] = 1e3 / r["decode_ms_per_token"]
    r["generate_wall_s"] = tN
    r["decode_gpu_util"] = gpu_util()

    # decode под CUDA graph: тот же greedy, но без накладных расходов CPU на запуск ~700 кернелов на токен
    static_decode(model, prompt["input_ids"], 8, graph=False)  # прогрев
    toks_eager, r["decode_static_eager_ms_per_token"] = static_decode(model, prompt["input_ids"], N, graph=False)
    toks_graph, r["decode_graph_ms_per_token"] = static_decode(model, prompt["input_ids"], N, graph=True)
    r["decode_graph_tok_s"] = 1e3 / r["decode_graph_ms_per_token"]
    r["graph_matches_eager"] = (toks_graph == toks_eager).float().mean().item()  # < 1.0, если для prefill или decode выбран split-K
    r["decode_graph_gpu_util"] = gpu_util()
    if kind == "int4":
        # пути, выбранные замером для decode (M=1); split-K пути недетерминированы (атомарное сложение),
        # поэтому при них greedy-последовательности графа и eager могут разойтись через десятки токенов
        from quant.matmul_int4 import _PATH_CACHE
        row = scheme.startswith("sym") and group == -1
        r["paths_m1"] = " ".join(f"{n}x{k}:{p}" for (mb, n, k, gr, _, rs), p in _PATH_CACHE.items()
                                 if mb == 1 and rs == row and gr == (k if group == -1 else group))

    # чистое время GPU на токен (сумма длительностей кернелов): видно, упирается ли decode в CPU
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        gen(N)
        torch.cuda.synchronize()
    kernels = [e for e in p.events() if e.device_type.name == "CUDA"]
    r["decode_gpu_ms_per_token"] = sum(e.device_time for e in kernels) / 1e3 / N
    r["decode_kernels_per_token"] = len(kernels) / N
    # разбивка для оценки по Амдалу: lm_head - единственный кернел дольше 0.6 мс на шаге (128256x2048 bf16)
    split = {"linear": 0.0, "lm_head": 0.0, "other": 0.0}
    for e in kernels:
        name = e.name.lower()
        if e.device_time > 600:
            split["lm_head"] += e.device_time
        elif any(t in name for t in ("gemv", "gemm", "cutlass", "int4", "kernel2", "splitk")):
            split["linear"] += e.device_time
        else:
            split["other"] += e.device_time
    for k, v in split.items():
        r[f"decode_gpu_{k}_ms_per_token"] = v / 1e3 / N

    # sanity: ответы на промпты; качество - совпадение top-1 и KL к bf16 на одних и тех же последовательностях
    texts, seqs = [], []
    for q in PROMPTS:
        enc = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        enc = {k: v.cuda() for k, v in enc.items()}
        out = model.generate(**enc, max_new_tokens=args.sanity_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        seqs.append((out[0], enc["input_ids"].shape[1]))
    r["texts"] = texts
    if ref_logprobs is None:  # bf16: запоминаем распределения на собственных ответах
        ref_logprobs = [(s, start, torch.log_softmax(model(s[None]).logits[0, start - 1:-1].float(), -1).cpu())
                        for s, start in seqs]
    else:
        kl, agree, n = 0.0, 0, 0
        for s, start, lp_ref in ref_logprobs:
            lp = torch.log_softmax(model(s.cuda()[None]).logits[0, start - 1:-1].float(), -1).cpu()
            kl += (lp_ref.exp() * (lp_ref - lp)).sum().item()
            agree += (lp.argmax(-1) == lp_ref.argmax(-1)).sum().item()
            n += lp.shape[0]
        r["kl_to_bf16"] = kl / n
        r["top1_agree_with_bf16"] = agree / n
        r["eval_tokens"] = n

    del model
    return r, ref_logprobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    ap.add_argument("--modes", nargs="+", default=["bf16", "int4"])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--prefill", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--sanity-tokens", type=int, default=64)
    ap.add_argument("--out", default="results/model.csv")
    ap.add_argument("--gen-out", default="results/generations.md")
    args = ap.parse_args()
    if len(args.modes) > 1 and args.modes[0] != "bf16":
        print("! KL/top-1 к bf16 считаются, только если первым идёт режим bf16")

    tok = AutoTokenizer.from_pretrained(args.model)
    rows, ref = [], None
    for mode in args.modes:
        r, ref = run_mode(mode, args, tok, ref if mode != "bf16" else None)
        rows.append(r)
        print(f"\n=== {mode} ===")
        for k, v in r.items():
            if k == "texts":
                continue
            if k.endswith("bytes"):
                v = f"{v / MiB:.1f} MiB"
            elif isinstance(v, float):
                v = f"{v:.4g}"
            print(f"  {k}: {v}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "texts"))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
    with open(args.gen_out, "w") as f:
        f.write(f"# Sanity-check генерации ({args.model}, greedy, {args.sanity_tokens} токенов)\n")
        for i, q in enumerate(PROMPTS):
            f.write(f"\n## {q}\n")
            for r in rows:
                f.write(f"\n**{r['mode']}{' g' + str(r['group_size']) if r['group_size'] else ''}"
                        f"{' ' + r['scheme'] if r['scheme'] else ''}:**\n\n> "
                        + r["texts"][i].replace("\n", "\n> ") + "\n")
    print(f"\n-> {args.out}, {args.gen_out}")


if __name__ == "__main__":
    main()
