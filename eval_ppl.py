"""П.5: perplexity на wikitext2 (test) для bf16 и int4 + время прогона. -> results/ppl.csv (дописывается)

uv run python eval_ppl.py                                   # bf16, int4 g128
uv run python eval_ppl.py --runs int4:64 int4:32 int4:-1    # абляции group size (-1 = per-channel)
uv run python eval_ppl.py --runs fake4:128                  # те же int4-веса, деквантизованные в nn.Linear (cuBLAS)

Протокол как в GPTQ/AWQ: тест склеивается через "\\n\\n", токенизируется целиком, режется на
непересекающиеся окна по --seqlen токенов (хвост отбрасывается); PPL = exp(средний NLL по всем
предсказанным токенам).
"""

import argparse
import csv
import gc
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant import QuantLinear, dequantize_int4, model_size_bytes, quantize_int4, quantize_model


def load_wikitext(tok, seqlen):
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids[0]
    n = ids.numel() // seqlen
    return ids[: n * seqlen].view(n, seqlen)


def fake_quantize(model, group_size):
    """Веса nn.Linear заменяются на деквантизованные int4 (bf16): эталон «та же квантизация без наших GEMM»."""
    n = 0
    for layer in model.model.layers:
        for m in layer.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data = dequantize_int4(*quantize_int4(m.weight.data, group_size))
                n += 1
    return n


@torch.no_grad()
def run(spec, args, tok, windows):
    mode, _, g = spec.partition(":")
    group = int(g) if g else 128
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda").eval()
    n_q = 0
    if mode == "int4":
        n_q = quantize_model(model, group)
    elif mode == "fake4":
        n_q = fake_quantize(model, group)
    elif mode != "bf16":
        raise ValueError(f"неизвестный режим {spec}")
    if mode == "int4":
        assert sum(isinstance(m, QuantLinear) for m in model.modules()) == n_q == 112

    model(windows[:1].cuda())  # прогрев: автотюн и выбор путей для M = seqlen
    torch.cuda.synchronize()

    nll, count, fwd_s = 0.0, 0, 0.0
    for w in windows:
        x = w[None].cuda()
        torch.cuda.synchronize()
        t = time.perf_counter()
        logits = model(x).logits
        torch.cuda.synchronize()
        fwd_s += time.perf_counter() - t
        # NLL следующего токена; логиты в fp32 только для вычисления потерь
        nll += F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum").item()
        count += x.shape[1] - 1
        del logits

    r = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model, "mode": mode, "group_size": group if mode != "bf16" else "",
        "seqlen": args.seqlen, "windows": len(windows), "tokens": count,
        "nll": nll / count, "ppl": math.exp(nll / count),
        "forward_s": fwd_s, "tok_s": windows.numel() / fwd_s,
        "model_mib": model_size_bytes(model) / 2**20,
    }
    del model
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    ap.add_argument("--runs", nargs="+", default=["bf16", "int4:128"],
                    help="bf16 | int4:G | fake4:G, G = group size, -1 = per-channel")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="только первые N окон (для отладки)")
    ap.add_argument("--out", default="results/ppl.csv")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    windows = load_wikitext(tok, args.seqlen)
    if args.limit:
        windows = windows[: args.limit]
    print(f"wikitext2 test: {len(windows)} окон x {args.seqlen} токенов")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.runs:
        r = run(spec, args, tok, windows)
        print(f"{spec:10s} PPL {r['ppl']:.3f} (NLL {r['nll']:.4f}) | forward {r['forward_s']:.1f} s, "
              f"{r['tok_s']:.0f} tok/s | модель {r['model_mib']:.0f} MiB", flush=True)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r))
            if new:
                w.writeheader()
            w.writerow(r)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
