"""Сетка «схема × размер группы»: perplexity (fake-quant) и ошибка весов. -> results/sweep.csv

uv run python sweep_schemes.py

eps2 — ||W - W_hat||^2 / ||W||^2 по всем 112 слоям вместе. Группы: 16..512, row (шкала на строку),
tensor (одна шкала на матрицу). bits — бит на вес в формате схемы: 4 + 32/G (asym) или 4 + 16/G (sym).
"""

import csv
import math

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_ppl import load_wikitext
from quant import SCHEMES, fake_quant
from quant.schemes import sym_scales

MODEL = "unsloth/Llama-3.2-1B-Instruct"
GROUPS = [16, 32, 64, 128, 256, 512, "row", "tensor"]


def quant(W, scheme, G):
    if G == "tensor":
        if scheme.startswith("sym"):  # grid Triton-упаковки здесь больше лимита CUDA 65535, считаем на torch
            w = W.reshape(1, -1)
            sc = sym_scales(w, -1, scheme.endswith("mse")).float()
            return ((w.float() / sc + 0.5).floor().clamp(-8, 7) * sc).to(W.dtype).reshape(W.shape)
        return fake_quant(W.reshape(1, -1).contiguous(), scheme, -1).reshape(W.shape)
    return fake_quant(W, scheme, -1 if G == "row" else G)


@torch.no_grad()
def ppl(model, windows):
    nll = n = 0
    for w in windows:
        x = w.cuda()
        logits = model(x[None]).logits[0, :-1].float()
        nll += F.cross_entropy(logits, x[1:], reduction="sum").item()
        n += x.numel() - 1
    return nll / n


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    windows = load_wikitext(tok, 2048)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    lins = [m for layer in model.model.layers for m in layer.modules() if isinstance(m, torch.nn.Linear)]
    orig = [m.weight.data.clone() for m in lins]
    norm2 = sum(w.float().pow(2).sum().item() for w in orig)
    numel = sum(w.numel() for w in orig)
    base = ppl(model, windows)
    rows = [{"scheme": "bf16", "group": "", "bits": 16, "eps2": 0.0, "nll": base, "ppl": math.exp(base), "dnll": 0.0}]
    for G in GROUPS:
        for scheme in SCHEMES:
            err2 = meta = 0.0
            for m, w in zip(lins, orig):
                q = quant(w, scheme, G)
                err2 += (w.float() - q.float()).pow(2).sum().item()
                n_groups = 1 if G == "tensor" else w.shape[0] * (1 if G == "row" else w.shape[1] // G)
                meta += n_groups * (16 if scheme.startswith("sym") else 32)
                m.weight.data = q
            nll = ppl(model, windows)
            rows.append({"scheme": scheme, "group": G, "bits": 4 + meta / numel, "eps2": err2 / norm2, "nll": nll,
                         "ppl": math.exp(nll), "dnll": nll - base})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            with open("results/sweep.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)


if __name__ == "__main__":
    main()
