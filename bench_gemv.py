"""Малые M: вклад GEMV-пути. Каждый путь int4_matmul меряется отдельно + bf16 + потолок чтения.

baseline - кернель до оптимизации малых M: пути с tl.dot без подсказки выравнивания и без GEMV
(те же исходные конфиги с ALIGN_HINT=False), измеряется в том же прогоне той же методикой.

uv run python bench_gemv.py                      # M = 1 2 4 8 16 -> results/gemv.csv
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.testing import do_bench

from quant import int4_matmul, quantize_int4
from quant.matmul_int4 import (
    _CONFIGS, _KEY, _SPLITK_CONFIGS, _heur, _launch, _prune_configs, available_paths, last_launch_info,
)

SHAPES = {"q/o_proj": (2048, 2048), "k/v_proj": (512, 2048), "gate/up_proj": (8192, 2048), "down_proj": (2048, 8192)}


@triton.jit
def _read_kernel(X, Y, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    # эталон «только чтение»: тот же объём байт, что у qweight + scales/zeros
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in tl.static_range(ITERS):
        offs = pid * BLOCK * ITERS + i * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(X + offs, mask=offs < n, other=0)
    tl.store(Y + pid, tl.sum(acc))


def read_ceiling(nbytes: int) -> float:
    n = nbytes // 4
    x = torch.ones(n, device="cuda", dtype=torch.int32)
    best = float("inf")
    for block, iters, warps in [(1024, 4, 4), (2048, 4, 8), (1024, 8, 4), (512, 8, 4)]:
        y = torch.empty(triton.cdiv(n, block * iters), device="cuda", dtype=torch.int32)
        grid = (triton.cdiv(n, block * iters),)
        best = min(best, do_bench(lambda: _read_kernel[grid](x, y, n, BLOCK=block, ITERS=iters, num_warps=warps),
                                  warmup=25, rep=200, return_mode="median"))
    return best


def _unaligned(configs):
    out = []
    for c in configs:
        if c.kwargs["ALIGN_HINT"]:  # исходные конфиги; варианты без подсказки - их копии
            out.append(triton.Config({**c.kwargs, "ALIGN_HINT": False}, num_warps=c.num_warps, num_stages=c.num_stages))
    return out


_BASE = {
    "direct": triton.autotune(configs=_unaligned(_CONFIGS), key=_KEY,
                              prune_configs_by={"early_config_prune": _prune_configs})(_heur),
    "splitk": triton.autotune(configs=_unaligned(_SPLITK_CONFIGS), key=_KEY,
                              prune_configs_by={"early_config_prune": _prune_configs}, reset_to_zero=["Y"])(_heur),
}


def baseline(x, qw, s, z, path):
    M, K = x.shape
    N = qw.shape[0]
    if path == "direct":
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]),)  # noqa: E731
    else:
        y = torch.zeros((M, N), dtype=torch.float32, device=x.device)
        grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]), m["SPLIT_K"])  # noqa: E731
    _BASE[path][grid](x, qw, s, z, y, M, N, K, triton.next_power_of_2(M), x.stride(0), x.stride(1),
                      qw.stride(0), qw.stride(1), s.stride(0), s.stride(1), y.stride(0), y.stride(1), GROUP=128)
    return y if path == "direct" else y.to(x.dtype)


def bench(fn):
    return do_bench(fn, warmup=50, rep=300, return_mode="median")  # L2 очищается перед каждым повтором


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", default="results/gemv.csv")
    args = ap.parse_args()
    torch.manual_seed(0)

    rows = []
    for name, (N, K) in SHAPES.items():
        W = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
        qw, s, z = quantize_int4(W, 128)
        q_bytes = qw.numel() * 4 + s.numel() * 2 + z.numel() * 2
        ceil_ms = read_ceiling(q_bytes)
        for M in args.m:
            x = torch.randn(M, K, device="cuda").bfloat16()
            mb = triton.next_power_of_2(M)
            r = {"shape": name, "N": N, "K": K, "M": M, "int4_bytes": q_bytes, "read_ceiling_ms": ceil_ms,
                 "bf16_ms": bench(lambda: F.linear(x, W))}
            for path in ("direct", "splitk", "gemv", "gemv_splitk"):
                if path not in available_paths(M, K):
                    r[f"{path}_ms"] = None
                    continue
                _launch(path, x, qw, s, z, 128, mb)  # автотюн
                r[f"{path}_ms"] = bench(lambda p=path: _launch(p, x, qw, s, z, 128, mb))
                r[f"{path}_cfg"] = last_launch_info()
            for path in ("direct", "splitk"):
                baseline(x, qw, s, z, path)  # автотюн
                r[f"baseline_{path}_ms"] = bench(lambda p=path: baseline(x, qw, s, z, p))
            r["baseline_ms"] = min(r["baseline_direct_ms"], r["baseline_splitk_ms"])
            int4_matmul(x, qw, s, z)  # автовыбор пути
            r["auto_path"] = last_launch_info()
            r["auto_ms"] = bench(lambda: int4_matmul(x, qw, s, z))
            r["dot_best_ms"] = min(r["direct_ms"], r["splitk_ms"])  # пути с tl.dot после выравнивания, без GEMV
            rows.append(r)

            print(f"{name:13s} M={M:2d} | bf16 {r['bf16_ms']*1e3:6.1f} | direct {r['direct_ms']*1e3:6.1f} "
                  f"splitk {r['splitk_ms']*1e3:6.1f} | gemv {r['gemv_ms']*1e3:6.1f} gemv_sk {r['gemv_splitk_ms']*1e3:6.1f} "
                  f"| auto {r['auto_ms']*1e3:6.1f} ({r['auto_path'].split(':')[0]}) | read ceiling {ceil_ms*1e3:5.1f} us"
                  f" | baseline {r['baseline_ms']*1e3:6.1f} -> x{r['baseline_ms']/r['auto_ms']:.2f}, vs bf16 x{r['bf16_ms']/r['auto_ms']:.2f}, "
                  f"{q_bytes / r['auto_ms'] * 1e-6:.0f} GB/s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
