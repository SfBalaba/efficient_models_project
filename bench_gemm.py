"""П.3: скорость X(bf16) @ W(int4)^T против X @ W(bf16)^T на формах Llama-3.2-1B.

uv run python bench_gemm.py                  # M = 128, 512, 2048
uv run python bench_gemm.py --m 1 16 128 512 2048
uv run python bench_gemm.py --m 1 16 128 512 2048 --sym --out results/gemm_sym.csv   # + симметричная на строку
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from triton.testing import do_bench

from quant import dequantize_int4, int4_matmul, quantize_int4
from quant.matmul_int4 import last_launch_info
from quant.schemes import quantize_int4_sym

DT = torch.bfloat16
SHAPES = {  # nn.Linear.weight [N, K]
    "q/o_proj": (2048, 2048),
    "k/v_proj": (512, 2048),
    "gate/up_proj": (8192, 2048),
    "down_proj": (2048, 8192),
}


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


def bench(fn):
    # медиана; do_bench очищает L2 перед каждым повтором (W 8-32 MiB целиком помещается в 48 MiB L2)
    ms, lo, hi = do_bench(fn, warmup=50, rep=300, quantiles=[0.5, 0.2, 0.8])
    return ms, lo, hi


def run(ms_list, group_size, sym=False):
    rows = []
    gpu = torch.cuda.get_device_name()
    for name, (N, K) in SHAPES.items():
        W = (torch.randn(N, K, device="cuda") * 0.02).to(DT)
        qw, s, z = quantize_int4(W, group_size)
        if sym:
            # симметричная схема со шкалой на строку. Одни и те же веса считаются двумя кернелями:
            # шкала после цикла по K (ROW_SCALE) и шкала в цикле (основной кернель с нулевой точкой 8)
            qs, ss = quantize_int4_sym(W, -1)
            z8 = torch.full_like(ss, 8)
        for M in ms_list:
            x = torch.randn(M, K, device="cuda").to(DT)
            flops = 2 * M * N * K
            io = nbytes(x) + M * N * 2  # вход + выход
            variants = {
                "bf16 F.linear": (lambda: F.linear(x, W), io + nbytes(W)),
                "int4_matmul": (lambda: int4_matmul(x, qw, s, z), io + nbytes(qw, s, z)),
                # dequant пишет плотную W и F.linear читает её заново
                "dequant+F.linear": (lambda: F.linear(x, dequantize_int4(qw, s, z)),
                                     io + nbytes(qw, s, z) + 2 * nbytes(W)),
            }
            if sym:
                variants["int4 sym-row: шкала после цикла"] = (lambda: int4_matmul(x, qs, ss, None),
                                                               io + nbytes(qs, ss))
                variants["int4 sym-row: шкала в цикле"] = (lambda: int4_matmul(x, qs, ss, z8),
                                                           io + nbytes(qs, ss, z8))
            cfg = {}
            for vname, (fn, _) in variants.items():  # автотюн и выбор пути до замера
                if vname.startswith("int4"):
                    fn()
                    cfg[vname] = last_launch_info()

            base_ms = None
            for vname, (fn, bytes_moved) in variants.items():
                ms, lo, hi = bench(fn)
                base_ms = base_ms or ms
                rows.append({
                    "gpu": gpu, "shape": name, "N": N, "K": K, "M": M, "group_size": group_size,
                    "variant": vname, "ms": ms, "ms_p20": lo, "ms_p80": hi,
                    "tflops": flops / ms * 1e-9, "gbps": bytes_moved / ms * 1e-6,
                    "speedup_vs_bf16": base_ms / ms,
                    "config": cfg.get(vname, ""),
                })
    return rows


def print_table(rows):
    hdr = f"{'shape':13s} {'N x K':>11s} {'M':>5s} | {'variant':32s} {'ms':>8s} {'TFLOPS':>7s} {'GB/s':>7s} {'speedup':>7s}  config"
    print(hdr)
    print("-" * len(hdr))
    prev = None
    for r in rows:
        key = (r["shape"], r["M"])
        if prev and key != prev:
            print()
        prev = key
        print(f"{r['shape']:13s} {r['N']:>5d}x{r['K']:<5d} {r['M']:>5d} | {r['variant']:32s} {r['ms']:8.4f} "
              f"{r['tflops']:7.1f} {r['gbps']:7.0f} {r['speedup_vs_bf16']:6.2f}x  {r['config']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--sym", action="store_true", help="добавить симметричную схему со шкалой на строку")
    ap.add_argument("--out", default="results/gemm.csv")
    args = ap.parse_args()

    torch.manual_seed(0)
    rows = run(args.m, args.group_size, args.sym)
    print_table(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {args.out} (triton {triton.__version__}, torch {torch.__version__})")


if __name__ == "__main__":
    main()
