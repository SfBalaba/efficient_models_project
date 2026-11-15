"""Проверка п.2: точность int4_matmul и реальное сжатие памяти. -> results/step2.json

uv run python verify_step2.py
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from quant import dequantize_int4, dequantize_ref, int4_matmul, quantize_int4

DEV = "cuda"
DT = torch.bfloat16
MiB = 2**20

# Llama-3.2-1B: hidden 2048, intermediate 8192, 16 слоёв, 8 KV-голов x 64
LAYER = {
    "q_proj": (2048, 2048), "k_proj": (512, 2048), "v_proj": (512, 2048), "o_proj": (2048, 2048),
    "gate_proj": (8192, 2048), "up_proj": (8192, 2048), "down_proj": (2048, 8192),
}
N_LAYERS = 16
VOCAB, HIDDEN = 128256, 2048  # embed_tokens == lm_head (tied), остаётся bf16
SHAPES = {"q/o (2048x2048)": (2048, 2048), "k/v (512x2048)": (512, 2048),
          "gate/up (8192x2048)": (8192, 2048), "down (2048x8192)": (2048, 8192)}


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


def weight(N, K, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(N, K, device=DEV, generator=g) * 0.02).to(DT)


def activations(M, K):
    # отдельный поток: с тем же seed, что у weight(), строки x совпали бы со строками W
    g = torch.Generator(device=DEV).manual_seed(10_000 + M)
    return torch.randn(M, K, device=DEV, generator=g).to(DT)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# --------------------------------------------------------------------------- точность


def accuracy():
    rows = []
    for name, (N, K) in SHAPES.items():
        W = weight(N, K)
        qw, s, z = quantize_int4(W, 128)
        W_hat = dequantize_ref(qw, s, z)
        for M in (1, 128, 512, 2048):
            x = activations(M, K)
            ref = x.float() @ W_hat.float().T          # точный результат для int4-весов
            y = int4_matmul(x, qw, s, z)
            y_cublas = F.linear(x, W_hat)              # cuBLAS bf16 на тех же весах
            y_bf16 = F.linear(x, W)                    # исходные bf16 веса
            rows.append({
                "shape": name, "M": M,
                "kernel_rel_err": rel(y, ref),
                "kernel_max_abs": (y.float() - ref).abs().max().item(),
                "cublas_rel_err": rel(y_cublas, ref),
                "cublas_max_abs": (y_cublas.float() - ref).abs().max().item(),
                "vs_bf16_weights_rel": rel(y, y_bf16),  # вклад самой квантизации
            })
    return rows


# --------------------------------------------------------------------------- память


def per_matrix_memory():
    rows = []
    for name, (N, K) in SHAPES.items():
        W = weight(N, K)
        for g in (32, 64, 128, -1):
            torch.cuda.synchronize()
            m0 = torch.cuda.memory_allocated()
            qw, s, z = quantize_int4(W, g)
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated() - m0
            rows.append({
                "shape": name, "group": "per-channel" if g == -1 else g,
                "bf16_bytes": nbytes(W), "qweight_bytes": nbytes(qw), "meta_bytes": nbytes(s, z),
                "allocated_bytes": alloc,
                "ratio_weights": nbytes(W) / nbytes(qw),
                "ratio_total": nbytes(W) / nbytes(qw, s, z),
            })
            del qw, s, z
    return rows


def model_memory(group=128):
    """Все 112 линейных слоёв Llama-3.2-1B: bf16 -> int4, замер через memory_allocated."""
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    dense = [{k: weight(*shp, seed=i * 10 + j) for j, (k, shp) in enumerate(LAYER.items())} for i in range(N_LAYERS)]
    torch.cuda.synchronize()
    dense_alloc = torch.cuda.memory_allocated() - base
    dense_bytes = sum(nbytes(w) for layer in dense for w in layer.values())

    quant = []
    for layer in dense:
        quant.append({k: quantize_int4(layer[k], group) for k in list(layer)})
        layer.clear()  # освобождаем оригиналы по ходу
    del dense
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    quant_alloc = torch.cuda.memory_allocated() - base
    q_bytes = sum(nbytes(qw) for layer in quant for qw, _, _ in layer.values())
    meta_bytes = sum(nbytes(s, z) for layer in quant for _, s, z in layer.values())
    del quant

    embed = VOCAB * HIDDEN * 2
    norms = (2 * N_LAYERS + 1) * HIDDEN * 2
    return {
        "group": group,
        "n_linear": N_LAYERS * len(LAYER),
        "linear_params": dense_bytes // 2,
        "linear_bf16_bytes": dense_bytes, "linear_bf16_allocated": dense_alloc,
        "linear_qweight_bytes": q_bytes, "linear_meta_bytes": meta_bytes,
        "linear_int4_allocated": quant_alloc,
        "ratio_linear_weights": dense_bytes / q_bytes,
        "ratio_linear_total": dense_bytes / (q_bytes + meta_bytes),
        "ratio_linear_allocated": dense_alloc / quant_alloc,
        "embed_bytes": embed, "norm_bytes": norms,
        "model_bf16_bytes": dense_bytes + embed + norms,
        "model_int4_bytes": q_bytes + meta_bytes + embed + norms,
        "ratio_model": (dense_bytes + embed + norms) / (q_bytes + meta_bytes + embed + norms),
    }


def runtime_peak():
    """Пиковая доп. память во время умножения: int4_matmul не должен материализовать плотную W."""
    rows = []
    for name in ("gate/up (8192x2048)", "down (2048x8192)"):
        N, K = SHAPES[name]
        W = weight(N, K)
        qw, s, z = quantize_int4(W, 128)
        for M in (128, 512, 2048):
            x = activations(M, K)
            variants = {
                "bf16 F.linear": lambda: F.linear(x, W),
                "int4_matmul": lambda: int4_matmul(x, qw, s, z),
                "dequant + F.linear": lambda: F.linear(x, dequantize_int4(qw, s, z)),
            }
            for vname, fn in variants.items():
                fn()  # прогрев / автотюн
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                y = fn()
                torch.cuda.synchronize()
                rows.append({
                    "shape": name, "M": M, "variant": vname,
                    "resident_weight_bytes": nbytes(W) if vname.startswith("bf16") else nbytes(qw, s, z),
                    "output_bytes": nbytes(y),
                    "peak_extra_bytes": torch.cuda.max_memory_allocated() - base,
                })
                del y
    return rows


def main():
    res = {
        "accuracy": accuracy(),
        "per_matrix_memory": per_matrix_memory(),
        "model_memory": [model_memory(g) for g in (128, 64, 32, -1)],
        "runtime_peak": runtime_peak(),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/step2.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")

    print("accuracy (g128):")
    for r in res["accuracy"]:
        print(f"  {r['shape']:22s} M={r['M']:5d}  kernel rel={r['kernel_rel_err']:.2e} max={r['kernel_max_abs']:.2e}"
              f" | cuBLAS rel={r['cublas_rel_err']:.2e} max={r['cublas_max_abs']:.2e}"
              f" | vs bf16 W rel={r['vs_bf16_weights_rel']:.4f}")
    print("per-matrix memory:")
    for r in res["per_matrix_memory"]:
        print(f"  {r['shape']:22s} g={r['group']!s:12s} {r['bf16_bytes'] / MiB:7.2f} -> "
              f"{(r['qweight_bytes'] + r['meta_bytes']) / MiB:6.2f} MiB (alloc {r['allocated_bytes'] / MiB:6.2f})"
              f"  x{r['ratio_weights']:.2f} / x{r['ratio_total']:.3f}")
    print("model memory:")
    for r in res["model_memory"]:
        print(f"  g={r['group']!s:4s} linear {r['linear_bf16_allocated'] / MiB:.1f} -> {r['linear_int4_allocated'] / MiB:.1f} MiB"
              f" (x{r['ratio_linear_allocated']:.3f}), model {r['model_bf16_bytes'] / MiB:.1f} -> "
              f"{r['model_int4_bytes'] / MiB:.1f} MiB (x{r['ratio_model']:.2f})")
    print("runtime peak extra:")
    for r in res["runtime_peak"]:
        print(f"  {r['shape']:22s} M={r['M']:5d} {r['variant']:20s} weights {r['resident_weight_bytes'] / MiB:6.2f} MiB"
              f"  peak extra {r['peak_extra_bytes'] / MiB:7.2f} MiB (output {r['output_bytes'] / MiB:.2f})")


if __name__ == "__main__":
    main()
