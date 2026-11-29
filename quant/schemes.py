"""Альтернативные схемы квантизации для сравнения с основной (асимметричная RTN, группа 128).

Схема задаётся строкой:
    asym      — основная: шкала и нулевая точка на группу, диапазон [min(w,0), max(w,0)]
    asym-mse  — то же, но диапазон сжат множителем α, подобранным по MSE для каждой группы
    sym       — симметричная: q ∈ [-8, 7], шкала = absmax / 7, хранится u = q + 8
    sym-mse   — то же, шкала = α · absmax / 7 с α, подобранным по MSE

group_size = -1 — одна шкала на строку (per-channel). Округление везде floor(x + 0.5), как в кернелях.

Форматы для кернелей:
    sym, строка (G = K): qweight [N, K/8] (u = q + 8) и scales [N, 1]; int4_matmul(..., zeros=None) применяет
                         шкалу один раз после цикла по K (ROW_SCALE).
    sym, группа:         то же, что asym с нулевой точкой 8: идёт через основной кернель.
    asym-mse:            тот же формат, что asym; меняются только scales/zeros.
"""

import torch
import triton
import triton.language as tl

QMAX = 15
ALPHAS = torch.linspace(1.0, 0.5, 21).tolist()  # сетка клиппинга для поиска по MSE


def _group(K: int, group_size: int) -> int:
    G = K if group_size in (-1, None, 0) else group_size
    if K % G or G % 8:
        raise ValueError(f"K={K} и group_size={G} несовместимы")
    return G


def _round(x):
    return torch.floor(x + 0.5)


# --------------------------------------------------------------------------- симметричная


def _sym_quant(w, s):
    """w [.., G] fp32, s [.., 1] fp32 -> q ∈ [-8, 7] (fp32)."""
    return _round(w / s).clamp(-8, 7)


def sym_scales(W: torch.Tensor, group_size: int = -1, mse: bool = False) -> torch.Tensor:
    """Шкалы [N, K/G] в dtype W: absmax / 7, или α · absmax / 7 с лучшим по MSE α."""
    N, K = W.shape
    G = _group(K, group_size)
    w = W.float().reshape(N, K // G, G)
    amax = w.abs().amax(-1, keepdim=True)

    def scale(alpha):
        s = (alpha * amax / 7).to(W.dtype).float()
        return torch.where(s == 0, torch.ones_like(s), s)

    best = scale(1.0)
    if mse:
        best_err = ((w - _sym_quant(w, best) * best) ** 2).sum(-1, keepdim=True)
        for a in ALPHAS[1:]:
            s = scale(a)
            err = ((w - _sym_quant(w, s) * s) ** 2).sum(-1, keepdim=True)
            better = err < best_err
            best = torch.where(better, s, best)
            best_err = torch.where(better, err, best_err)
    return best.squeeze(-1).to(W.dtype)


@triton.jit
def _pack_sym_kernel(
    W, S, Q,
    N, K,
    stride_wn, stride_wk,
    stride_sn, stride_sg,
    stride_qn, stride_qk,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # шкалы уже посчитаны отдельно от упаковки; здесь только округление, сдвиг +8 и упаковка
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    w = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk, mask=mask_n[:, None], other=0.0)
    s = tl.load(S + offs_n[:, None] * stride_sn + (offs_k[None, :] // GROUP) * stride_sg,
                mask=mask_n[:, None], other=1.0)
    q = tl.floor(tl.div_rn(w.to(tl.float32), s.to(tl.float32)) + 0.5)
    u = (tl.minimum(tl.maximum(q, -8.0), 7.0) + 8.0).to(tl.int32)
    u = tl.reshape(u, (BLOCK_N, BLOCK_K // 8, 8))
    packed = tl.sum(u << (tl.arange(0, 8) * 4)[None, None, :], axis=2)
    offs_p = tl.program_id(1) * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
    tl.store(Q + offs_n[:, None] * stride_qn + offs_p[None, :] * stride_qk, packed, mask=mask_n[:, None])


def pack_sym(W: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Triton: W [N, K] + шкалы [N, K/G] -> qweight [N, K/8] int32 с u = q + 8."""
    N, K = W.shape
    G = K // scales.shape[1]
    q = torch.empty((N, K // 8), dtype=torch.int32, device=W.device)
    BLOCK_N, BLOCK_K = 32, min(128, G & -G, K & -K)
    grid = (triton.cdiv(N, BLOCK_N), K // BLOCK_K)
    _pack_sym_kernel[grid](W, scales, q, N, K, W.stride(0), W.stride(1), scales.stride(0), scales.stride(1),
                           q.stride(0), q.stride(1), GROUP=G, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    return q


def pack_sym_ref(W: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Эталон pack_sym на torch (побитовое совпадение)."""
    N, K = W.shape
    G = K // scales.shape[1]
    w = W.float().reshape(N, K // G, G)
    u = (_sym_quant(w, scales.float()[..., None]) + 8).to(torch.int64).reshape(N, K // 8, 8)
    packed = (u << (torch.arange(8, device=W.device) * 4)).sum(-1)
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def quantize_int4_sym(W: torch.Tensor, group_size: int = -1, mse: bool = False):
    """-> (qweight [N, K/8] int32 с u = q + 8, scales [N, K/G])."""
    scales = sym_scales(W, group_size, mse)
    return pack_sym(W, scales), scales


def dequantize_sym(qweight: torch.Tensor, scales: torch.Tensor, dtype=None) -> torch.Tensor:
    N, K = qweight.shape[0], qweight.shape[1] * 8
    G = K // scales.shape[1]
    u = (qweight[..., None] >> (torch.arange(8, device=qweight.device, dtype=torch.int32) * 4)) & 0xF
    q = (u.reshape(N, K).float() - 8).reshape(N, K // G, G)
    return (q * scales.float()[..., None]).reshape(N, K).to(dtype or scales.dtype)


# --------------------------------------------------------------------------- асимметричная с клиппингом


def _asym_params(w, lo, hi, dtype):
    s = ((hi - lo) / QMAX).to(dtype).float()
    s = torch.where(s == 0, torch.ones_like(s), s)
    z = _round(-lo / s).clamp(0, QMAX)
    return s, z


def asym_mse_params(W: torch.Tensor, group_size: int = 128):
    """scales, zeros [N, K/G] в формате quantize_int4, диапазон [α·min, α·max] с лучшим по MSE α."""
    N, K = W.shape
    G = _group(K, group_size)
    w = W.float().reshape(N, K // G, G)
    lo0 = w.amin(-1, keepdim=True).clamp(max=0)
    hi0 = w.amax(-1, keepdim=True).clamp(min=0)
    best_s = best_z = best_err = None
    for a in ALPHAS:
        s, z = _asym_params(w, a * lo0, a * hi0, W.dtype)
        q = (_round(w / s) + z).clamp(0, QMAX)
        err = ((w - (q - z) * s) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_s, best_z, best_err = s, z, err
        else:
            better = err < best_err
            best_s = torch.where(better, s, best_s)
            best_z = torch.where(better, z, best_z)
            best_err = torch.where(better, err, best_err)
    return best_s.squeeze(-1).to(W.dtype), best_z.squeeze(-1).to(W.dtype)


def quantize_int4_asym_mse(W: torch.Tensor, group_size: int = 128):
    """-> (qweight, scales, zeros) в формате quantize_int4: работает с основным кернелем без изменений."""
    scales, zeros = asym_mse_params(W, group_size)
    N, K = W.shape
    G = K // scales.shape[1]
    w = W.float().reshape(N, K // G, G)
    q = (_round(w / scales.float()[..., None]) + zeros.float()[..., None]).clamp(0, QMAX)
    q = q.to(torch.int64).reshape(N, K // 8, 8)
    packed = (q << (torch.arange(8, device=W.device) * 4)).sum(-1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed, scales, zeros


# --------------------------------------------------------------------------- fake-quant для perplexity


SCHEMES = ("asym", "asym-mse", "sym", "sym-mse")


def quantize_scheme(W: torch.Tensor, scheme: str, group_size: int):
    """-> (qweight, scales, zeros) для int4_matmul; zeros=None — симметричная схема со шкалой на строку."""
    from .quantize import quantize_int4

    G = _group(W.shape[1], group_size)
    if scheme == "asym":
        return quantize_int4(W, group_size)
    if scheme == "asym-mse":
        return quantize_int4_asym_mse(W, group_size)
    if scheme in ("sym", "sym-mse"):
        qw, s = quantize_int4_sym(W, group_size, mse=scheme == "sym-mse")
        if G == W.shape[1]:
            return qw, s, None                       # шкала после цикла по K
        return qw, s, torch.full_like(s, 8)          # симметричная с группой = асимметричная с нулём 8
    raise ValueError(f"неизвестная схема {scheme}, есть {SCHEMES}")


def dequantize_scheme(qweight, scales, zeros, dtype=None):
    from .quantize import dequantize_ref

    if zeros is None:
        return dequantize_sym(qweight, scales, dtype)
    return dequantize_ref(qweight, scales, zeros, dtype)


def fake_quant(W: torch.Tensor, scheme: str, group_size: int) -> torch.Tensor:
    """Квантизация и обратная деквантизация в dtype W (эталон для perplexity без наших GEMM)."""
    return dequantize_scheme(*quantize_scheme(W, scheme, group_size), dtype=W.dtype)
