"""Квантизация весов fp16/bf16 -> int4 (асимметричная, по группам вдоль K) и упаковка в int32.

Формат (W: [N, K], как у nn.Linear.weight):
    qweight: [N, K // 8]  int32  - 8 значений int4 на слово, элемент k лежит в битах 4*(k % 8)
    scales:  [N, K // G]  dtype W
    zeros:   [N, K // G]  dtype W (целые 0..15)
    W ≈ (q - zero) * scale

Диапазон группы расширяется до нуля (min(w, 0), max(w, 0)), поэтому zero всегда в [0, 15]
и ноль представим точно.
"""

import torch
import triton
import triton.language as tl

QMAX = 15
PACK = 8  # int4 значений в одном int32


def _resolve_group(K: int, group_size: int) -> int:
    G = K if group_size in (-1, None, 0) else group_size
    if K % G != 0:
        raise ValueError(f"K={K} не делится на group_size={G}")
    if G % PACK != 0:
        raise ValueError(f"group_size={G} должен делиться на {PACK}")
    return G


# --------------------------------------------------------------------------- Triton


@triton.jit
def _quantize_kernel(
    W, Q, S, Z,
    N, K,
    stride_wn, stride_wk,
    stride_qn, stride_qk,
    stride_sn, stride_sg,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # program = блок из BLOCK_N строк x одна группа; группа обходится кусками по BLOCK_K
    pid_n = tl.program_id(0)
    g = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_start = g * GROUP

    # проход 1: min/max по группе
    wmin = tl.zeros((BLOCK_N,), dtype=tl.float32)  # = min(..., 0)
    wmax = tl.zeros((BLOCK_N,), dtype=tl.float32)  # = max(..., 0)
    for k0 in range(0, GROUP, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        w = tl.load(
            W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None], other=0.0,
        ).to(tl.float32)
        wmin = tl.minimum(wmin, tl.min(w, axis=1))
        wmax = tl.maximum(wmax, tl.max(w, axis=1))

    # scale округляется до dtype хранения, дальше используется именно округлённый
    scale = tl.div_rn(wmax - wmin, 15.0).to(S.dtype.element_ty)
    scale = tl.where(scale == 0, 1.0, scale).to(tl.float32)
    zero = tl.floor(tl.div_rn(-wmin, scale) + 0.5)
    zero = tl.minimum(tl.maximum(zero, 0.0), 15.0)

    tl.store(S + offs_n * stride_sn + g * stride_sg, scale.to(S.dtype.element_ty), mask=mask_n)
    tl.store(Z + offs_n * stride_sn + g * stride_sg, zero.to(Z.dtype.element_ty), mask=mask_n)

    # проход 2: квантизация и упаковка 8 x int4 -> int32
    shifts = (tl.arange(0, 8) * 4)[None, None, :]
    for k0 in range(0, GROUP, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        w = tl.load(
            W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None], other=0.0,
        ).to(tl.float32)
        q = tl.floor(tl.div_rn(w, scale[:, None]) + 0.5) + zero[:, None]
        q = tl.minimum(tl.maximum(q, 0.0), 15.0).to(tl.int32)
        q = tl.reshape(q, (BLOCK_N, BLOCK_K // 8, 8))
        packed = tl.sum(q << shifts, axis=2)  # биты не пересекаются, сумма == OR

        offs_p = (k_start + k0) // 8 + tl.arange(0, BLOCK_K // 8)
        tl.store(
            Q + offs_n[:, None] * stride_qn + offs_p[None, :] * stride_qk,
            packed, mask=mask_n[:, None],
        )


@triton.jit
def _dequantize_kernel(
    Q, S, Z, W,
    N, K,
    stride_qn, stride_qk,
    stride_sn, stride_sg,
    stride_wn, stride_wk,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

    packed = tl.load(Q + offs_n[:, None] * stride_qn + (offs_k[None, :] // 8) * stride_qk, mask=mask, other=0)
    q = ((packed >> ((offs_k[None, :] % 8) * 4)) & 0xF).to(tl.float32)

    g = offs_k[None, :] // GROUP
    s = tl.load(S + offs_n[:, None] * stride_sn + g * stride_sg, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z + offs_n[:, None] * stride_sn + g * stride_sg, mask=mask, other=0.0).to(tl.float32)

    w = (q - z) * s
    tl.store(W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk, w.to(W.dtype.element_ty), mask=mask)


def _check_weight(W: torch.Tensor):
    if W.dim() != 2:
        raise ValueError(f"ожидается 2D матрица, получено {tuple(W.shape)}")
    if W.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"поддерживаются fp16/bf16, получено {W.dtype}")


def quantize_int4(W: torch.Tensor, group_size: int = 128):
    """W[N, K] fp16/bf16 (CUDA) -> (qweight[N, K//8] int32, scales[N, K//G], zeros[N, K//G]).

    group_size=-1 - одна группа на строку (per-channel).
    """
    _check_weight(W)
    if not W.is_cuda:
        raise ValueError("quantize_int4 работает только на CUDA, для CPU есть quantize_ref")
    N, K = W.shape
    G = _resolve_group(K, group_size)

    qweight = torch.empty((N, K // PACK), dtype=torch.int32, device=W.device)
    scales = torch.empty((N, K // G), dtype=W.dtype, device=W.device)
    zeros = torch.empty_like(scales)

    BLOCK_N = 32
    BLOCK_K = min(G & -G, 256)  # наибольшая степень двойки, делящая G (>= 8)
    grid = (triton.cdiv(N, BLOCK_N), K // G)
    _quantize_kernel[grid](
        W, qweight, scales, zeros,
        N, K,
        W.stride(0), W.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        GROUP=G, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return qweight, scales, zeros


def _infer_shapes(qweight: torch.Tensor, scales: torch.Tensor):
    N, K = qweight.shape[0], qweight.shape[1] * PACK
    if scales.shape[0] != N or K % scales.shape[1] != 0:
        raise ValueError(f"несовместимые формы qweight {tuple(qweight.shape)} и scales {tuple(scales.shape)}")
    return N, K, K // scales.shape[1]


def dequantize_int4(qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, dtype=None):
    """Обратное преобразование в плотную матрицу [N, K] (Triton)."""
    N, K, G = _infer_shapes(qweight, scales)
    dtype = dtype or scales.dtype
    W = torch.empty((N, K), dtype=dtype, device=qweight.device)
    BLOCK_N, BLOCK_K = 32, 128
    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
    _dequantize_kernel[grid](
        qweight, scales, zeros, W,
        N, K,
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        W.stride(0), W.stride(1),
        GROUP=G, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return W


# --------------------------------------------------------------------------- torch-эталон


def quantize_ref(W: torch.Tensor, group_size: int = 128, return_unpacked: bool = False):
    """Эталон на чистом torch; арифметика повторяет кернель, результат должен совпадать побитово."""
    _check_weight(W)
    N, K = W.shape
    G = _resolve_group(K, group_size)

    w = W.float().reshape(N, K // G, G)
    wmin = w.amin(dim=-1).clamp(max=0)
    wmax = w.amax(dim=-1).clamp(min=0)

    scale = ((wmax - wmin) / QMAX).to(W.dtype)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).float()
    zero = torch.floor(-wmin / scale + 0.5).clamp(0, QMAX)

    q = torch.floor(w / scale[..., None] + 0.5) + zero[..., None]
    q = q.clamp(0, QMAX).to(torch.int64).reshape(N, K)

    shifts = torch.arange(PACK, device=W.device, dtype=torch.int64) * 4
    packed = (q.reshape(N, K // PACK, PACK) << shifts).sum(dim=-1)  # [0, 2^32)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)

    out = (packed, scale.to(W.dtype), zero.to(W.dtype))
    if return_unpacked:
        out = out + (q.to(torch.uint8),)
    return out


def unpack_int4(qweight: torch.Tensor) -> torch.Tensor:
    """[N, K//8] int32 -> [N, K] uint8 со значениями 0..15."""
    shifts = torch.arange(PACK, device=qweight.device, dtype=torch.int32) * 4
    q = (qweight[..., None] >> shifts) & 0xF
    return q.reshape(qweight.shape[0], -1).to(torch.uint8)


def dequantize_ref(qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, dtype=None):
    N, K, G = _infer_shapes(qweight, scales)
    q = unpack_int4(qweight).float().reshape(N, K // G, G)
    w = (q - zeros.float()[..., None]) * scales.float()[..., None]
    return w.reshape(N, K).to(dtype or scales.dtype)


# --------------------------------------------------------------------------- память


def _nbytes(*ts) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


def memory_report(W, qweight, scales, zeros, verbose: bool = True) -> dict:
    orig = _nbytes(W)
    qw = _nbytes(qweight)
    meta = _nbytes(scales, zeros)
    rep = {
        "orig_bytes": orig,
        "qweight_bytes": qw,
        "meta_bytes": meta,
        "ratio_weights": orig / qw,
        "ratio_total": orig / (qw + meta),
    }
    if verbose:
        mb = 1 / 2**20
        print(
            f"W {tuple(W.shape)} {W.dtype}: {orig * mb:.2f} MiB -> "
            f"qweight {qw * mb:.2f} MiB + scales/zeros {meta * mb:.2f} MiB | "
            f"сжатие весов x{rep['ratio_weights']:.2f}, с метаданными x{rep['ratio_total']:.2f}"
        )
    return rep
