"""GEMM Y = X @ W^T, где X: [M, K] bf16/fp16, W: [N, K] в int4 (формат quant.quantize).

Распаковка и деквантизация W выполняются в регистрах внутри цикла по K,
плотная W в глобальной памяти не материализуется.
"""

import os

import torch
import triton
import triton.language as tl
import triton.testing
from triton import knobs
from triton.runtime import driver


def _cfg(bm, bn, bk, warps, stages, split_k=1, align=True):
    return triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8, "SPLIT_K": split_k, "ALIGN_HINT": align},
                         num_warps=warps, num_stages=stages)


def _with_unaligned(configs):
    # Подсказка выравнивания ускоряет малые тайлы, но на BK=32 и больших тайлах при K=8192 может замедлять
    # (down_proj M=2048: 1.05 -> 1.32 мс, reports/step3.md), поэтому для них автотюн видит оба варианта.
    kw = lambda c: c.kwargs  # noqa: E731
    return configs + [
        _cfg(kw(c)["BM"], kw(c)["BN"], kw(c)["BK"], c.num_warps, c.num_stages, kw(c)["SPLIT_K"], False)
        for c in configs if kw(c)["BK"] == 32 or kw(c)["BM"] * kw(c)["BN"] >= 128 * 128
    ]


# прямой путь: один CTA проходит весь K и пишет результат в dtype x
_CONFIGS = [
    # малые M (decode / короткий prefill): упор на чтение W
    _cfg(16, 64, 128, 4, 4),
    _cfg(16, 128, 128, 4, 4),
    _cfg(16, 128, 128, 8, 4),
    _cfg(32, 64, 128, 4, 4),
    _cfg(32, 128, 64, 4, 4),
    _cfg(32, 128, 128, 8, 3),
    # средние / большие M
    _cfg(64, 64, 64, 4, 4),
    _cfg(64, 128, 64, 4, 4),
    _cfg(64, 128, 128, 8, 3),
    _cfg(64, 256, 64, 8, 3),
    _cfg(128, 64, 64, 4, 4),
    _cfg(128, 128, 32, 4, 4),
    _cfg(128, 128, 64, 8, 3),
    _cfg(128, 128, 64, 4, 4),
    _cfg(128, 256, 32, 8, 3),
    _cfg(128, 256, 64, 8, 3),
    _cfg(256, 128, 32, 8, 3),
    _cfg(256, 128, 64, 8, 3),
]
_CONFIGS = _with_unaligned(_CONFIGS)

# split-K: K делится между SPLIT_K программами, частичные суммы складываются атомарно в fp32.
# При малых M прямой путь даёт десятки CTA на 70 SM и упирается в латентность каждой итерации.
_SPLITK_CONFIGS = [
    _cfg(bm, bn, bk, w, 4, sk)
    for bm, bn, bk, w in [(16, 64, 128, 4), (16, 128, 128, 4), (32, 64, 128, 4), (32, 128, 64, 4),
                          (64, 64, 64, 4), (64, 128, 64, 4), (128, 128, 32, 4), (128, 128, 64, 8)]
    for sk in (2, 4, 8, 16)
]
_SPLITK_CONFIGS = _with_unaligned(_SPLITK_CONFIGS)


def _prune_configs(configs, named_args, **kwargs):
    # при split-K каждый кусок K должен содержать целое число тайлов
    K = named_args.get("K")
    return [c for c in configs if c.kwargs["SPLIT_K"] == 1 or K % (c.kwargs["BK"] * c.kwargs["SPLIT_K"]) == 0]


@triton.jit
def _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k0, stride_sn, stride_sg, NUM_G, GROUP: tl.constexpr):
    # s и b = -z*s в форме [BN, BK//8]: группа элемента k0 + 8j + i зависит только от j (GROUP кратно 8).
    # Индекс ограничен NUM_G - 1, чтобы prefetch за концом K не выходил за массив.
    g = tl.minimum((k0 + 8 * offs_kp) // GROUP, NUM_G - 1)
    off = offs_n[:, None] * stride_sn + g[None, :] * stride_sg
    s = tl.load(S + off, mask=mask_n[:, None], other=0.0).to(tl.float32)
    z = tl.load(Z + off, mask=mask_n[:, None], other=0.0).to(tl.float32)
    return s, -z * s


@triton.jit
def _dequant_nibble(p, s, b, i: tl.constexpr, dtype: tl.constexpr):
    # ниббл i каждого слова: элементы k = 8j + i, (q - z)*s одной FMA
    return ((((p >> (4 * i)) & 0xF).to(tl.float32)) * s + b).to(dtype)


@triton.jit
def _nibble_sym(p, i: tl.constexpr, dtype: tl.constexpr):
    # симметричная схема со шкалой на строку: u - 8 ∈ [-8, 7] точно представимо в bf16, шкала - после цикла
    return (((p >> (4 * i)) & 0xF) - 8).to(dtype)


@triton.jit
def _int4_matmul_kernel_jit(
    X, Qw, S, Z, Y,
    M, N, K, M_BUCKET,
    stride_xm, stride_xk,
    stride_qn, stride_qk,
    stride_sn, stride_sg,
    stride_ym, stride_yn,
    GROUP: tl.constexpr,
    ROW_SCALE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ALIGN_HINT: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    # сгруппированный порядок тайлов для переиспользования L2
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_kp = tl.arange(0, BK // 8)
    mask_m = offs_m < M
    mask_n = offs_n < N
    KP = K // 8
    NUM_G = K // GROUP

    # split-K: программа pid_k обрабатывает [k_lo, k_lo + K_SPLIT)
    K_SPLIT = K // SPLIT_K
    k_lo = tl.program_id(1) * K_SPLIT
    if ALIGN_HINT:
        # кратность BK гарантирует _prune_configs (или k_lo == 0); без подсказки компилятор знает только
        # K % 16 == 0, и qweight читается 8-байтными загрузками вместо 16-байтных
        k_lo = tl.multiple_of(k_lo, BK)

    x_ptrs = X + offs_m[:, None] * stride_xm + (k_lo + offs_k)[None, :] * stride_xk
    q_ptrs = Qw + offs_n[:, None] * stride_qn + (k_lo // 8 + offs_kp)[None, :] * stride_qk

    if not ROW_SCALE:
        s, b = _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k_lo, stride_sn, stride_sg, NUM_G, GROUP)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_lo + K_SPLIT, BK):
        # 1. тайл X [BM, BK] и 2. упакованный тайл W [BN, BK // 8]
        if EVEN_K:
            x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            p = tl.load(q_ptrs, mask=mask_n[:, None], other=0)
        else:
            x = tl.load(x_ptrs, mask=mask_m[:, None] & ((k0 + offs_k)[None, :] < K), other=0.0)
            p = tl.load(q_ptrs, mask=mask_n[:, None] & ((k0 // 8 + offs_kp)[None, :] < KP), other=0)
        # 3-4. распаковка и деквантизация по нибблам: 8 тензоров [BN, BK//8], всё в регистрах потока
        dt = x.dtype
        if ROW_SCALE:
            w0 = _nibble_sym(p, 0, dt)
            w1 = _nibble_sym(p, 1, dt)
            w2 = _nibble_sym(p, 2, dt)
            w3 = _nibble_sym(p, 3, dt)
            w4 = _nibble_sym(p, 4, dt)
            w5 = _nibble_sym(p, 5, dt)
            w6 = _nibble_sym(p, 6, dt)
            w7 = _nibble_sym(p, 7, dt)
        else:
            # scales/zeros следующего тайла грузятся заранее: иначе каждая итерация ждёт их латентность
            s_next, b_next = _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k0 + BK, stride_sn, stride_sg,
                                              NUM_G, GROUP)
            w0 = _dequant_nibble(p, s, b, 0, dt)
            w1 = _dequant_nibble(p, s, b, 1, dt)
            w2 = _dequant_nibble(p, s, b, 2, dt)
            w3 = _dequant_nibble(p, s, b, 3, dt)
            w4 = _dequant_nibble(p, s, b, 4, dt)
            w5 = _dequant_nibble(p, s, b, 5, dt)
            w6 = _dequant_nibble(p, s, b, 6, dt)
            w7 = _dequant_nibble(p, s, b, 7, dt)
        # tl.join добавляет младшую ось без перемещения данных между потоками; пары (i, i+4), затем
        # (0,2)/(1,3) и (lo, hi) дают индексы (l, h, g) -> ниббл 4l + 2h + g, т.е. reshape ниже
        # раскладывает элементы в порядке k = 8j + i
        w = tl.join(tl.join(tl.join(w0, w4), tl.join(w2, w6)),
                    tl.join(tl.join(w1, w5), tl.join(w3, w7)))
        w = tl.reshape(w, (BN, BK))

        # 5. tl.dot в fp32-аккумулятор
        acc = tl.dot(x, tl.trans(w), acc)

        if not ROW_SCALE:
            s, b = s_next, b_next
        x_ptrs += BK * stride_xk
        q_ptrs += (BK // 8) * stride_qk

    if ROW_SCALE:
        # шкала строки вынесена из суммы по K: одно умножение на элемент выхода
        acc = acc * tl.load(S + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    y_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=y_mask)
    else:
        tl.atomic_add(y_ptrs, acc, mask=y_mask, sem="relaxed")  # Y - fp32-буфер, обнулённый заранее


# --------------------------------------------------------------------------- GEMV для малых M
#
# При M <= 16 tl.dot дополняет M до 16, а W проходит через shared memory в раскладку mma.
# Здесь вместо этого каждый ниббл деквантизуется в регистрах и сразу сворачивается с X через tl.sum.

GEMV_MAX_M = 16


def _gcfg(bn, bkp, warps, split_k=1, prefetch=True):
    return triton.Config({"BN": bn, "BKP": bkp, "SPLIT_K": split_k, "PREFETCH": prefetch},
                         num_warps=warps, num_stages=3)


# prefetch scales/zeros помогает не на всех формах (замер в reports/step3.md), поэтому он тоже в автотюне
_GEMV_CONFIGS = [
    _gcfg(bn, bkp, w, 1, pf)
    for bn, bkp, w in [(4, 64, 2), (8, 64, 2), (8, 64, 4), (8, 128, 2), (8, 128, 4),
                       (16, 32, 4), (16, 64, 4), (16, 128, 4), (32, 32, 4), (32, 64, 8)]
    for pf in (True, False)
]
_GEMV_SPLITK_CONFIGS = [
    _gcfg(bn, bkp, w, sk)
    for bn, bkp, w in [(8, 32, 2), (8, 64, 4), (16, 32, 4), (16, 64, 4), (32, 32, 4)]
    for sk in (2, 4, 8)
]


def _prune_gemv(configs, named_args, **kwargs):
    # тайл по K = 8*BKP; K (или его кусок при split-K) должен делиться на тайл - масок по K нет
    K = named_args.get("K")
    return [c for c in configs if K % (8 * c.kwargs["BKP"] * c.kwargs["SPLIT_K"]) == 0]


@triton.jit
def _split8(v):
    # [..., BKP, 2, 2, 2] -> 8 тензоров [..., BKP]: x_i[..., j] = элемент k = 8j + i (обратно к join-дереву выше)
    a, b = tl.split(v)       # i % 2
    a0, a1 = tl.split(a)     # (i // 2) % 2
    b0, b1 = tl.split(b)
    x0, x4 = tl.split(a0)    # i // 4
    x2, x6 = tl.split(a1)
    x1, x5 = tl.split(b0)
    x3, x7 = tl.split(b1)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def _gemv_kernel_jit(
    X, Qw, S, Z, Y,
    M, N, K, M_BUCKET,
    stride_xm, stride_xk,
    stride_qn, stride_qk,
    stride_sn, stride_sg,
    stride_ym, stride_yn,
    GROUP: tl.constexpr,
    ROW_SCALE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BKP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_kp = tl.arange(0, BKP)
    offs_k8 = tl.arange(0, 8 * BKP)
    mask_n = offs_n < N
    NUM_G = K // GROUP
    K_SPLIT = K // SPLIT_K
    # без подсказки компилятор знает только K % 16 == 0, k0 // 8 выходит кратным 2, и qweight читается
    # 8-байтными загрузками вместо 16-байтных; кратность 8*BKP гарантирует _prune_gemv
    K_SPLIT = tl.multiple_of(K_SPLIT, 8 * BKP)
    if SPLIT_K == 1:
        k_lo = 0
    else:
        k_lo = tl.multiple_of(tl.program_id(1) * K_SPLIT, 8 * BKP)

    # адреса считаются от скалярного k0 на каждой итерации: с указателями, переносимыми через `+=`,
    # кернель был на 20-50% медленнее (замер в reports/step3.md)
    q_base = Qw + offs_n[:, None] * stride_qn + offs_kp[None, :] * stride_qk
    offs_m = tl.arange(0, BM)
    mask_m = offs_m < M
    if BM == 1:
        acc = tl.zeros((BN,), dtype=tl.float32)
        x_base = X + offs_k8 * stride_xk
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        x_base = X + offs_m[:, None] * stride_xm + offs_k8[None, :] * stride_xk

    if not ROW_SCALE:
        s, b = _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k_lo, stride_sn, stride_sg, NUM_G, GROUP)
    for k0 in range(k_lo, k_lo + K_SPLIT, 8 * BKP):
        p = tl.load(q_base + (k0 // 8) * stride_qk, mask=mask_n[:, None], other=0)   # [BN, BKP] int32
        if not ROW_SCALE:
            if PREFETCH:
                s_next, b_next = _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k0 + 8 * BKP,
                                                  stride_sn, stride_sg, NUM_G, GROUP)
            else:
                s, b = _load_scale_bias(S, Z, offs_n, mask_n, offs_kp, k0, stride_sn, stride_sg, NUM_G, GROUP)
        # X одним непрерывным вектором, затем разбор по нибблам через tl.split (дешевле 8 загрузок с шагом 8)
        if BM == 1:
            xs = _split8(tl.reshape(tl.load(x_base + k0 * stride_xk).to(tl.float32), (BKP, 2, 2, 2)))
        else:
            xv = tl.load(x_base + k0 * stride_xk, mask=mask_m[:, None], other=0.0).to(tl.float32)
            xs = _split8(tl.reshape(xv, (BM, BKP, 2, 2, 2)))
        for i in tl.static_range(8):
            if ROW_SCALE:
                w = (((p >> (4 * i)) & 0xF) - 8).to(tl.float32)                 # u - 8, шкала после цикла
            else:
                w = ((p >> (4 * i)) & 0xF).to(tl.float32) * s + b              # (q - z)*s, [BN, BKP]
            if BM == 1:
                acc += tl.sum(w * xs[i][None, :], axis=1)
            else:
                acc += tl.sum(xs[i][:, None, :] * w[None, :, :], axis=2)
        if not ROW_SCALE:
            if PREFETCH:
                s, b = s_next, b_next

    if ROW_SCALE:
        srow = tl.load(S + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
        if BM == 1:
            acc = acc * srow
        else:
            acc = acc * srow[None, :]
    if BM == 1:
        y_ptrs = Y + offs_n * stride_yn
        y_mask = mask_n
    else:
        y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        y_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=y_mask)
    else:
        tl.atomic_add(y_ptrs, acc, mask=y_mask, sem="relaxed")


# --------------------------------------------------------------------------- автотюн и выбор пути

_heur = triton.heuristics({"EVEN_K": lambda a: a["K"] % a["BK"] == 0})(_int4_matmul_kernel_jit)
_gemv_heur = triton.heuristics({"BM": lambda a: a["M_BUCKET"]})(_gemv_kernel_jit)
# GROUP в ключе обязателен: иначе при нескольких группах в одном процессе берётся конфиг, подобранный под первую
_KEY = ["M_BUCKET", "N", "K", "GROUP", "ROW_SCALE"]
_int4_matmul_kernel = triton.autotune(
    configs=_CONFIGS, key=_KEY, prune_configs_by={"early_config_prune": _prune_configs},
)(_heur)
_int4_matmul_splitk_kernel = triton.autotune(
    configs=_SPLITK_CONFIGS, key=_KEY, prune_configs_by={"early_config_prune": _prune_configs},
    reset_to_zero=["Y"],
)(_heur)
_gemv_kernel = triton.autotune(
    configs=_GEMV_CONFIGS, key=_KEY, prune_configs_by={"early_config_prune": _prune_gemv},
)(_gemv_heur)
_gemv_splitk_kernel = triton.autotune(
    configs=_GEMV_SPLITK_CONFIGS, key=_KEY, prune_configs_by={"early_config_prune": _prune_gemv},
    reset_to_zero=["Y"],
)(_gemv_heur)

# путь -> (кернель, пишет ли в fp32-буфер, grid, список конфигов для проверки применимости, prune)
_PATHS = {
    "direct": (_int4_matmul_kernel, False,
               lambda M, N: lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]),),
               _CONFIGS, _prune_configs),
    "splitk": (_int4_matmul_splitk_kernel, True,
               lambda M, N: lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]), m["SPLIT_K"]),
               _SPLITK_CONFIGS, _prune_configs),
    "gemv": (_gemv_kernel, False,
             lambda M, N: lambda m: (triton.cdiv(N, m["BN"]), 1),
             _GEMV_CONFIGS, _prune_gemv),
    "gemv_splitk": (_gemv_splitk_kernel, True,
                    lambda M, N: lambda m: (triton.cdiv(N, m["BN"]), m["SPLIT_K"]),
                    _GEMV_SPLITK_CONFIGS, _prune_gemv),
}

# (M_BUCKET, N, K, GROUP, dtype, ROW_SCALE) -> имя пути, выбирается замером при первом вызове
_PATH_CACHE: dict = {}
_LAST_LAUNCH: dict = {}


def last_launch_info() -> str:
    """Путь и конфиг последнего запуска int4_matmul (для логов бенчмарка)."""
    if not _LAST_LAUNCH:
        return ""
    c = _LAST_LAUNCH["config"]
    kw = " ".join(f"{k}{v}" for k, v in c.kwargs.items() if k in ("BM", "BN", "BK", "BKP", "SPLIT_K") and
                  not (k == "SPLIT_K" and v == 1))
    return f"{_LAST_LAUNCH['path']}: {kw.replace('SPLIT_K', 'SK')} w{c.num_warps} s{c.num_stages}"


def check_int4_weights(qweight: torch.Tensor, scales: torch.Tensor, zeros) -> int:
    """Проверяет формат весов и возвращает group size.

    zeros=None — симметричная схема со шкалой на строку (u = q + 8, scales [N, 1]).
    """
    if qweight.dtype != torch.int32:
        raise TypeError(f"qweight должен быть int32, получено {qweight.dtype}")
    if not (qweight.is_cuda and scales.is_cuda and (zeros is None or zeros.is_cuda)):
        raise ValueError("все тензоры должны быть на CUDA")
    N, K = qweight.shape[0], qweight.shape[1] * 8
    if zeros is None:
        if tuple(scales.shape) != (N, 1):
            raise ValueError(f"при zeros=None нужны scales [N, 1], получено {tuple(scales.shape)}")
        return K
    if scales.shape != zeros.shape or scales.shape[0] != N or K % scales.shape[1]:
        raise ValueError(f"неверные формы scales {tuple(scales.shape)} / zeros {tuple(zeros.shape)}")
    group = K // scales.shape[1]
    if group % 8:
        raise ValueError(f"group_size={group} должен делиться на 8")
    return group


def int4_matmul(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, zeros=None,
                check: bool = True) -> torch.Tensor:
    """x[..., K] @ W^T -> [..., N]; W задана как (qweight[N, K//8] int32, scales/zeros[N, K//G]).

    zeros=None — симметричная схема со шкалой на строку: u = q + 8, scales [N, 1], шкала после цикла по K.
    check=False пропускает проверки (QuantLinear проверяет веса один раз при создании, а вход - сам).
    """
    N, K = qweight.shape[0], qweight.shape[1] * 8
    if not check:
        return _matmul(x, qweight, scales, zeros, N, K, K // scales.shape[1])
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x должен быть fp16/bf16, получено {x.dtype}")
    if not x.is_cuda:
        raise ValueError("все тензоры должны быть на CUDA")
    if x.shape[-1] != K:
        raise ValueError(f"x.shape[-1]={x.shape[-1]} != K={K}")
    return _matmul(x, qweight, scales, zeros, N, K, check_int4_weights(qweight, scales, zeros))


def _matmul(x, qweight, scales, zeros, N, K, group):
    lead = x.shape[:-1]
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    if M == 0:
        return x.new_empty((*lead, N))

    m_bucket = triton.next_power_of_2(M)
    key = (m_bucket, N, K, group, x.dtype, zeros is None)
    path = _PATH_CACHE.get(key)
    if path is None:
        path = _select_path(x2, qweight, scales, zeros, group, m_bucket)
        _PATH_CACHE[key] = path
    y = _launch(path, x2, qweight, scales, zeros, group, m_bucket)
    return y.reshape(*lead, N)


# Быстрый запуск. Через Autotuner -> Heuristics -> JITFunction один вызов стоит ~25-35 мкс CPU, а у модели
# 112 линейных слоёв на токен; при decode это делало int4 медленнее bf16 по wall-clock (reports/step4.md).
# После первого обычного запуска запоминаем скомпилированный кернель и дальше вызываем его напрямую (~3 мкс).
# Ключ включает всё, на что Triton специализирует кернель: значения int == 1 и кратность 16, выравнивание
# указателей по 16 байт; при несовпадении идёт обычный запуск. INT4_FAST_LAUNCH=0 выключает быстрый путь.
FAST_LAUNCH = os.environ.get("INT4_FAST_LAUNCH", "1") != "0"
_FAST: dict = {}
_N_RUNTIME_ARGS = 17  # X, Qw, S, Z, Y, M, N, K, M_BUCKET и 8 шагов; дальше в сигнатуре только constexpr


def _launch(path, x2, qweight, scales, zeros, group, m_bucket):
    M, K = x2.shape
    N = qweight.shape[0]
    kernel, fp32_out, grid_fn, _, _ = _PATHS[path]
    row_scale = zeros is None
    if row_scale:
        zeros = scales  # указатель Z в этом режиме не читается
    if fp32_out:
        y = torch.zeros((M, N), dtype=torch.float32, device=x2.device)
    else:
        y = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
    args = (x2, qweight, scales, zeros, y, M, N, K, m_bucket,
            x2.stride(0), x2.stride(1), qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1), y.stride(0), y.stride(1))

    fkey = None
    if FAST_LAUNCH:
        # шаги весов и выхода - константы слоя, их значения задают специализацию однозначно;
        # y только что выделен torch и выровнен
        fkey = (path, row_scale, group, x2.dtype, scales.dtype, N, K, m_bucket, M == 1, M % 16 == 0,
                x2.stride(0), x2.stride(1), qweight.stride(0), scales.stride(0), zeros.stride(0),
                x2.data_ptr() % 16 == 0, qweight.data_ptr() % 16 == 0,
                scales.data_ptr() % 16 == 0, zeros.data_ptr() % 16 == 0)
        fast = _FAST.get(fkey)
        if fast is not None:
            ck, cfg, consts = fast
            meta = cfg.kwargs
            _LAST_LAUNCH.update(path=path, config=cfg)
            grid = grid_fn(M, N)(meta)
            stream = driver.active.get_current_stream(x2.get_device())
            enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
            full = (*args, *consts)
            lm = ck.launch_metadata(grid, stream, *full) if enter is not None else None
            ck.run(grid[0], grid[1] if len(grid) > 1 else 1, 1, stream, ck.function, ck.packed_metadata, lm,
                   enter, leave, *full)
            return y.to(x2.dtype) if fp32_out else y

    ck = kernel[grid_fn(M, N)](*args, GROUP=group, ROW_SCALE=row_scale)
    cfg = kernel.best_config
    _LAST_LAUNCH.update(path=path, config=cfg)
    if fkey is not None:
        # значения всех constexpr в порядке сигнатуры: GROUP, параметры конфига, значения heuristics
        heur, jit = kernel.fn, kernel.fn.fn
        names = jit.arg_names
        named = dict(zip(names, args), GROUP=group, ROW_SCALE=row_scale, **cfg.kwargs)
        named.update({k: f(named) for k, f in heur.values.items()})
        _FAST[fkey] = (ck, cfg, tuple(named[n] for n in names[_N_RUNTIME_ARGS:]))
    return y.to(x2.dtype) if fp32_out else y


def available_paths(M: int, K: int) -> list:
    """Пути, применимые к данному M и K (есть хотя бы один подходящий конфиг)."""
    out = []
    for name, (_, _, _, configs, prune) in _PATHS.items():
        if name.startswith("gemv") and M > GEMV_MAX_M:
            continue
        if prune(configs, {"K": K}):
            out.append(name)
    return out


def _select_path(x2, qweight, scales, zeros, group, m_bucket):
    """Сравнивает лучшие конфиги всех применимых путей целиком (вместе с обнулением и приведением типа)."""
    M, K = x2.shape
    times = {}
    for path in available_paths(M, K):
        fn = lambda p=path: _launch(p, x2, qweight, scales, zeros, group, m_bucket)  # noqa: E731
        fn()  # автотюн этого пути
        # медиана и длинный замер: пути отличаются на 1-3 мкс при разрешении таймера ~1 мкс,
        # по среднему из 50 мс выбор оказывался неустойчивым между запусками
        times[path] = triton.testing.do_bench(fn, warmup=25, rep=200, return_mode="median")
    return min(times, key=times.get)
