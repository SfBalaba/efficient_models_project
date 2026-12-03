import os
import sys

import pytest
import triton
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant.matmul_int4 import int4_matmul  # noqa: E402
from quant.quantize import (  # noqa: E402
    dequantize_int4,
    dequantize_ref,
    memory_report,
    quantize_int4,
    quantize_ref,
    unpack_int4,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна CUDA")

DEV = "cuda"
# формы nn.Linear.weight [N, K] в Llama-3.2-1B: q/o, k/v, gate/up, down
LLAMA_SHAPES = [(2048, 2048), (512, 2048), (8192, 2048), (2048, 8192)]
# неровные N проверяют маски по строкам
ODD_SHAPES = [(100, 256), (1, 64), (33, 384)]
DTYPES = [torch.float16, torch.bfloat16]
EPS = {torch.float16: 2**-10, torch.bfloat16: 2**-7}


def _weight(N, K, dtype, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(N, K, device=DEV, generator=g) * 0.02).to(dtype)


# --------------------------------------------------------------------------- квантизация


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", [32, 64, 128, -1])
@pytest.mark.parametrize("shape", LLAMA_SHAPES + ODD_SHAPES)
def test_quantize_matches_ref(shape, group_size, dtype):
    W = _weight(*shape, dtype)
    if group_size != -1 and shape[1] % group_size:
        pytest.skip("K не делится на group_size")
    qw, s, z = quantize_int4(W, group_size)
    qw_r, s_r, z_r = quantize_ref(W, group_size)

    G = shape[1] if group_size == -1 else group_size
    assert qw.shape == (shape[0], shape[1] // 8) and qw.dtype == torch.int32
    assert s.shape == z.shape == (shape[0], shape[1] // G) and s.dtype == dtype
    assert torch.equal(s, s_r)
    assert torch.equal(z, z_r)
    assert torch.equal(qw, qw_r)


@pytest.mark.parametrize("dtype", DTYPES)
def test_packing_layout(dtype):
    W = _weight(64, 256, dtype)
    qw, _, _ = quantize_int4(W, 64)
    *_, q_ref = quantize_ref(W, 64, return_unpacked=True)
    q = unpack_int4(qw)
    assert int(q.max()) <= 15
    assert torch.equal(q, q_ref)
    # элемент k лежит в битах 4*(k % 8) слова k // 8
    k = 13
    assert torch.equal((qw[:, k // 8] >> (4 * (k % 8))) & 0xF, q_ref[:, k].int())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", [32, 128, -1])
@pytest.mark.parametrize("shape", [(2048, 2048), (100, 256)])
def test_dequant_error_bound(shape, group_size, dtype):
    W = _weight(*shape, dtype, seed=1)
    qw, s, z = quantize_int4(W, group_size)
    W_hat = dequantize_ref(qw, s, z, dtype=torch.float32)

    N, K = shape
    G = K if group_size == -1 else group_size
    err = (W.float() - W_hat).abs().reshape(N, K // G, G)
    # шаг округления <= s/2, плюс сдвиг сетки из-за округления scale до dtype
    bound = s.float()[..., None] * (0.5 + 16 * EPS[dtype]) + 1e-6
    assert bool((err <= bound).all()), f"max excess {(err - bound).max().item()}"

    rel = (W.float() - W_hat).norm() / W.float().norm()
    print(f"\n{shape} g={G} {dtype}: rel={rel:.4f} mse={err.pow(2).mean():.3e} max={err.max():.3e}")
    assert rel < (0.12 if G <= 128 else 0.3)


def test_error_decreases_with_group_size():
    W = _weight(1024, 2048, torch.bfloat16, seed=2)
    errs = []
    for g in (-1, 128, 64, 32):
        W_hat = dequantize_ref(*quantize_int4(W, g), dtype=torch.float32)
        errs.append((W.float() - W_hat).pow(2).mean().item())
    assert errs == sorted(errs, reverse=True), errs


def test_special_values():
    W = torch.zeros(64, 256, device=DEV, dtype=torch.float16)
    W[1] = 0.5            # все значения в группе одинаковые и положительные
    W[2] = -0.25          # одинаковые отрицательные
    W[3, ::2] = 1e-3      # разреженная группа
    qw, s, z = quantize_int4(W, 128)
    assert torch.isfinite(s).all() and (s > 0).all()
    W_hat = dequantize_ref(qw, s, z)
    assert torch.equal(W_hat[0], W[0])  # нулевая строка восстанавливается точно
    torch.testing.assert_close(W_hat.float(), W.float(), atol=1e-4, rtol=0.02)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", [32, 128, -1])
@pytest.mark.parametrize("shape", [(2048, 8192), (100, 256)])
def test_dequant_triton_matches_ref(shape, group_size, dtype):
    W = _weight(*shape, dtype)
    qw, s, z = quantize_int4(W, group_size)
    assert torch.equal(dequantize_int4(qw, s, z), dequantize_ref(qw, s, z))


def test_non_contiguous_input():
    W = _weight(512, 2048, torch.bfloat16)
    Wt = W.t().contiguous().t()  # те же значения, другие strides
    for a, b in zip(quantize_int4(Wt, 128), quantize_int4(W, 128)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("shape", LLAMA_SHAPES)
def test_memory_compression(shape):
    W = _weight(*shape, torch.bfloat16)
    rep = memory_report(W, *quantize_int4(W, 128))
    assert rep["ratio_weights"] == pytest.approx(4.0)
    assert rep["ratio_total"] == pytest.approx(256 / 68)  # 3.76x: группа 128 -> 64 B + 2+2 B


def test_bad_inputs():
    with pytest.raises(ValueError):
        quantize_int4(_weight(16, 100, torch.float16), 128)
    with pytest.raises(TypeError):
        quantize_int4(torch.randn(16, 128, device=DEV), 128)


# --------------------------------------------------------------------------- GEMM


def _gemm_case(M, N, K, group_size, dtype, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed + M)
    x = torch.randn(M, K, device=DEV, generator=g).to(dtype)
    qw, s, z = quantize_int4(_weight(N, K, dtype, seed), group_size)
    return x, qw, s, z


def _check_gemm(y, x, qw, s, z):
    W_hat = dequantize_ref(qw, s, z)  # ровно те значения, что кернель подаёт в tl.dot
    ref = x.float() @ W_hat.float().T
    assert y.dtype == x.dtype and y.shape == ref.shape
    torch.testing.assert_close(y.float(), ref, atol=1e-2, rtol=1e-2)
    rel = (y.float() - ref).norm() / ref.norm()
    assert rel < 5e-3, rel


@pytest.mark.parametrize("M", [1, 7, 128, 512, 2048])
@pytest.mark.parametrize("shape", LLAMA_SHAPES)
def test_int4_matmul_llama(shape, M):
    x, qw, s, z = _gemm_case(M, *shape, 128, torch.bfloat16)
    _check_gemm(int4_matmul(x, qw, s, z), x, qw, s, z)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", [32, 64, -1])
@pytest.mark.parametrize("M", [3, 200])
def test_int4_matmul_group_sizes(M, group_size, dtype):
    x, qw, s, z = _gemm_case(M, 2048, 2048, group_size, dtype)
    _check_gemm(int4_matmul(x, qw, s, z), x, qw, s, z)


@pytest.mark.parametrize("M,N,K,group_size", [
    (5, 100, 384, 128),   # неровный N
    (33, 77, 96, 32),     # K меньше BK, частичные группы в тайле
    (17, 300, 256, -1),   # per-channel с маленьким K
    (130, 129, 640, 128),
])
def test_int4_matmul_odd_shapes(M, N, K, group_size):
    x, qw, s, z = _gemm_case(M, N, K, group_size, torch.bfloat16)
    _check_gemm(int4_matmul(x, qw, s, z), x, qw, s, z)


def test_int4_matmul_vs_bf16_linear():
    # относительно исходной bf16-матрицы разница определяется только ошибкой квантизации
    M, N, K = 128, 2048, 2048
    x = torch.randn(M, K, device=DEV).to(torch.bfloat16)
    W = _weight(N, K, torch.bfloat16)
    y = int4_matmul(x, *quantize_int4(W, 128))
    ref = torch.nn.functional.linear(x, W).float()
    rel = (y.float() - ref).norm() / ref.norm()
    assert rel < 0.12, rel


def test_int4_matmul_3d_and_strided():
    x, qw, s, z = _gemm_case(96, 512, 2048, 128, torch.bfloat16)
    x3 = x.reshape(2, 48, 2048)
    y3 = int4_matmul(x3, qw, s, z)
    assert y3.shape == (2, 48, 512)
    y2 = int4_matmul(x, qw, s, z)
    # не побитово: в split-K пути порядок атомарного сложения частичных сумм недетерминирован
    torch.testing.assert_close(y3.reshape(96, 512), y2, atol=1e-2, rtol=1e-2)
    _check_gemm(y3.reshape(96, 512), x, qw, s, z)

    xt = x.t().contiguous().t()  # column-major view
    torch.testing.assert_close(int4_matmul(xt, qw, s, z), y2, atol=1e-2, rtol=1e-2)


def test_int4_matmul_bad_inputs():
    x, qw, s, z = _gemm_case(4, 64, 256, 128, torch.bfloat16)
    with pytest.raises(ValueError):
        int4_matmul(x[:, :128], qw, s, z)
    with pytest.raises(TypeError):
        int4_matmul(x.float(), qw, s, z)


@pytest.mark.parametrize("path", ["direct", "splitk"])
@pytest.mark.parametrize("M", [1, 16, 128])
def test_int4_matmul_both_paths(path, M):
    # каждый путь проверяется независимо от того, какой выбрал замер
    from quant.matmul_int4 import _launch
    x, qw, s, z = _gemm_case(M, 2048, 8192, 128, torch.bfloat16)
    y = _launch(path, x, qw, s, z, 128, triton.next_power_of_2(M))
    _check_gemm(y, x, qw, s, z)


@pytest.mark.parametrize("path", ["gemv", "gemv_splitk"])
@pytest.mark.parametrize("M,N,K,group_size", [
    (1, 2048, 2048, 128), (1, 2048, 8192, 128), (1, 100, 512, 32),   # неровный N
    (3, 77, 1024, 64), (7, 512, 2048, -1), (16, 129, 2048, 128),
])
def test_int4_matmul_gemv_paths(path, M, N, K, group_size):
    from quant.matmul_int4 import _launch, available_paths
    assert path in available_paths(M, K)
    x, qw, s, z = _gemm_case(M, N, K, group_size, torch.bfloat16)
    G = K // s.shape[1]
    y = _launch(path, x, qw, s, z, G, triton.next_power_of_2(M))
    _check_gemm(y, x, qw, s, z)


def test_gemv_not_offered_for_large_m():
    from quant.matmul_int4 import GEMV_MAX_M, available_paths
    assert not any(p.startswith("gemv") for p in available_paths(GEMV_MAX_M + 1, 2048))
    assert available_paths(5, 96) == ["direct"]  # K не делится на тайлы GEMV/split-K


# --------------------------------------------------------------------------- QuantLinear / модель


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(2, 37, 2048), (1, 1, 2048), (5, 2048)])
def test_quant_linear_matches_dequant(shape, bias):
    from quant import QuantLinear
    lin = torch.nn.Linear(2048, 512, bias=bias, device=DEV, dtype=torch.bfloat16)
    q = QuantLinear.from_linear(lin, 128)
    x = torch.randn(*shape, device=DEV).to(torch.bfloat16)
    y = q(x)
    assert y.shape == (*shape[:-1], 512) and y.dtype == torch.bfloat16
    W_hat = dequantize_ref(q.qweight, q.scales, q.zeros)
    ref = torch.nn.functional.linear(x.float(), W_hat.float(), None if lin.bias is None else lin.bias.float())
    torch.testing.assert_close(y.float(), ref, atol=2e-2, rtol=2e-2)


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                   tie_word_embeddings=True)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).to(DEV, torch.bfloat16).eval()


def test_quantize_model_tiny_llama():
    import copy
    from quant import QuantLinear, model_size_bytes, quantize_model
    model = _tiny_llama()
    ref = copy.deepcopy(model)
    size_before = model_size_bytes(model)
    n = quantize_model(model, 128)
    assert n == 2 * 7  # q, k, v, o, gate, up, down в каждом слое
    assert isinstance(model.model.layers[0].self_attn.q_proj, QuantLinear)
    assert isinstance(model.lm_head, torch.nn.Linear)  # lm_head не квантизуется
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()  # связь весов цела

    # эталон: та же модель с деквантизованными весами в обычных nn.Linear
    for lr, lq in zip(ref.model.layers, model.model.layers):
        for name, m in lq.named_modules():
            if isinstance(m, QuantLinear):
                lr.get_submodule(name).weight.data = dequantize_ref(m.qweight, m.scales, m.zeros)
    ids = torch.randint(0, 1000, (2, 50), device=DEV)
    with torch.no_grad():
        lq, lr = model(ids).logits.float(), ref(ids).logits.float()
    rel = ((lq - lr).norm() / lr.norm()).item()
    assert rel < 2e-2, rel
    assert (lq.argmax(-1) == lr.argmax(-1)).float().mean() > 0.95

    lin_bf16 = sum(m.weight.numel() * 2 for _, m in ref.model.layers.named_modules() if isinstance(m, torch.nn.Linear))
    lin_int4 = sum(m.qweight.numel() * 4 + m.scales.numel() * 4 for _, m in model.model.layers.named_modules()
                   if isinstance(m, QuantLinear))
    assert lin_bf16 / lin_int4 == pytest.approx(256 / 68)
    assert size_before - model_size_bytes(model) == lin_bf16 - lin_int4


def test_quantized_generate_tiny_llama():
    from quant import quantize_model
    model = _tiny_llama()
    quantize_model(model, 128)
    ids = torch.randint(0, 1000, (1, 8), device=DEV)
    out = model.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=0)  # prefill M=8, decode M=1
    assert out.shape == (1, 18)


# --------------------------------------------------------------------------- альтернативные схемы


@pytest.mark.parametrize("mse", [False, True])
@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("shape", LLAMA_SHAPES + [(100, 256)])
def test_pack_sym_matches_ref(shape, group_size, mse):
    from quant.schemes import pack_sym, pack_sym_ref, sym_scales
    W = _weight(*shape, torch.bfloat16)
    s = sym_scales(W, group_size, mse)
    assert torch.equal(pack_sym(W, s), pack_sym_ref(W, s))


@pytest.mark.parametrize("group_size", [128, -1])
def test_sym_absmax_error_bound(group_size):
    from quant.schemes import dequantize_sym, quantize_int4_sym
    W = _weight(512, 2048, torch.bfloat16, seed=3)
    qw, s = quantize_int4_sym(W, group_size)
    G = 2048 if group_size == -1 else group_size
    err = (W.float() - dequantize_sym(qw, s, torch.float32)).abs().reshape(512, 2048 // G, G)
    assert bool((err <= s.float()[..., None] * (0.5 + 16 * EPS[torch.bfloat16]) + 1e-6).all())


@pytest.mark.parametrize("scheme", ["sym", "asym"])
@pytest.mark.parametrize("group_size", [128, -1])
def test_mse_clip_not_worse(scheme, group_size):
    # α = 1 входит в сетку поиска, поэтому MSE-клиппинг не хуже исходной схемы ни в одной группе
    from quant import dequantize_scheme, quantize_scheme
    W = _weight(512, 2048, torch.bfloat16, seed=4)
    G = 2048 if group_size == -1 else group_size

    def group_err(sch):
        Wh = dequantize_scheme(*quantize_scheme(W, sch, group_size), dtype=torch.float32)
        return ((W.float() - Wh) ** 2).reshape(512, 2048 // G, G).sum(-1)

    base, mse = group_err(scheme), group_err(f"{scheme}-mse")
    assert bool((mse <= base * (1 + 1e-6) + 1e-12).all())
    assert mse.sum() < base.sum()


@pytest.mark.parametrize("path", ["direct", "splitk", "gemv", "gemv_splitk"])
@pytest.mark.parametrize("M", [1, 7, 128])
def test_row_scale_matmul_paths(path, M):
    from quant.matmul_int4 import _launch, available_paths
    from quant.schemes import dequantize_sym, quantize_int4_sym
    if path not in available_paths(M, 2048):
        pytest.skip("путь не применим к M")
    g = torch.Generator(device=DEV).manual_seed(M)
    x = torch.randn(M, 2048, device=DEV, generator=g).to(torch.bfloat16)
    qw, s = quantize_int4_sym(_weight(2048, 2048, torch.bfloat16), -1)
    y = _launch(path, x, qw, s, None, 2048, triton.next_power_of_2(M))
    ref = x.float() @ dequantize_sym(qw, s, torch.float32).T
    torch.testing.assert_close(y.float(), ref, atol=2e-2, rtol=2e-2)
    assert ((y.float() - ref).norm() / ref.norm()) < 5e-3


@pytest.mark.parametrize("scheme,group_size", [("sym", -1), ("sym-mse", 128), ("asym-mse", 128)])
def test_quant_linear_schemes(scheme, group_size):
    from quant import QuantLinear, dequantize_scheme
    lin = torch.nn.Linear(2048, 512, bias=False, device=DEV, dtype=torch.bfloat16)
    q = QuantLinear.from_linear(lin, group_size, scheme)
    assert (q.zeros is None) == (scheme.startswith("sym") and group_size == -1)
    x = torch.randn(2, 9, 2048, device=DEV).to(torch.bfloat16)
    ref = x.float() @ dequantize_scheme(q.qweight, q.scales, q.zeros, torch.float32).T
    torch.testing.assert_close(q(x).float(), ref, atol=2e-2, rtol=2e-2)


def test_quantize_model_sym_row_tiny_llama():
    from quant import QuantLinear, quantize_model
    model = _tiny_llama()
    assert quantize_model(model, -1, scheme="sym") == 14
    assert all(m.zeros is None for m in model.modules() if isinstance(m, QuantLinear))
    out = model.generate(torch.randint(0, 1000, (1, 8), device=DEV), max_new_tokens=6, do_sample=False,
                         pad_token_id=0)
    assert out.shape == (1, 14)
