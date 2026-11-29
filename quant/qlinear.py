"""Квантизованный линейный слой на int4-кернелях и замена nn.Linear в модели."""

import gc

import torch
import torch.nn as nn

from .matmul_int4 import check_int4_weights, int4_matmul
from .schemes import quantize_scheme


class QuantLinear(nn.Module):
    """y = x @ W^T (+ bias), W хранится в int4: qweight[N, K//8] int32 + scales/zeros[N, K//G]."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False,
                 dtype: torch.dtype = torch.bfloat16, device=None, scheme: str = "asym"):
        super().__init__()
        G = in_features if group_size in (-1, None, 0) else group_size
        if in_features % G or G % 8:
            raise ValueError(f"in_features={in_features} несовместим с group_size={G}")
        self.in_features, self.out_features, self.group_size, self.scheme = in_features, out_features, G, scheme
        self.register_buffer("qweight", torch.empty(out_features, in_features // 8, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.empty(out_features, in_features // G, dtype=dtype, device=device))
        # симметричная схема со шкалой на строку обходится без нулевых точек (шкала после цикла по K)
        row_sym = scheme.startswith("sym") and G == in_features
        self.register_buffer("zeros", None if row_sym else
                             torch.empty(out_features, in_features // G, dtype=dtype, device=device))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=dtype, device=device))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = 128, scheme: str = "asym") -> "QuantLinear":
        W = lin.weight.data
        q = cls(lin.in_features, lin.out_features, group_size, lin.bias is not None, W.dtype, W.device, scheme)
        q.qweight, q.scales, q.zeros = quantize_scheme(W, scheme, group_size)
        check_int4_weights(q.qweight, q.scales, q.zeros)  # один раз; forward вызывает кернель без проверок
        if lin.bias is not None:
            q.bias = lin.bias.data.clone()
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # int4_matmul сам приводит [..., K] к [M, K] и обратно
        if x.dtype != self.scales.dtype or not x.is_cuda or x.shape[-1] != self.in_features:
            raise TypeError(f"QuantLinear ждёт CUDA-вход {self.scales.dtype} [..., {self.in_features}], "
                            f"получено {x.dtype} {tuple(x.shape)} на {x.device}")
        y = int4_matmul(x, self.qweight, self.scales, self.zeros, check=False)
        if self.bias is not None:
            y = y + self.bias
        return y

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, scheme={self.scheme}, bias={self.bias is not None}")


def quantize_model(model: nn.Module, group_size: int = 128, skip=("lm_head",), scheme: str = "asym") -> int:
    """Заменяет nn.Linear внутри model.model.layers на QuantLinear, освобождая оригиналы по ходу.

    lm_head не трогаем: у Llama-3.2-1B он делит веса с embed_tokens (tie_word_embeddings).
    Возвращает число заменённых слоёв.
    """
    layers = model.model.layers
    n = 0
    for layer in layers:
        targets = [(name, m) for name, m in layer.named_modules()
                   if isinstance(m, nn.Linear) and not any(s in name for s in skip)]
        for name, lin in targets:
            parent_name, _, attr = name.rpartition(".")
            parent = layer.get_submodule(parent_name) if parent_name else layer
            setattr(parent, attr, QuantLinear.from_linear(lin, group_size, scheme))
            del lin
            n += 1
        gc.collect()
        torch.cuda.empty_cache()
    return n


def model_size_bytes(model: nn.Module) -> int:
    """Байты параметров и буферов; тензоры с общей памятью (tied weights) считаются один раз."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), t.numel())
        if key in seen:
            continue
        seen.add(key)
        total += t.numel() * t.element_size()
    return total
