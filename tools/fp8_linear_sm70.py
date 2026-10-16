"""fp8_linear_sm70.py -- `fp8_linear` and `fp8_grouped_linear` for decode-sized calls on SM70.

Same weights (`FP8Weight`, `FP8GroupedWeight`: e4m3 + UE8M0 32x32 blocks, never dequantised in
memory), fp16 activations and outputs instead of bf16. The kernel is `fp8_linear_sm70_cuda.cu`:
Volta has no fp8 type, so e4m3 is decoded with bit arithmetic, one warp per output row, and up to
8 tokens share each pass over the weights. Prefill-sized calls belong to a tensor-core path that
does not exist yet; the wrappers refuse more than `MAX_TOKENS` rows rather than run slowly.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fp8_linear import FP8GroupedWeight  # noqa: E402
from fp8_linear import FP8Weight  # noqa: E402

MAX_TOKENS = 64
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        here = os.path.dirname(os.path.abspath(__file__))
        _EXT = load(
            name="fp8_linear_sm70_cuda",
            sources=[os.path.join(here, "fp8_linear_sm70_cuda.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_70,code=sm_70"],
            verbose=False,
        )
    return _EXT


def fp8_linear_sm70(x: torch.Tensor, W: FP8Weight) -> torch.Tensor:
    """X fp16 [..., K] -> fp16 [..., N]."""
    shape = x.shape
    x2 = x.reshape(-1, W.K)
    if x2.dtype != torch.float16 or not x2.is_contiguous():
        x2 = x2.to(torch.float16).contiguous()
    T = x2.size(0)
    assert T <= MAX_TOKENS, f"{T} rows is prefill-sized; the sm70 fp8 path is decode only"
    y = torch.empty(T, W.N, dtype=torch.float16, device=x.device)
    _ext().fp8_linear(x2, x2.stride(0), 0, W.w.view(torch.uint8), W.s, y, y.stride(0), 0, W.N, T)
    return y.view(*shape[:-1], W.N)


def fp8_grouped_linear_sm70(x: torch.Tensor, W: FP8GroupedWeight) -> torch.Tensor:
    """X fp16 [T, G, K] -> fp16 [T, G, R]; equals einsum("tgk,grk->tgr", x, W.dequant())."""
    assert x.dim() == 3 and x.size(1) == W.G and x.size(2) == W.K, (x.shape, W.shape)
    if x.dtype != torch.float16 or not x.is_contiguous():
        x = x.to(torch.float16).contiguous()
    T = x.size(0)
    assert T <= MAX_TOKENS, f"{T} rows is prefill-sized; the sm70 fp8 path is decode only"
    y = torch.empty(T, W.G, W.R, dtype=torch.float16, device=x.device)
    _ext().fp8_linear(
        x, x.stride(0), x.stride(1), W.w.view(torch.uint8), W.s, y, y.stride(0), y.stride(1), W.R, T
    )
    return y
