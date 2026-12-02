"""stq_trunk_sm70.py -- the STQ pack's trunk linears (SPEC1) on a V100, through stq_trunk_sm70_cuda.cu.

`StqLinear` is one trunk bank on the GPU, straight from the pack's tensors: `<base>.trellis` (pack order,
[IT, OT, n], or [G, IT, OT, n] for the grouped wo_a), `<base>.suh`, `<base>.svh`. `forward(x)` takes fp16
rows [T, G*K] (T <= 8) and returns y = x @ W, [T, G*N], decoding each weight once for all T rows.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_spec1  # noqa: E402

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        here = os.path.dirname(os.path.abspath(__file__))
        # No --use_fast_math: the half sums are often subnormal and must stay exact.
        _EXT = load(name="stq_trunk_sm70_cuda", sources=[os.path.join(here, "stq_trunk_sm70_cuda.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"], verbose=False)
    return _EXT


class StqLinear:
    def __init__(self, trellis, suh, svh, device, window: int = stq_spec1.WINDOW, splits: int | None = None):
        tr = np.array(trellis, copy=True, order="C")  # the pack's arrays are read-only mmap views
        stq_spec1.check_rate(tr.shape[-1])
        self.n = tr.shape[-1]
        self.groups = tr.shape[0] if tr.ndim == 4 else 1
        self.d_in, self.d_out = tr.shape[-3] * 16, tr.shape[-2] * 16
        self.trellis = torch.from_numpy(tr.view(np.int16)).to(device)
        self.suh = torch.from_numpy(np.asarray(suh, np.float16).reshape(self.groups, self.d_in).copy()).to(device)
        self.svh = torch.from_numpy(np.asarray(svh, np.float16).reshape(self.groups, self.d_out).copy()).to(device)
        self.window = window
        # K split: enough warps to fill 80 SMs when the output is narrow (wkv: 16 tile pairs).
        q = self.groups * self.d_out // 32
        self.splits = splits or max(1, min(8, 2048 // max(q, 1)))

    @staticmethod
    def from_pack(st, base: str, device, window: int = stq_spec1.WINDOW) -> "StqLinear":
        return StqLinear(st.get(base + ".trellis"), st.get(base + ".suh"), st.get(base + ".svh"), device, window)

    @property
    def nbytes(self) -> int:
        return self.trellis.numel() * 2

    def forward(self, x: torch.Tensor, out_dtype=torch.float16, splits: int | None = None) -> torch.Tensor:
        S = splits or self.splits
        T = x.shape[0]
        G, K, N = self.groups, self.d_in, self.d_out
        xt = torch.empty((G, T, K), dtype=torch.float16, device=x.device)
        part = torch.empty(S * G * T * N, dtype=torch.float32, device=x.device)
        y = torch.empty((T, G * N), dtype=out_dtype, device=x.device)
        ext().linear_stq(x.contiguous(), self.trellis, self.suh, self.svh, self.window, xt, part, y, S)
        return y

    __call__ = forward
