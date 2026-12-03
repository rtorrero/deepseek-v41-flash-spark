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
    # tools/v41_ref.py's dense / qlinear / wo_a_proj / head_logits dispatch on this flag (no import of this
    # module there, so the reference keeps working on hosts without the extension).
    is_stq = True
    MAX_ROWS = 8  # the GEMV's rows per call; more rows (prefill) go through in chunks of this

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
        # The head's dense copy would be 1.3 GB on a nearly full card, and prefill only asks it for the last
        # rows: it keeps the GEMV. Every other bank's is at most 84 MB.
        self.dense_prefill = self.groups * self.d_in * self.d_out * 2 <= 256 * 2**20
        # K split: enough warps to fill 80 SMs when the output is narrow (wkv: 16 tile pairs): the power of two
        # nearest below 4096 warps a call, at least 4 K steps a warp. The cap used to be 8, which left wq_a (40
        # tile pairs) and wkv (16) at 320 and 128 warps. tools/trunk_sweep.py on layer 30 in graphs (2026-12-03,
        # with the n = 64 GEMV): the layer's 8 linears 262 -> 256 us at T = 1 (best S per linear: 244) and
        # 542 -> 517 us at T = 7, against cap 8's 346 / 661 with the generic GEMV.
        q = self.groups * self.d_out // 32
        s = max(1, min(64, 4096 // max(q, 1), self.d_in // 64))
        self.splits = splits or 1 << (s.bit_length() - 1)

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

    def apply(self, x: torch.Tensor, out_dtype=None) -> torch.Tensor:
        """x [..., G*K] any float dtype -> [..., G*N] in `out_dtype` (default x's), any number of rows.

        Rows beyond MAX_ROWS run in chunks of MAX_ROWS: each row's result does not depend on the others in
        its call (the GEMV reduces each row on its own, in a fixed order), so chunking changes nothing but
        the time, and a prefill chunk of any length gives the rows a decode step would.
        """
        lead = x.shape[:-1]
        xs = x.reshape(-1, x.shape[-1]).to(torch.float16).contiguous()
        od = out_dtype or x.dtype
        dt = torch.float32 if od == torch.float32 else torch.float16
        rows = xs.shape[0]
        if rows <= self.MAX_ROWS:
            y = self.forward(xs, out_dtype=dt)
        elif self.dense_prefill:
            y = self.prefill(xs, out_dtype=dt)
        else:
            y = torch.cat([self.forward(xs[i:i + self.MAX_ROWS], out_dtype=dt)
                           for i in range(0, rows, self.MAX_ROWS)])
        return y.to(od).reshape(*lead, y.shape[-1])

    def prefill(self, xs: torch.Tensor, out_dtype=torch.float16) -> torch.Tensor:
        """Many rows: decode the bank once to dense fp16 [G, K, N] and run one cuBLAS GEMM per group.

        The dense copy holds the true inner weights (half sum x 4096, O(1)), so neither it nor the GEMM's fp16
        output sees a subnormal or comes near fp16's range (the inner sums on real layer-0 rows are O(1-10)).

        The GEMV re-decodes every weight for each 8 rows, which made a 512-token prefill decode each trunk
        linear 64 times. The dense copy is transient: 84 MB for the largest bank (wq_b, wo_b)."""
        T = xs.shape[0]
        G, K, N = self.groups, self.d_in, self.d_out
        xt = torch.empty((G, T, K), dtype=torch.float16, device=xs.device)
        ext().rotate_stq(xs, self.suh, xt)
        wd = torch.empty((G, K, N), dtype=torch.float16, device=xs.device)
        ext().dequant_stq(self.trellis, self.window, wd)
        part = torch.bmm(xt, wd).float()   # [G, T, N]
        del wd
        y = torch.empty((T, G * N), dtype=out_dtype, device=xs.device)
        ext().finish_stq(part, self.svh, y)
        return y
