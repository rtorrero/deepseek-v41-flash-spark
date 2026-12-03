"""stq_moe_sm70.py -- the routed experts of the STQ-1.75bpw pack on a V100, through stq_moe_sm70_cuda.cu.

`StqBank` is one projection of one layer's routed experts on the GPU: every expert's `trellis_pm` bytes
back to back (the pack's own order, untouched), with each expert's first word and rate beside them, so a
layer's rate groups (layer 0: 3 experts at n=40, 7 at 32, 27 at 26, 347 at 24) are one bank and one
launch. `StqExperts` is gate/up/down of one layer and `moe_forward_stq` has the contract of
`fp4_moe_sm70.moe_forward_sm70_cuda`: x [T, 5120] fp16 in, the weighted sum over top-k out, a negative
slot contributing nothing.

Router order: the pack stores a layer's experts in rate-group order and its router rows follow that order
(sushi pack-format.md, "Rate groups"), so the slots this module takes are the PACK's expert indices,
which is what the pack's own router produces. They are not the original checkpoint's expert ids.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_pair1 as S  # noqa: E402

DIM, INTER = 5120, 2304
_EXT = None


def ext():
    """JIT-build the CUDA kernels once per process (cached under TORCH_EXTENSIONS_DIR)."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        here = os.path.dirname(os.path.abspath(__file__))
        # No --use_fast_math: the decode's fp16 half sums are often subnormal and must stay exact.
        _EXT = load(name="stq_moe_sm70_cuda", sources=[os.path.join(here, "stq_moe_sm70_cuda.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"], verbose=False)
    return _EXT


@dataclass
class StqBank:
    words: torch.Tensor  # int16, every expert's trellis_pm halfwords back to back
    off: torch.Tensor    # int64 [E], first u32 word of expert e
    nhw: torch.Tensor    # int32 [E], rate n of expert e
    suh: torch.Tensor    # fp16 [E, in]
    svh: torch.Tensor    # fp16 [E, out]
    d_in: int
    d_out: int

    @property
    def experts(self) -> int:
        return self.nhw.numel()

    def nbytes(self, slots) -> int:
        """Trellis bytes of the given experts (what one pass over them streams)."""
        n = self.nhw.cpu().numpy()
        return int(sum(int(n[s]) * (self.d_in // 16) * (self.d_out // 16) * 2 for s in slots if s >= 0))

    @staticmethod
    def from_groups(groups, device) -> "StqBank":
        """groups: list of (trellis_pm [E_g, OT/2, IT, 2, n] u16, suh [E_g, in], svh [E_g, out]) in pack order."""
        words, offs, rates, suhs, svhs = [], [], [], [], []
        at = 0
        d_in = d_out = None
        for tpm, suh, svh in groups:
            e, q, it, two, n = tpm.shape
            S.check_rate(n)
            assert two == 2
            d_in, d_out = it * 16, q * 32
            per = q * it * n                               # u32 words per expert
            offs += [at + i * per for i in range(e)]
            rates += [n] * e
            at += e * per
            words.append(np.ascontiguousarray(tpm).reshape(-1))
            suhs.append(np.asarray(suh, dtype=np.float16))
            svhs.append(np.asarray(svh, dtype=np.float16))
        w = torch.from_numpy(np.concatenate(words).view(np.int16)).to(device)
        return StqBank(w, torch.tensor(offs, dtype=torch.int64, device=device),
                       torch.tensor(rates, dtype=torch.int32, device=device),
                       torch.from_numpy(np.concatenate(suhs)).to(device),
                       torch.from_numpy(np.concatenate(svhs)).to(device), d_in, d_out)

    @staticmethod
    def from_pack(st: "S.SafeTensors", layer: int, proj: str, device) -> "StqBank":
        pre = f"model.layers.{layer}.mlp.switch_mlp.{proj}"
        gs = sorted({k[len(pre) + 1:].split(".")[0] for k in st.keys() if k.startswith(pre + ".g")},
                    key=lambda g: int(g[1:]))
        return StqBank.from_groups([(st.get(f"{pre}.{g}.trellis_pm"), st.get(f"{pre}.{g}.suh"),
                                     st.get(f"{pre}.{g}.svh")) for g in gs], device)

    def args(self):
        return self.words, self.off, self.nhw, self.suh, self.svh


@dataclass
class StqExperts:
    gate: StqBank
    up: StqBank
    down: StqBank

    @staticmethod
    def from_pack(st, layer: int, device) -> "StqExperts":
        return StqExperts(*(StqBank.from_pack(st, layer, p, device) for p in ("gate_proj", "up_proj", "down_proj")))


def moe_forward_stq(x: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, ex: StqExperts,
                    swiglu_limit: float = 10.0, splits: int = 4, return_parts: bool = False):
    """sum_k weights[t, k] * expert_{slots[t, k]}(x[t]); fp16 [T, DIM]. No host sync."""
    assert x.dtype == torch.float16 and x.is_contiguous() and x.shape[1] == ex.gate.d_in
    T, K = slots.shape
    P = T * K
    sl = slots.reshape(-1).to(torch.int32).contiguous()
    wg = weights.reshape(-1).float().contiguous()
    D, I = ex.gate.d_in, ex.gate.d_out
    dev = x.device
    xt = torch.empty((2, P, D), dtype=torch.float16, device=dev)
    xd = torch.empty((P, I), dtype=torch.float16, device=dev)
    part = torch.empty(2 * splits * P * max(I, D), dtype=torch.float32, device=dev)
    parts = torch.empty((K * T, D), dtype=torch.float32, device=dev)
    ext().moe_decode_stq(x, sl, wg, *ex.gate.args(), *ex.up.args(), *ex.down.args(), xt, xd, part, parts,
                         K, float(swiglu_limit), splits)
    if return_parts:
        return parts
    return parts.view(K, T, D).sum(dim=0).to(torch.float16)


ROWS_PER_ITEM = 16  # stq_moe_sm70_cuda.cu ROWS_PER_ITEM: pairs one warp serves per decode of an expert
TT_BUCKETS = (1, 2, 4, 8, 16)  # the stq_gemv_rows instantiations; an item runs in the smallest that holds it
MMA_ROWS = 64      # stq_moe_sm70_cuda.cu MMA_ROWS: pairs one tensor-core CTA serves per decode


def prefill_items(slots_flat: np.ndarray, per: int = ROWS_PER_ITEM):
    """Group pairs by expert: (rows, item_slot, item_start, item_n). `rows` lists the pair indices sorted by
    slot (negative slots dropped); item i serves rows[item_start[i] : item_start[i] + item_n[i]], all on
    item_slot[i], at most `per` of them."""
    p = np.flatnonzero(slots_flat >= 0)
    order = p[np.argsort(slots_flat[p], kind="stable")]
    s = slots_flat[order]
    if s.size == 0:
        z = np.zeros(0, np.int32)
        return z, z, z, z
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], s.size]
    item_start = np.concatenate([np.arange(a, b, per) for a, b in zip(starts, ends)])
    item_n = np.minimum(per, np.repeat(ends, -(-(ends - starts) // per)) - item_start)
    return (order.astype(np.int32), s[item_start].astype(np.int32), item_start.astype(np.int32),
            item_n.astype(np.int32))


def bucket_items(item_slot, item_start, item_n):
    """Sort the items into launch_rows' seven ranges: the FMA buckets TT 1, 2, 4, 8, 16 (the smallest that
    holds the item) and the tensor-core kernel for items of more than 16 pairs (there are none unless the
    caller cut items larger than 16). Returns the sorted arrays and the 7 offsets."""
    b = np.searchsorted(np.array(TT_BUCKETS), item_n)          # 0..4: n <= TT_BUCKETS[b]; 5: n > 16
    o = np.argsort(b, kind="stable")
    bounds = np.searchsorted(b[o], np.arange(len(TT_BUCKETS) + 2)).tolist()
    return item_slot[o], item_start[o], item_n[o], bounds


def moe_prefill_stq(x: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, ex: StqExperts,
                    swiglu_limit: float = 10.0, return_parts: bool = False, mma: bool = True):
    """`moe_forward_stq` for prefill-sized calls: each expert is decoded once per item of its pairs instead of
    once per pair. Items of up to 16 pairs run on the FMA units (TT buckets); with `mma`, experts with more
    pairs run in items of up to MMA_ROWS on the tensor cores (else in FMA items of 16).
    Reads the routing on the host to group it (a sync), so never in a graph."""
    assert x.dtype == torch.float16 and x.is_contiguous() and x.shape[1] == ex.gate.d_in
    T, K = slots.shape
    P = T * K
    sl = slots.reshape(-1).to(torch.int32).contiguous()
    wg = weights.reshape(-1).float().contiguous()
    rows, islot, istart, inum = prefill_items(sl.cpu().numpy(), MMA_ROWS if mma else ROWS_PER_ITEM)
    islot, istart, inum, bounds = bucket_items(islot, istart, inum)
    rows, islot, istart, inum = (torch.from_numpy(np.ascontiguousarray(a)).to(x.device)
                                 for a in (rows, islot, istart, inum))
    D, I = ex.gate.d_in, ex.gate.d_out
    xt = torch.empty((2, P, D), dtype=torch.float16, device=x.device)
    xd = torch.empty((P, I), dtype=torch.float16, device=x.device)
    part = torch.empty(2 * P * max(I, D), dtype=torch.float32, device=x.device)
    parts = torch.empty((K * T, D), dtype=torch.float32, device=x.device)
    ext().moe_prefill_stq(x, sl, wg, islot, istart, inum, rows, bounds, *ex.gate.args(), *ex.up.args(), *ex.down.args(),
                          xt, xd, part, parts, K, float(swiglu_limit))
    if return_parts:
        return parts
    return parts.view(K, T, D).sum(dim=0).to(torch.float16)


VERIFY_TOKENS = 8  # stq_moe_sm70_cuda.cu VT: the most tokens a moe_verify_stq call takes (pairs: VMAX = 64)


def moe_verify_stq(x: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, ex: StqExperts,
                   swiglu_limit: float = 10.0, splits: int = 4, per: int = 4, return_parts: bool = False):
    """`moe_forward_stq` for a DSpark verify block (T <= VERIFY_TOKENS): the pairs are grouped by expert on the
    device and each expert is decoded once per `per` (<= 4) of the block's tokens routed to it. No host sync."""
    assert x.dtype == torch.float16 and x.is_contiguous() and x.shape[1] == ex.gate.d_in
    T, K = slots.shape
    P = T * K
    sl = slots.reshape(-1).to(torch.int32).contiguous()
    wg = weights.reshape(-1).float().contiguous()
    D, I = ex.gate.d_in, ex.gate.d_out
    dev = x.device
    xt = torch.empty((2, P, D), dtype=torch.float16, device=dev)
    xd = torch.empty((P, I), dtype=torch.float16, device=dev)
    part = torch.empty(2 * splits * P * max(I, D), dtype=torch.float32, device=dev)
    parts = torch.empty((K * T, D), dtype=torch.float32, device=dev)
    items = torch.empty((3, P), dtype=torch.int32, device=dev)
    rows = torch.empty(P * per, dtype=torch.int32, device=dev)  # item i: rows[i * per ...]
    blist = torch.empty(per * P, dtype=torch.int32, device=dev)  # the items by size (1..per pairs)
    bcount = torch.empty(per, dtype=torch.int32, device=dev)
    ext().moe_verify_stq(x, sl, wg, *ex.gate.args(), *ex.up.args(), *ex.down.args(), xt, xd, part, parts,
                         items[0], items[1], items[2], rows, blist, bcount, K, float(swiglu_limit), splits, per)
    if return_parts:
        return parts
    return parts.view(K, T, D).sum(dim=0).to(torch.float16)


def project(x: torch.Tensor, slots: torch.Tensor, bank: StqBank, rdiv: int = 1, splits: int = 4) -> torch.Tensor:
    """One projection for pairs (slots [P], input row p // rdiv of x): fp32 [P, out]."""
    sl = slots.reshape(-1).to(torch.int32).contiguous()
    P = sl.numel()
    xt = torch.empty((P, bank.d_in), dtype=torch.float16, device=x.device)
    part = torch.empty(splits * P * bank.d_out, dtype=torch.float32, device=x.device)
    out = torch.empty((P, bank.d_out), dtype=torch.float32, device=x.device)
    ext().project_stq(x.contiguous(), rdiv, sl, *bank.args(), xt, part, out, splits)
    return out
