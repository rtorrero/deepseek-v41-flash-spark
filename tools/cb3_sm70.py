"""cb3_sm70.py -- the CB3 expert format on SM70: arena, FP4 -> CB3 conversion, decode MoE.

CB3 is tools/cb3.py's format: per matrix row, the 8 FP4 grid codes that best represent the row
(engine/codebook_sim.py) and one 3-bit index per weight (2 low bits 4 per byte, high bit 8 per
byte), with the FP4 UE8M0 scales unchanged; 14.45 MB per expert against 18.8 MB. It is a lossy
re-quantization of the checkpoint's FP4 experts: the native FP4 copy stays in the checkpoint and
the FP4 packs, and this arena is built from them.

The kernels are fp4_moe_sm70_cuda.cu's, instantiated for CB3 (`moe_decode_cb3`): an expert in
this arena computes exactly what the same expert gives in an FP4 arena after
`CodebookSim(3).requant_packed`, which is how tools/test_cb3_sm70.py checks it.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))

import fp4_moe_sm70 as S  # noqa: E402
from fp4_moe import DIM, INTER  # noqa: E402

MATS = (("w1", INTER, DIM), ("w3", INTER, DIM), ("w2", DIM, INTER))
CB3_BYTES = sum(n * (k // 4 + k // 8 + 8 + k // 32) for _, n, k in MATS)  # 14,454,784
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class CB3Arena:
    """GPU slots of CB3 experts: per matrix lo [slots, N, K/4], hi [slots, N, K/8], cb [slots, N, 8]
    (FP4 codes) and the FP4 scales s [slots, N, K/32]."""

    def __init__(self, slots: int, device, interleave: bool = True):
        """On "cpu" the arena is the RAM tier's (fp4_expert_cpu.CpuKernels.moe_cb3), each field laid
        out by fp4_expert_cpu.host_rows like ExpertArenaCPU's."""
        self.slots = slots
        self.device = torch.device(device)
        if self.device.type == "cpu":
            import fp4_expert_cpu as C

            def alloc(n, rb):
                return C.host_rows(slots, n, rb, interleave=interleave)
        else:
            def alloc(n, rb):
                return torch.empty(slots, n, rb, dtype=torch.uint8, device=self.device)
        for name, n, k in MATS:
            setattr(self, f"{name}_lo", alloc(n, k // 4))
            setattr(self, f"{name}_hi", alloc(n, k // 8))
            setattr(self, f"{name}_cb", alloc(n, 8))
            setattr(self, f"s{name[1]}", alloc(n, k // 32))
        self.part_slots = self.w1_lo.shape[0] if self.w1_lo.dim() == 4 else 0

    @property
    def bytes_per_slot(self) -> int:
        return CB3_BYTES

    def fields(self):
        """The arena's tensors in a fixed order (fp4_cpu.c's fp4_moe_cpu_cb3 takes them so)."""
        out = []
        for name, _, _ in MATS:
            out += [getattr(self, f"{name}_lo"), getattr(self, f"{name}_hi"), getattr(self, f"{name}_cb"),
                    getattr(self, f"s{name[1]}")]
        return out

    def slot_bytes(self, slot: int) -> list[torch.Tensor]:
        """`slot`'s tensors in `fields()` order, each as its 2-D [N, row] (copies when node-major)."""
        return [t[slot].reshape(-1, t.shape[-1]) for t in self.fields()]

    @torch.no_grad()
    def load_fp4(self, slot: int, sim, w1, s1, w2, s2, w3, s3) -> None:
        """Convert one FP4 expert (packed codes + scales, any device) into `slot`, on `sim`'s device."""
        for name, w, s in (("w1", w1, s1), ("w3", w3, s3), ("w2", w2, s2)):
            wd = w.view(torch.uint8).to(sim.device)
            sd = s.view(torch.uint8).to(sim.device)
            lo, hi, cb = fp4_to_cb3(wd, sd, sim)
            for field, src in (("_lo", lo), ("_hi", hi), ("_cb", cb)):
                dst = getattr(self, f"{name}{field}")[slot]
                dst.copy_(src.view(dst.shape))
            dst = getattr(self, f"s{name[1]}")[slot]
            dst.copy_(sd.view(dst.shape))

    def dequant(self, slot: int, name: str, dtype=torch.float16) -> torch.Tensor:
        lo, hi, cb, s = (t[slot].reshape(-1, t.shape[-1]) for t in (
            getattr(self, f"{name}_lo"), getattr(self, f"{name}_hi"), getattr(self, f"{name}_cb"),
            getattr(self, f"s{name[1]}")))
        n, k4 = lo.shape
        k = k4 * 4
        idx = torch.zeros(n, k, dtype=torch.long, device=lo.device)
        lo_l, hi_l = lo.long(), hi.long()
        for j in range(4):
            idx[:, j::4] |= (lo_l >> (2 * j)) & 3
        for j in range(8):
            idx[:, j::8] |= ((hi_l >> j) & 1) << 2
        codes = cb.long().gather(1, idx)
        sc = torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)
        return (FP4_TABLE.to(lo.device)[codes] * sc).to(dtype)


@torch.no_grad()
def fp4_to_cb3(w: torch.Tensor, s: torch.Tensor, sim):
    """Packed FP4 [N, K/2] + scales [N, K/32] -> (lo [N, K/4], hi [N, K/8], cb [N, 8]), choosing each
    row's codebook exactly as CodebookSim(3).requant_packed does."""
    n, k2 = w.shape
    k = k2 * 2
    codes = torch.stack([(w & 0x0F).long(), ((w >> 4) & 0x0F).long()], dim=-1).reshape(n, k)
    wgt = torch.exp2(2.0 * (s.float() - 127.0)).repeat_interleave(32, dim=1)
    hist = torch.zeros(n, 16, device=w.device, dtype=torch.float32)
    hist.scatter_add_(1, codes, wgt)
    best = (hist @ sim.cost.T).argmin(dim=1)  # [N]
    idx = sim.pos[best].long().gather(1, codes)  # [N, K] in 0..7
    cb = sim.subsets_t[best]  # [N, 8] FP4 codes
    lo2 = (idx & 3).view(n, k // 4, 4)
    lo = lo2[..., 0] | (lo2[..., 1] << 2) | (lo2[..., 2] << 4) | (lo2[..., 3] << 6)
    hb = ((idx >> 2) & 1).view(n, k // 8, 8)
    hi = torch.zeros(n, k // 8, dtype=torch.long, device=w.device)
    for j in range(8):
        hi |= hb[..., j] << j
    return lo.to(torch.uint8), hi.to(torch.uint8), cb.to(torch.uint8)


def moe_forward_sm70_cb3(x, slots, weights, arena: CB3Arena, swiglu_limit: float = 10.0, tw: int = 1):
    """`fp4_moe_sm70.moe_forward_sm70_cuda` on a CB3 arena; same contract (negative slot = elsewhere)."""
    assert x.dtype == torch.float16 and x.shape[1] == DIM and x.is_contiguous()
    T, K = slots.shape
    P = T * K
    sl = slots.reshape(-1)
    if sl.dtype != torch.int32 or not sl.is_contiguous():
        sl = sl.to(torch.int32).contiguous()
    wgt = weights.reshape(-1)
    if wgt.dtype != torch.float32 or not wgt.is_contiguous():
        wgt = wgt.float().contiguous()
    h = torch.empty((P, INTER), dtype=torch.float16, device=x.device)
    parts = torch.empty((P, DIM), dtype=torch.float32, device=x.device)
    a = arena
    S._cuda_ext().moe_decode_cb3(x, sl, wgt, a.w1_lo, a.w1_hi, a.w1_cb, a.s1, a.w3_lo, a.w3_hi, a.w3_cb, a.s3,
                                 a.w2_lo, a.w2_hi, a.w2_cb, a.s2, h, parts, K, float(swiglu_limit), tw)
    return parts.view(K, T, DIM).sum(dim=0).to(torch.float16)


@torch.no_grad()
def moe_forward_cb3_prefill(x, slots, weights, arena: CB3Arena, swiglu_limit: float = 10.0):
    """The dequantise-and-GEMM path for prefill-sized calls, as engine/moe_fallback.moe_forward."""
    import v41_ref as R

    T, D = x.shape
    K = slots.size(1)
    parts = torch.zeros(T * K, D, dtype=torch.float32, device=x.device)
    for s in torch.unique(slots).tolist():
        if s < 0:
            continue
        w1, w2, w3 = (arena.dequant(s, n, R.CDT) for n in ("w1", "w2", "w3"))
        t, k = torch.where(slots == s)
        parts.index_copy_(0, t * K + k, R.expert_ffn(x[t], w1, w2, w3, swiglu_limit, weights[t, k, None]).float())
    return parts.view(T, K, D).sum(dim=1).to(x.dtype)
