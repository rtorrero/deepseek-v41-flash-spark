"""glue_sm70.py -- the decode layer's small kernels, fused (Triton), for the V100 decode step.

Measured (tools/glue_profile.py, layer 30, T = 1, 2026-12-03): a decode layer is 165 kernels and ~1.39 ms of
GPU time, of which the trellis GEMVs (attention and shared-expert projections, routed experts, router, HC
mixes) are ~0.81 ms and the other ~0.58 ms are ~150 small torch kernels of 3-10 us each: dtype copies,
reductions, the HC mixes' rms, hc_pre / hc_post, the router's softplus / top-k / normalisation, the RoPE and
norms of q and kv, the window and compressed-KV gathers and the attention's softmax. Each function here does
one of those groups in one or two launches, with the reference's math in the reference's order -- fp32
throughout, the same fp16 roundings at the same places -- so only summation order differs from
tools/v41_ref.py (engine/test_glue_sm70.py measures each one against it).

Rows are tokens: T = 1 for a decode step, T = 7 for a DSpark verify block.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

NEG = -1e30  # tools/decode_attn.NEG: the softmax max is clamped to it, so a fully masked row gives zeros


# ----------------------------------------------------------------------------- HC mixes
@triton.jit
def _hc_mix_part(X, FN, PART, K, NCH, MIX: tl.constexpr, NM: tl.constexpr, BK: tl.constexpr):
    """Grid (NCH, T): chunk c of row t -> the MIX partial dot products and the partial sum of squares."""
    c = tl.program_id(0)
    t = tl.program_id(1)
    k = c * BK + tl.arange(0, BK)
    km = k < K
    x = tl.load(X + t * K + k, mask=km, other=0.0).to(tl.float32)
    n = tl.arange(0, NM)
    w = tl.load(FN + n[:, None] * K + k[None, :], mask=(n[:, None] < MIX) & km[None, :], other=0.0)
    d = tl.sum(w * x[None, :], axis=1)
    ss = tl.sum(x * x, axis=0)
    d = tl.where(n == MIX, ss, d)
    tl.store(PART + (t * NCH + c) * NM + n, d)


@triton.jit
def _hc_mix_final(PART, S, B, MIXES, PRE, POST, COMB, K, NCH, norm_eps, iters: tl.constexpr, eps: tl.constexpr,
                  HC: tl.constexpr, MIX: tl.constexpr, NM: tl.constexpr, BC: tl.constexpr):
    """Grid (T,): sum the partials, scale the mixes by the streams' rsqrt(mean square), then
    engine/hc_sinkhorn._hc_kernel's pre / post / Sinkhorn comb, verbatim."""
    row = tl.program_id(0)
    c = tl.arange(0, BC)
    n = tl.arange(0, NM)
    p = tl.load(PART + (row * NCH + c[:, None]) * NM + n[None, :], mask=c[:, None] < NCH, other=0.0)
    tot = tl.sum(p, axis=0)
    ss = tl.sum(tl.where(n == MIX, tot, 0.0), axis=0)
    rs = 1.0 / tl.sqrt_rn(ss / K + norm_eps)
    tl.store(MIXES + row * NM + n, tot * rs)
    tl.debug_barrier()  # the mixes are re-read below in another layout, by other threads of this block
    M = MIXES + row * NM
    j = tl.arange(0, HC)
    s0 = tl.load(S + 0)
    s1 = tl.load(S + 1)
    s2 = tl.load(S + 2)
    pre = tl.sigmoid(tl.load(M + j) * s0 + tl.load(B + j)) + eps
    tl.store(PRE + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(tl.load(M + HC + j) * s1 + tl.load(B + HC + j))
    tl.store(POST + row * HC + j, post)
    r = tl.arange(0, HC)[:, None]
    cc = tl.arange(0, HC)[None, :]
    off = 2 * HC + r * HC + cc
    comb = tl.load(M + off) * s2 + tl.load(B + off)
    mx = tl.max(comb, axis=1)[:, None]
    e = tl.exp(comb - mx)
    comb = e / tl.sum(e, axis=1)[:, None] + eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    for _ in range(iters - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    tl.store(COMB + row * HC * HC + r * HC + cc, comb)


_HC_BK = 256  # 20480 / 256 = 80 chunks: one per SM


def hc_mix(x, fn, scale, base, hc: int, iters: int, eps: float, norm_eps: float, out=None):
    """sm70_decode._hc_mixes: x [T, hc, D] fp32, fn [(2+hc)*hc, hc*D] fp32 -> pre [T,hc], post [T,hc],
    comb [T,hc,hc] (into `out`, a (pre, post, comb) of buffers, if given). Two launches instead of eight."""
    x = x.contiguous()
    T = x.shape[0]
    K = x[0].numel()
    mix = (2 + hc) * hc
    nm = triton.next_power_of_2(mix + 1)
    nch = triton.cdiv(K, _HC_BK)
    dev = x.device
    part = torch.empty(T, nch, nm, dtype=torch.float32, device=dev)
    mixes = torch.empty(T, nm, dtype=torch.float32, device=dev)
    if out is None:
        out = (torch.empty(T, hc, dtype=torch.float32, device=dev), torch.empty(T, hc, dtype=torch.float32, device=dev),
               torch.empty(T, hc, hc, dtype=torch.float32, device=dev))
    pre, post, comb = out
    _hc_mix_part[(nch, T)](x, fn, part, K, nch, MIX=mix, NM=nm, BK=_HC_BK, num_warps=4)
    _hc_mix_final[(T,)](part, scale, base, mixes, pre, post, comb, K, nch, norm_eps, iters=iters, eps=eps,
                        HC=hc, MIX=mix, NM=nm, BC=triton.next_power_of_2(nch), num_warps=4)
    return pre, post, comb


# ----------------------------------------------------------------------------- hc_pre + RMSNorm, hc_post
@triton.jit
def _hc_pre_norm(H, PM, W, Y, D, eps, HC: tl.constexpr, BD: tl.constexpr):
    """Grid (T,): y = rmsnorm(sum_i pre[i] * h[i]) in fp32, then (w * .) rounded to Y's dtype."""
    t = tl.program_id(0)
    d = tl.arange(0, BD)
    m = d < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for i in tl.static_range(HC):
        acc += tl.load(PM + t * HC + i) * tl.load(H + (t * HC + i) * D + d, mask=m, other=0.0)
    r = 1.0 / tl.sqrt_rn(tl.sum(acc * acc, axis=0) / D + eps)
    w = tl.load(W + d, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + t * D + d, (w * (acc * r)).to(Y.dtype.element_ty), mask=m)


def hc_pre_norm(h, pre_mix, w, eps: float, out=None):
    """R.rmsnorm(R.hc_pre(h, pre_mix), w, eps): h [T, hc, D] fp32 -> [T, D] in w's dtype (the compute dtype)."""
    T, hc, D = h.shape
    y = torch.empty(T, D, dtype=w.dtype, device=h.device) if out is None else out
    # one program per row reads hc * D fp32: more warps keep more loads in flight (tools/glue_tune.py, T = 1,
    # 2026-12-03: 4 / 8 / 16 / 32 warps 6.6 / 6.0 / 5.5 / 5.0 us)
    _hc_pre_norm[(T,)](h, pre_mix, w, y, D, eps, HC=hc, BD=triton.next_power_of_2(D), num_warps=16)
    return y


@triton.jit
def _hc_post(X, RES, POST, COMB, OUT, D, HC: tl.constexpr, BD: tl.constexpr, ROUND: tl.constexpr):
    """Grid (D / BD, T): out[j] = post[j] * x + sum_i comb[i, j] * res[i] (R.hc_post: the mix first, as
    the einsum, then the post term). All of a chunk's residual is read before any of it is written, so
    OUT may be RES (in place)."""
    b = tl.program_id(0)
    t = tl.program_id(1)
    d = b * BD + tl.arange(0, BD)
    m = d < D
    x = tl.load(X + t * D + d, mask=m, other=0.0)
    if ROUND:  # the reference's .to(compute dtype) of an fp32 sublayer output
        x = x.to(tl.float16)
    x = x.to(tl.float32)
    r0 = tl.load(RES + (t * HC + 0) * D + d, mask=m, other=0.0)
    r1 = tl.load(RES + (t * HC + 1) * D + d, mask=m, other=0.0)
    r2 = tl.load(RES + (t * HC + 2) * D + d, mask=m, other=0.0)
    r3 = tl.load(RES + (t * HC + 3) * D + d, mask=m, other=0.0)
    for j in tl.static_range(HC):
        c0 = tl.load(COMB + (t * HC + 0) * HC + j)
        c1 = tl.load(COMB + (t * HC + 1) * HC + j)
        c2 = tl.load(COMB + (t * HC + 2) * HC + j)
        c3 = tl.load(COMB + (t * HC + 3) * HC + j)
        mixed = c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3
        tl.store(OUT + (t * HC + j) * D + d, tl.load(POST + t * HC + j) * x + mixed, mask=m)


def hc_post(x, residual, post, comb, out=None):
    """R.hc_post(x, residual, post, comb) -> [T, hc, D] fp32; x fp16, or fp32 that the reference rounds to
    fp16 first (`.to(CDT)`). `out` may be `residual`."""
    T, hc, D = residual.shape
    assert hc == 4 and residual.dtype == torch.float32
    o = torch.empty_like(residual) if out is None else out
    _hc_post[(triton.cdiv(D, 1024), T)](x, residual, post, comb, o, D, HC=hc, BD=1024,
                                         ROUND=x.dtype == torch.float32, num_warps=4)
    return o


# ----------------------------------------------------------------------------- RMSNorm, RoPE
@triton.jit
def _rmsnorm(X, W, Y, D, eps, BD: tl.constexpr):
    t = tl.program_id(0)
    d = tl.arange(0, BD)
    m = d < D
    x = tl.load(X + t * D + d, mask=m, other=0.0).to(tl.float32)
    r = 1.0 / tl.sqrt_rn(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + d, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + t * D + d, (w * (x * r)).to(Y.dtype.element_ty), mask=m)


def rmsnorm(x, w, eps: float):
    """R.rmsnorm for a compute-dtype x [T, D] (fp16 in, fp16 out)."""
    T, D = x.shape
    y = torch.empty_like(x)
    _rmsnorm[(T,)](x.contiguous(), w, y, D, eps, BD=triton.next_power_of_2(D), num_warps=4)
    return y


@triton.jit
def _rope(X, F, H, stride_t, stride_h, OFF, NP: tl.constexpr, INV: tl.constexpr):
    """Grid (T * H,): rotate the NP adjacent pairs at OFF of row (t, h) in place, by freqs F [T, NP, 2]."""
    p = tl.program_id(0)
    t = p // H
    h = p % H
    i = tl.arange(0, NP)
    base = X + t * stride_t + h * stride_h + OFF + 2 * i
    re = tl.load(base).to(tl.float32)
    im = tl.load(base + 1).to(tl.float32)
    c = tl.load(F + (t * NP + i) * 2)
    s = tl.load(F + (t * NP + i) * 2 + 1)
    if INV:
        s = -s
    tl.store(base, (re * c - im * s).to(X.dtype.element_ty))
    tl.store(base + 1, (re * s + im * c).to(X.dtype.element_ty))


def rope_(x, freqs, rope_dim: int, inverse: bool = False):
    """In place: the last `rope_dim` of every head of x [T, H, D] (or [T, D]) rotated as R.apply_rotary;
    freqs is the complex [T, rope_dim / 2] of the rows' positions."""
    x3 = x if x.dim() == 3 else x.unsqueeze(1)
    T, H, D = x3.shape
    assert x3.stride(2) == 1
    f = torch.view_as_real(freqs)
    _rope[(T * H,)](x3, f, H, x3.stride(0), x3.stride(1), D - rope_dim, NP=rope_dim // 2, INV=inverse, num_warps=1)
    return x


@triton.jit
def _norm_rope_ring(X, W, F, POS, RING, RING_N, D, eps, NP: tl.constexpr, HALF: tl.constexpr):
    """Grid (T,): kv = rope(rmsnorm(x)) as the reference (fp16 after the norm, fp16 after the rotation),
    written to the window ring's row pos % RING_N. Works on the D / 2 adjacent pairs."""
    t = tl.program_id(0)
    i = tl.arange(0, HALF)
    xe = tl.load(X + t * D + 2 * i).to(tl.float32)
    xo = tl.load(X + t * D + 2 * i + 1).to(tl.float32)
    r = 1.0 / tl.sqrt_rn((tl.sum(xe * xe, axis=0) + tl.sum(xo * xo, axis=0)) / D + eps)
    ye = (tl.load(W + 2 * i).to(tl.float32) * (xe * r)).to(tl.float16).to(tl.float32)
    yo = (tl.load(W + 2 * i + 1).to(tl.float32) * (xo * r)).to(tl.float16).to(tl.float32)
    fi = i - (HALF - NP)
    rot = fi >= 0
    c = tl.load(F + (t * NP + fi) * 2, mask=rot, other=1.0)
    s = tl.load(F + (t * NP + fi) * 2 + 1, mask=rot, other=0.0)
    oe = tl.where(rot, ye * c - yo * s, ye)
    oo = tl.where(rot, ye * s + yo * c, yo)
    row = tl.load(POS + t) % RING_N
    tl.store(RING + row * D + 2 * i, oe.to(RING.dtype.element_ty))
    tl.store(RING + row * D + 2 * i + 1, oo.to(RING.dtype.element_ty))


def norm_rope_ring(x, w, eps: float, freqs, rope_dim: int, pos, ring):
    """ring[pos % len(ring)] = rope(rmsnorm(x, w), freqs): sm70_decode._attention's kv, in one launch."""
    T, D = x.shape
    _norm_rope_ring[(T,)](x.contiguous(), w, torch.view_as_real(freqs), pos, ring, ring.shape[0], D, eps,
                          NP=rope_dim // 2, HALF=D // 2, num_warps=4)


# ----------------------------------------------------------------------------- attention
@triton.jit
def _attn_gather(RING, CKV, POS, IDX, KV, MASK, RING_N, NW, NK, D: tl.constexpr):
    """Grid (NW + NK, T): key row j of token t -- the window's (positions pos-NW+1..pos, from the ring) then
    the compressed top-k's (rows of CKV) -- and whether it is valid."""
    j = tl.program_id(0)
    t = tl.program_id(1)
    d = tl.arange(0, D)
    if j < NW:
        wp = tl.load(POS + t) - (NW - 1 - j)
        ok = wp >= 0
        v = tl.load(RING + (tl.maximum(wp, 0) % RING_N) * D + d)
    else:
        i = tl.load(IDX + t * NK + (j - NW))
        ok = i >= 0
        v = tl.load(CKV + tl.maximum(i, 0).to(tl.int64) * D + d)
    tl.store(KV + (t * (NW + NK) + j).to(tl.int64) * D + d, v)
    tl.store(MASK + t * (NW + NK) + j, ok.to(tl.int8))


@triton.jit
def _sink_softmax(S, MASK, SINK, P, H, N, scale, BN: tl.constexpr):
    """Grid (T * H,): decode_attn.decode_attention_bmm's softmax with the attention sink, one row."""
    r = tl.program_id(0)
    t = r // H
    h = r % H
    n = tl.arange(0, BN)
    m = n < N
    s = tl.load(S + r * N + n, mask=m, other=0.0).to(tl.float32) * scale
    ok = tl.load(MASK + t * N + n, mask=m, other=0) != 0
    s = tl.where(ok & m, s, float("-inf"))
    mx = tl.maximum(tl.max(s, axis=0), -1e30)
    e = tl.exp(s - mx)
    den = tl.sum(e, axis=0) + tl.exp(tl.load(SINK + h) - mx)
    tl.store(P + r * N + n, (e / den).to(P.dtype.element_ty), mask=m)


def attention(q, ring, pos, window: int, ckv, idx, sink, scale: float):
    """o [T, H, D] = sinked softmax attention of q over the window ring's last `window` positions and the
    compressed rows `idx` of ckv (idx None: the window only). One gather, two batched GEMMs on the tensor
    cores and one softmax kernel; decode_attention_bmm's math, except that P @ V is one GEMM over all keys
    (the reference rounds the window's half to fp16 before adding the compressed half)."""
    T, H, D = q.shape
    nk = 0 if idx is None else idx.shape[1]
    n = window + nk
    kv = torch.empty(T, n, D, dtype=q.dtype, device=q.device)
    mask = torch.empty(T, n, dtype=torch.int8, device=q.device)
    _attn_gather[(n, T)](ring, ring if ckv is None else ckv, pos, pos if idx is None else idx, kv, mask,
                         ring.shape[0], window, nk, D=D, num_warps=4)
    s = torch.bmm(q, kv.transpose(1, 2))
    p = torch.empty_like(s)
    _sink_softmax[(T * H,)](s, mask, sink, p, H, n, scale, BN=triton.next_power_of_2(n), num_warps=4)
    return torch.bmm(p, kv)


# ----------------------------------------------------------------------------- router
@triton.jit
def _router_part(Y, G, PART, D, NE, KS, BN: tl.constexpr, BK: tl.constexpr):
    """Grid (NE / BN, KS, T): fp32 dot products of the router rows [nb*BN, +BN) over K-slice ks."""
    nb = tl.program_id(0)
    ks = tl.program_id(1)
    t = tl.program_id(2)
    n = nb * BN + tl.arange(0, BN)
    acc = tl.zeros([BN], dtype=tl.float32)
    kc = D // KS
    for k0 in range(ks * kc, (ks + 1) * kc, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(Y + t * D + k).to(tl.float32)
        w = tl.load(G + n[:, None] * D + k[None, :])
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(PART + (t * KS + ks) * NE + n, acc)


@triton.jit
def _router_final(PART, BIAS, LUT, IDX, SLOT, WTS, NE, KS: tl.constexpr, route_scale,
                  TOPK: tl.constexpr, BE: tl.constexpr, BJ: tl.constexpr):
    """Grid (T,): scores = sqrt(softplus(logits)); top-k of scores + bias; weights = the chosen scores,
    normalised and scaled (sm70_decode._layer_a); also the chosen experts' bank slots, lut[idx]."""
    t = tl.program_id(0)
    e = tl.arange(0, BE)
    em = e < NE
    s = tl.zeros([BE], dtype=tl.float32)
    for k in tl.static_range(KS):
        s += tl.load(PART + (t * KS + k) * NE + e, mask=em, other=0.0)
    sp = tl.where(s > 20.0, s, libdevice.log1p(tl.exp(s)))  # F.softplus (beta 1, threshold 20)
    sc = tl.sqrt_rn(sp)
    biased = tl.where(em, sc + tl.load(BIAS + e, mask=em, other=0.0), float("-inf"))
    jl = tl.arange(0, BJ)
    wv = tl.zeros([BJ], dtype=tl.float32)
    for j in tl.static_range(TOPK):
        am = tl.argmax(biased, axis=0)
        wj = tl.sum(tl.where(e == am, sc, 0.0), axis=0)
        wv = tl.where(jl == j, wj, wv)
        tl.store(IDX + t * TOPK + j, am.to(tl.int64))
        tl.store(SLOT + t * TOPK + j, tl.load(LUT + am).to(SLOT.dtype.element_ty))
        biased = tl.where(e == am, float("-inf"), biased)
    wv = wv / (tl.sum(wv, axis=0) + 1e-20) * route_scale
    tl.store(WTS + t * TOPK + jl, wv, mask=jl < TOPK)


def router(y, gate_w, gate_bias, lut, topk: int, route_scale: float, idx=None, wts=None, slots=None):
    """The router of sm70_decode._layer_a for y [T, D] (fp16): -> (idx [T, k] int64, wts [T, k] fp32,
    slots [T, k] = lut[idx]). Two launches instead of fourteen."""
    T, D = y.shape
    NE = gate_w.shape[0]
    dev = y.device
    # 8 K slices x 8 rows: 384 programs instead of 96 for the 7.9 MB fp32 gate (tools/glue_tune.py, T = 1,
    # 2026-12-03: KS 4 / BN 16, 19.5 us -> KS 8 / BN 8, 13.1 us; 20 and 40 slices no better)
    KS, BN, BK = 8, 8, 128
    assert NE % BN == 0 and D % (KS * BK) == 0
    part = torch.empty(T, KS, NE, dtype=torch.float32, device=dev)
    idx = torch.empty(T, topk, dtype=torch.int64, device=dev) if idx is None else idx
    wts = torch.empty(T, topk, dtype=torch.float32, device=dev) if wts is None else wts
    slots = torch.empty(T, topk, dtype=lut.dtype, device=dev) if slots is None else slots
    _router_part[(NE // BN, KS, T)](y.contiguous(), gate_w, part, D, NE, KS, BN=BN, BK=BK, num_warps=4)
    _router_final[(T,)](part, gate_bias, lut, idx, slots, wts, NE, KS=KS, route_scale=route_scale, TOPK=topk,
                        BE=triton.next_power_of_2(NE), BJ=triton.next_power_of_2(topk), num_warps=4)
    return idx, wts, slots


# ----------------------------------------------------------------------------- MoE output
@triton.jit
def _moe_combine(PARTS, SH, OUT, TD, K: tl.constexpr, BN: tl.constexpr):
    """Grid (cdiv(T*D, BN),): out = fp32(fp16(sum_k parts[k])) + fp32(shared)."""
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    m = i < TD
    acc = tl.load(PARTS + i, mask=m, other=0.0)
    for k in tl.static_range(1, K):
        acc += tl.load(PARTS + k * TD + i, mask=m, other=0.0)
    r = acc.to(tl.float16).to(tl.float32) + tl.load(SH + i, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + i, r, mask=m)


def moe_combine(parts, shared, out):
    """The decoder's `out = routed.float() + shared.float()` with routed = parts.view(K, T, D).sum(0).to(fp16),
    in one launch: parts [K*T, D] fp32 (stq_moe_sm70's per-pair contract, pair k of every row first), shared
    [T, D] fp16, out [T, D] fp32. Measured in the decode step (2026-12-03): the torch version was a reduce, two
    dtype copies, an add and a copy into the buffer, ~25 us a layer."""
    T, D = shared.shape
    K = parts.shape[0] // T
    _moe_combine[(triton.cdiv(T * D, 1024),)](parts, shared, out, T * D, K=K, BN=1024, num_warps=4)
    return out


# ----------------------------------------------------------------------------- indexer: sort the top-k
@triton.jit
def _rank_sort(IDX, CLEN, OUT, N: tl.constexpr, BI: tl.constexpr, BJ: tl.constexpr):
    """Grid (N / BI, T). A row's indices are distinct, so rank(i) = #{j : idx[j] < idx[i]} is a permutation:
    out[t, rank(i)] = idx[t, i] is the row sorted ascending; indices >= clen[t] become -1 (they sort last)."""
    t = tl.program_id(1)
    a = tl.load(IDX + t * N + tl.program_id(0) * BI + tl.arange(0, BI))
    cnt = tl.zeros([BI], dtype=tl.int32)
    for j0 in range(0, N, BJ):
        b = tl.load(IDX + t * N + j0 + tl.arange(0, BJ))
        cnt += tl.sum((b[None, :] < a[:, None]).to(tl.int32), axis=1)
    cl = tl.load(CLEN + t)
    tl.store(OUT + t * N + cnt, tl.where(a < cl, a, -1).to(OUT.dtype.element_ty))


def sorted_topk_(idx, clen, out):
    """out = where(idx < clen, idx, -1) with idx sorted ascending per row: what sm70_decode._indexer did with
    .sort(dim=-1).values and torch.where. idx [T, N] distinct per row (top-k indices), N a power of two >= 16.
    Measured at N = 512 in a CUDA graph (2026-12-03): torch's sort + where 62 us; this kernel 16 us with 64 x 64
    blocks, 3.2 us with 16 rows against the whole row (32 programs, one pass)."""
    T, N = idx.shape
    assert N >= 16 and N & (N - 1) == 0 and idx.is_contiguous() and out.is_contiguous()
    _rank_sort[(N // 16, T)](idx, clen, out, N=N, BI=16, BJ=N, num_warps=4)
    return out


# ----------------------------------------------------------------------------- shared expert
@triton.jit
def _swiglu(G, U, H, N, limit, BN: tl.constexpr, CLAMP: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    m = i < N
    g = tl.load(G + i, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + i, mask=m, other=0.0).to(tl.float32)
    if CLAMP:
        u = tl.minimum(tl.maximum(u, -limit), limit)
        g = tl.minimum(g, limit)
    h = g / (1.0 + tl.exp(-g)) * u
    tl.store(H + i, h.to(H.dtype.element_ty), mask=m)


def expert_ffn(x, w1, w2, w3, limit: float):
    """R.expert_ffn for StqLinear banks: gate and up in x's dtype, SwiGLU (with the clamp) in one kernel,
    the result rounded to x's dtype for w2 -- as the reference."""
    g = w1.apply(x)
    u = w3.apply(x)
    h = torch.empty_like(g)
    n = g.numel()
    _swiglu[(triton.cdiv(n, 1024),)](g, u, h, n, float(limit), BN=1024, CLAMP=limit > 0, num_warps=4)
    return w2.apply(h)
