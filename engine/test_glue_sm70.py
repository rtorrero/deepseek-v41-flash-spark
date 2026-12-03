"""test_glue_sm70.py -- engine/glue_sm70.py against the reference functions it replaces (one GPU).

    python3 engine/test_glue_sm70.py

Random inputs at the decode step's shapes (T = 1 and T = 7). Prints the largest relative difference of each
output; the fused kernels only change summation order, so differences are a few fp32 / fp16 ulps.
"""

import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import v41_ref as R  # noqa: E402
from decode_attn import decode_attention_bmm  # noqa: E402
from engine import glue_sm70 as G  # noqa: E402
from engine.fastdecode import _fp32_lin  # noqa: E402
from engine.hc_sinkhorn import hc_split_sinkhorn  # noqa: E402

FAILS = []


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def check(name, a, b, tol):
    r = rel(a, b)
    ok = r <= tol
    if not ok:
        FAILS.append(name)
    print(f"  {'ok ' if ok else 'BAD'} {name:42s} rel {r:.2e} (max |d| {float((a.float() - b.float()).abs().max()):.2e})")


def main():
    torch.manual_seed(0)
    dev = "cuda"
    D, HC, H, HD, RD = 5120, 4, 64, 512, 64
    eps, hc_eps, iters = 1e-6, 1e-6, 20
    for T in (1, 7):
        print(f"T = {T}")
        h = torch.randn(T, HC, D, device=dev) * 3e3  # decoder streams reach 1e3..1e5
        fn = torch.randn(24, HC * D, device=dev) * 0.02
        scale = torch.tensor([0.7, 1.3, 0.9], device=dev)
        base = torch.randn(24, device=dev)
        # HC mixes
        xb = h.flatten(1)
        rs = torch.rsqrt(xb.square().mean(-1, keepdim=True) + eps)
        ref = hc_split_sinkhorn(_fp32_lin(xb, fn) * rs, scale, base, HC, iters, hc_eps)
        got = G.hc_mix(h, fn, scale, base, HC, iters, hc_eps, eps)
        for nm, a, b in zip(("pre", "post", "comb"), got, ref):
            check(f"hc_mix {nm}", a, b, 1e-5)
        pre, post, comb = ref
        # hc_pre + norm
        w = (torch.rand(D, device=dev) + 0.5).half()
        check("hc_pre_norm", G.hc_pre_norm(h, pre, w, eps), R.rmsnorm(R.hc_pre(h, pre), w, eps), 2e-3)
        # hc_post, fp16 and fp32 sublayer output, out of place and in place
        y16 = (torch.randn(T, D, device=dev) * 50).half()
        check("hc_post fp16", G.hc_post(y16, h, post, comb), R.hc_post(y16, h, post, comb), 1e-6)
        y32 = torch.randn(T, D, device=dev) * 50
        hh = h.clone()
        refp = R.hc_post(y32.to(R.CDT), h, post, comb)
        G.hc_post(y32, hh, post, comb, out=hh)
        check("hc_post fp32 rounded, in place", hh, refp, 1e-6)
        # rmsnorm (q_norm on wq_a's output)
        x = (torch.randn(T, 1280, device=dev) * 4).half()
        wq = (torch.rand(1280, device=dev) + 0.5).half()
        check("rmsnorm", G.rmsnorm(x, wq, eps), R.rmsnorm(x, wq, eps), 2e-3)
        # RoPE on q heads, forward and inverse
        fc = R.precompute_freqs_cis(RD, 8192, 65536, 160000.0, 16.0, 32, 1, dev)
        pos = torch.randint(0, 8000, (T,), device=dev)
        fq = fc[pos]
        q = (torch.randn(T, H, HD, device=dev)).half()
        refq = torch.cat([q[..., :-RD], R.apply_rotary(q[..., -RD:], fq)], dim=-1)
        q2 = q.clone()
        G.rope_(q2, fq, RD)
        check("rope q", q2, refq, 1e-3)
        refi = torch.cat([q[..., :-RD], R.apply_rotary(q[..., -RD:], fq, inverse=True)], dim=-1)
        q3 = q.clone()
        G.rope_(q3, fq, RD, inverse=True)
        check("rope inverse", q3, refi, 1e-3)
        # kv: norm + rope into the ring
        kvl = (torch.randn(T, HD, device=dev) * 2).half()
        wkv = (torch.rand(HD, device=dev) + 0.5).half()
        ring = torch.zeros(256, HD, device=dev, dtype=torch.float16)
        G.norm_rope_ring(kvl, wkv, eps, fq, RD, pos, ring)
        kn = R.rmsnorm(kvl, wkv, eps)
        refkv = torch.cat([kn[..., :-RD], R.apply_rotary(kn[..., -RD:], fq)], dim=-1)
        check("norm_rope_ring", ring[pos % 256], refkv, 1e-3)
        # attention over the window ring + compressed top-k
        ring = (torch.randn(256, HD, device=dev)).half()
        ckv = (torch.randn(9000, HD, device=dev)).half()
        nk = 512
        idx = torch.stack([torch.sort(torch.randperm(8000, device=dev)[:nk]).values for _ in range(T)])
        idx[:, :7] = -1  # a few invalid slots, as early in a sequence
        pos = torch.full((T,), 4000, device=dev) + torch.arange(T, device=dev)
        win_off = torch.arange(127, -1, -1, device=dev)
        wpos = pos[:, None] - win_off[None, :]
        kv1 = ring[wpos.clamp_min(0) % 256]
        kv2 = ckv[idx.clamp_min(0)]
        mask = torch.cat([wpos >= 0, idx >= 0], dim=1)
        sink = torch.randn(H, device=dev)
        q = (torch.randn(T, H, HD, device=dev) * 0.5).half()
        ref_o = decode_attention_bmm(q, kv1, kv2, mask, sink, HD ** -0.5)
        check("attention (window + compressed)", G.attention(q, ring, pos, 128, ckv, idx, sink, HD ** -0.5), ref_o, 2e-3)
        pos0 = torch.full((T,), 50, device=dev)  # a window that is not full yet, no compressed keys
        wpos = pos0[:, None] - win_off[None, :]
        ref_o = decode_attention_bmm(q, ring[wpos.clamp_min(0) % 256], None, wpos >= 0, sink, HD ** -0.5)
        check("attention (window only, partly empty)", G.attention(q, ring, pos0, 128, None, None, sink, HD ** -0.5),
              ref_o, 2e-3)
        # router
        y = (torch.randn(T, D, device=dev)).half()
        gw = torch.randn(384, D, device=dev) * 0.01
        gb = torch.randn(384, device=dev) * 0.1
        lut = torch.randperm(384, device=dev) + 1000
        scores = F.softplus(R.mm(y.float(), gw)).sqrt()
        ridx = (scores + gb).topk(6, dim=-1)[1]
        rw = scores.gather(1, ridx)
        rw = rw / (rw.sum(dim=-1, keepdim=True) + 1e-20) * 1.5
        gi, gwts, gsl = G.router(y, gw, gb, lut, 6, 1.5)
        same = bool((gi == ridx).all())
        print(f"  {'ok ' if same else 'BAD'} router top-6 identical (in order)  {same}")
        if not same:
            FAILS.append("router idx")
        check("router weights", gwts, rw, 1e-5)
        check("router slots", gsl.float(), lut[ridx].float(), 0)
        # SwiGLU with the clamp
        g = (torch.randn(T, 2304, device=dev) * 6).half()
        u = (torch.randn(T, 2304, device=dev) * 6).half()
        out = torch.empty_like(g)
        G._swiglu[(3 * T,)](g, u, out, g.numel(), 10.0, BN=1024, CLAMP=True)
        gf, uf = g.float().clamp(max=10.0), u.float().clamp(-10.0, 10.0)
        check("swiglu", out, (F.silu(gf) * uf).half(), 2e-3)
        # the MoE output: routed parts summed and rounded to fp16, plus the shared expert, in fp32
        K = 6
        parts = torch.randn(K * T, D, device=dev) * 20
        shared = (torch.randn(T, D, device=dev) * 20).half()
        out = torch.empty(T, D, device=dev)
        refm = parts.view(K, T, D).sum(dim=0).to(torch.float16).float() + shared.float()
        check("moe_combine", G.moe_combine(parts, shared, out), refm, 1e-3)
        # the indexer's top-k, sorted, past compress_lens masked
        N = 512
        for clen_v in (300, 4000):
            sc = torch.randn(T, 8193, device=dev)
            top = sc.topk(N, dim=-1, sorted=False).indices
            clen = torch.full((T,), clen_v, dtype=torch.long, device=dev)
            srt = top.sort(dim=-1).values
            want = torch.where(srt < clen[:, None], srt, torch.full_like(srt, -1))
            got = G.sorted_topk_(top, clen, torch.empty_like(top))
            same = bool((got == want).all())
            print(f"  {'ok ' if same else 'BAD'} sorted_topk_ identical (compress_lens {clen_v})  {same}")
            if not same:
                FAILS.append(f"sorted_topk_ {clen_v}")
    print("FAIL: " + ", ".join(FAILS) if FAILS else "all ok")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
