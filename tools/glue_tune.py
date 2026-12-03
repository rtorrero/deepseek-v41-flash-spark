"""glue_tune.py -- launch configurations of engine/glue_sm70.py's latency-bound kernels at T = 1, in CUDA graphs.

    python3 tools/glue_tune.py

Each variant's output is compared with the shipped configuration's (only summation order may differ).
"""
import os
import sys

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from engine import glue_sm70 as G  # noqa: E402


def graph_us(fn, reps=40):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (5 * reps)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def main():
    torch.manual_seed(0)
    dev = "cuda"
    T, D, HC, iters, eps = 1, 5120, 4, 20, 1e-6
    h = torch.randn(T, HC, D, device=dev) * 3e3
    fn = torch.randn(24, HC * D, device=dev) * 0.02
    scale = torch.tensor([0.7, 1.3, 0.9], device=dev)
    base = torch.randn(24, device=dev)
    K = HC * D
    mix, nm = 24, 32

    print("== hc_mix part (grid nch x T)")
    ref_part = None
    for bk in (64, 128, 256, 512):
        for nw in (2, 4, 8):
            nch = triton.cdiv(K, bk)
            part = torch.empty(T, nch, nm, device=dev)
            f = lambda: G._hc_mix_part[(nch, T)](h, fn, part, K, nch, MIX=mix, NM=nm, BK=bk, num_warps=nw)
            us = graph_us(f)
            tot = part.sum(1)
            if ref_part is None:
                ref_part = tot.clone()
            print(f"  BK={bk:4d} nch={nch:4d} warps={nw}: {us:6.2f} us  rel {rel(tot, ref_part):.1e}", flush=True)

    print("== hc_mix final (one program)")
    for bk in (128, 256):
        nch = triton.cdiv(K, bk)
        part = torch.empty(T, nch, nm, device=dev)
        G._hc_mix_part[(nch, T)](h, fn, part, K, nch, MIX=mix, NM=nm, BK=bk, num_warps=4)
        outs = {}
        for nw in (1, 2, 4):
            mixes = torch.empty(T, nm, device=dev)
            pre, post, comb = (torch.empty(T, HC, device=dev), torch.empty(T, HC, device=dev),
                               torch.empty(T, HC, HC, device=dev))
            f = lambda: G._hc_mix_final[(T,)](part, scale, base, mixes, pre, post, comb, K, nch, eps, iters=iters,
                                               eps=eps, HC=HC, MIX=mix, NM=nm, BC=triton.next_power_of_2(nch),
                                               num_warps=nw)
            us = graph_us(f)
            outs[nw] = comb.clone()
            print(f"  BK={bk} warps={nw}: {us:6.2f} us  comb rel vs 4 warps "
                  f"{rel(comb, outs.get(4, comb)) if 4 in outs else 0:.1e}", flush=True)

    print("== hc_pre_norm (grid T)")
    pre = torch.rand(T, HC, device=dev)
    w = (torch.rand(D, device=dev) + 0.5).half()
    ref = None
    for nw in (4, 8, 16, 32):
        y = torch.empty(T, D, dtype=torch.float16, device=dev)
        f = lambda: G._hc_pre_norm[(T,)](h, pre, w, y, D, eps, HC=HC, BD=triton.next_power_of_2(D), num_warps=nw)
        us = graph_us(f)
        ref = y.clone() if ref is None else ref
        print(f"  warps={nw:2d}: {us:6.2f} us  rel {rel(y, ref):.1e}", flush=True)

    print("== hc_post")
    post = torch.rand(T, HC, device=dev)
    comb = torch.rand(T, HC, HC, device=dev)
    y16 = (torch.randn(T, D, device=dev) * 50).half()
    for bd in (256, 512, 1024):
        for nw in (2, 4, 8):
            o = torch.empty_like(h)
            f = lambda: G._hc_post[(triton.cdiv(D, bd), T)](y16, h, post, comb, o, D, HC=HC, BD=bd,
                                                             ROUND=False, num_warps=nw)
            try:
                us = graph_us(f)
            except Exception as e:  # noqa: BLE001
                print(f"  BD={bd} warps={nw}: {type(e).__name__}")
                continue
            print(f"  BD={bd:4d} warps={nw}: {us:6.2f} us", flush=True)

    print("== router part (grid NE/BN x KS x T)")
    y = torch.randn(T, D, device=dev).half()
    gw = torch.randn(384, D, device=dev) * 0.01
    NE = 384
    ref = None
    for ks in (4, 8, 16, 20, 40):
        for bn, bk in ((16, 128), (8, 128), (16, 64), (32, 64)):
            if D % (ks * bk):
                continue
            for nw in (2, 4):
                part = torch.empty(T, ks, NE, device=dev)
                f = lambda: G._router_part[(NE // bn, ks, T)](y, gw, part, D, NE, ks, BN=bn, BK=bk, num_warps=nw)
                us = graph_us(f)
                tot = part.sum(1)
                ref = tot.clone() if ref is None else ref
                print(f"  KS={ks:2d} BN={bn:2d} BK={bk:3d} warps={nw}: {us:6.2f} us  rel {rel(tot, ref):.1e}",
                      flush=True)

    print("== router final (one program)")
    gb = torch.randn(384, device=dev) * 0.1
    lut = torch.randperm(384, device=dev) + 1000
    for ks in (4, 16):
        part = torch.empty(T, ks, NE, device=dev)
        G._router_part[(NE // 16, ks, T)](y, gw, part, D, NE, ks, BN=16, BK=64 if ks == 16 else 128, num_warps=4)
        res = {}
        for nw in (1, 2, 4):
            idx = torch.empty(T, 6, dtype=torch.int64, device=dev)
            wts = torch.empty(T, 6, device=dev)
            slots = torch.empty(T, 6, dtype=lut.dtype, device=dev)
            f = lambda: G._router_final[(T,)](part, gb, lut, idx, slots, wts, NE, KS=ks, route_scale=1.5, TOPK=6,
                                              BE=512, BJ=8, num_warps=nw)
            us = graph_us(f)
            res[nw] = idx.clone()
            print(f"  KS={ks:2d} warps={nw}: {us:6.2f} us  same idx as 1 warp {bool((idx == res[1]).all())}",
                  flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
