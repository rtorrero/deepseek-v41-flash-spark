"""test_cb3_sm70.py -- the CB3 kernels against the FP4 kernels on the same, codebook-simulated weights.

An FP4 arena re-quantized in place by CodebookSim(3) and a CB3 arena converted from the original
FP4 bytes must compute the same MoE output; then the CB3 kernel's speed against FP4's.
"""

from __future__ import annotations

import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
sys.path.insert(0, os.path.join(HERE, ".."))

import cb3_sm70 as C3  # noqa: E402
import fp4_moe_sm70 as S  # noqa: E402
import test_fp4_moe_sm70 as T4  # noqa: E402
from engine.codebook_sim import CodebookSim  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def main() -> int:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5)
    n = 24
    fp4 = T4.build_arena(n, dev, gen)
    sim = CodebookSim(3, str(dev))
    cb3 = C3.CB3Arena(n, dev)
    for s in range(n):
        cb3.load_fp4(s, sim, fp4.w1[s], fp4.s1[s], fp4.w2[s], fp4.s2[s], fp4.w3[s], fp4.s3[s])
        sim.requant_slot(fp4, s)  # the FP4 arena now holds the same values as the CB3 one
    check("bytes per expert", cb3.bytes_per_slot == 14_454_784, str(cb3.bytes_per_slot))
    import v41_ref as R
    R.act_qdq_fp8 = lambda t, block=32: t.to(R.CDT)  # as engine/model.Model sets it: no fake fp8 activations
    for name in ("w1", "w2", "w3"):
        ref = R.dequant_fp4_packed(getattr(fp4, name)[3], getattr(fp4, f"s{name[1]}")[3]).float()
        e = float((cb3.dequant(3, name, torch.float32) - ref).abs().max())
        check(f"{name}: CB3 dequant equals the simulated FP4 values", e == 0.0, f"max abs {e:.2e}")
    for T in (1, 2, 6):
        x = (torch.randn(T, C3.DIM, generator=gen, device=dev) * 0.5).half()
        sl, w = T4.routing(T, T4.TOPK, n, gen, dev)
        sl[0, 0] = -1 if T > 1 else sl[0, 0]
        a = S.moe_forward_sm70_cuda(x, sl, w, fp4)
        b = C3.moe_forward_sm70_cb3(x, sl, w, cb3)
        e = float((a.float() - b.float()).norm() / a.float().norm())
        check(f"T={T}: CB3 kernel == FP4 kernel on the same values", e < 1e-6, f"rel {e:.2e}")
        p = C3.moe_forward_cb3_prefill(x, sl, w, cb3)
        e = float((p.float() - b.float()).norm() / b.float().norm())
        check(f"T={T}: prefill path agrees", e < 2e-3, f"rel {e:.2e}")
    graph = torch.cuda.CUDAGraph()
    x = (torch.randn(1, C3.DIM, generator=gen, device=dev) * 0.5).half()
    sl, w = T4.routing(1, T4.TOPK, n, gen, dev)
    out = C3.moe_forward_sm70_cb3(x, sl, w, cb3)
    with torch.cuda.graph(graph):
        out_g = C3.moe_forward_sm70_cb3(x, sl, w, cb3)
    graph.replay()
    torch.cuda.synchronize()
    check("captures in a CUDA graph", torch.equal(out, out_g))

    print("\n  speed, T=1 (6 distinct experts) and T=6:")
    for T in (1, 6):
        x = (torch.randn(T, C3.DIM, generator=gen, device=dev) * 0.5).half()
        sl, w = T4.routing(T, T4.TOPK, n, gen, dev)
        nd = int(torch.unique(sl).numel())
        for label, fn, nbytes in (("FP4", lambda: S.moe_forward_sm70_cuda(x, sl, w, fp4), fp4.bytes_per_slot),
                                  ("CB3", lambda: C3.moe_forward_sm70_cb3(x, sl, w, cb3), cb3.bytes_per_slot)):
            ms = T4.timed(fn, 30) * 1e3
            print(f"    T={T} {label}: {ms:6.3f} ms  {nd * nbytes / ms / 1e6:6.1f} GB/s  "
                  f"{nd / ms:6.1f} experts/ms")
    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
