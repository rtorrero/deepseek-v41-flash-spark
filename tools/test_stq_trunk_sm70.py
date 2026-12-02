"""test_stq_trunk_sm70.py -- the SPEC1 trunk kernels (stq_trunk_sm70_cuda.cu) on the real card.

  [1] Every 15-bit codeword at a spread of rates (16 .. 128), bit-exact against tools/stq_spec1.py.
  [2] Whole tiles through the GEMV's tap/placement code, every even rate 16..128, bit-exact.
  [3] With --pack: layer 0's real trunk linears (wq_a, wq_b, wkv, the 8-group wo_a, wo_b, shared w1/w2/w3)
      against the float64 oracle at T = 1 and T = 3, and the head (n = 96) on its first 1024 outputs.
  [4] Cost: the whole layer-0 trunk at T = 1 and T = 6, and the head.

Usage (V100 host): as tools/test_stq_moe_sm70.py, with tools/test_stq_trunk_sm70.py [--pack /pack].
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_pair1 as P  # noqa: E402
import stq_spec1 as S  # noqa: E402
import stq_trunk_sm70 as T  # noqa: E402

DEV = "cuda"
failures = checks = 0
LINEARS = ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
           "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")


def check(ok: bool, what: str) -> None:
    global failures, checks
    checks += 1
    failures += 0 if ok else 1
    print(f"  {'PASS' if ok else 'FAIL'}  {what}", flush=True)


def rel(got, want) -> float:
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-30))


def test_codewords() -> None:
    print("[1] every 15-bit codeword")
    out = torch.empty(1 << 15, dtype=torch.float16, device=DEV)
    rates = (16, 24, 32, 48, 64, 80, 96, 112, 128)
    bad = []
    for n in rates:
        T.ext().decode_codewords(n, out)
        if not np.array_equal(out.cpu().numpy().view(np.uint16), S.decode_all_codewords(n)):
            bad.append(n)
    check(not bad, f"rates {rates} bit-exact" + (f" -- bad at {bad}" if bad else ""))


def test_tiles(rng) -> None:
    print("[2] whole tiles, every even rate 16..128")
    bad = []
    for n in S.RATES:
        tiles = rng.integers(0, 1 << 16, (48, n)).astype(np.uint16)
        out = torch.empty((len(tiles), 256), dtype=torch.float16, device=DEV)
        T.ext().decode_tiles(torch.from_numpy(tiles.view(np.int16).copy()).to(DEV), n, S.WINDOW, out)
        want = S.decode_tiles(tiles, n).reshape(len(tiles), 256).view(np.uint16)
        if not np.array_equal(out.cpu().numpy().view(np.uint16), want):
            bad.append(n)
    check(not bad, f"{len(S.RATES)} rates x 48 tiles bit-exact" + (f" -- bad at {bad}" if bad else ""))


def oracle(x, tr, suh, svh):
    """float64 reference for a possibly grouped bank on rows x [T, G*K]."""
    if tr.ndim == 3:
        return S.project_f64(x, tr, suh, svh, tr.shape[-1])
    K = tr.shape[1] * 16
    return np.concatenate([S.project_f64(x[:, g * K:(g + 1) * K], tr[g], suh[g], svh[g], tr.shape[-1])
                           for g in range(tr.shape[0])], axis=1)


def test_real(pack, rng):
    print("[3] layer-0 trunk linears and the head vs float64")
    st = P.SafeTensors(os.path.join(pack, "model-trunk-00.safetensors"))
    lins = {}
    for base in LINEARS:
        name = f"layers.0.{base}"
        tr, suh, svh = st.get(name + ".trellis"), st.get(name + ".suh"), st.get(name + ".svh")
        lin = T.StqLinear(tr, suh, svh, DEV)
        lins[base] = lin
        for rows in (1, 3):
            x = rng.standard_normal((rows, lin.groups * lin.d_in)).astype(np.float16).astype(np.float32)
            got = lin(torch.from_numpy(x).half().to(DEV), out_dtype=torch.float32).cpu().numpy()
            r = rel(got, oracle(x, tr, suh, svh))
            check(r < 3e-3, f"{base:22s} n={lin.n} G={lin.groups} {lin.d_in}->{lin.d_out} T={rows}: rel {r:.1e}")
    g = P.SafeTensors(os.path.join(pack, "model-globals.safetensors"))
    tr, suh, svh = g.get("head.trellis"), g.get("head.suh"), g.get("head.svh")
    head = T.StqLinear(tr, suh, svh, DEV)
    x = rng.standard_normal((2, 5120)).astype(np.float16).astype(np.float32)
    got = head(torch.from_numpy(x).half().to(DEV), out_dtype=torch.float32).cpu().numpy()[:, :1024]
    want = S.project_f64(x, np.ascontiguousarray(tr[:, :64]), suh, svh[:1024], tr.shape[-1])
    r = rel(got, want)
    check(r < 3e-3, f"head n={head.n} 5120->{head.d_out}, first 1024 logits, T=2: rel {r:.1e}")
    return lins, head


def test_prefill(lins, rng):
    print("[5] the prefill path (dense decode once + cuBLAS) vs the GEMV, and its cost")
    worst = 0.0
    for base, lin in lins.items():
        x = torch.randn((64, lin.groups * lin.d_in), device=DEV).half()
        ref = torch.cat([lin.forward(x[i:i + 8], out_dtype=torch.float32) for i in range(0, 64, 8)])
        got = lin.prefill(x, out_dtype=torch.float32)
        worst = max(worst, float((got - ref).norm() / ref.norm()))
    check(worst < 2e-3, f"8 layer-0 linears, T=64: worst rel {worst:.1e} against the GEMV")
    for T in (128, 512):
        xs = {b: torch.randn((T, l.groups * l.d_in), device=DEV).half() for b, l in lins.items()}
        for b, l in lins.items():
            l.apply(xs[b])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for b, l in lins.items():
            l.apply(xs[b])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        print(f"      layer-0 trunk, T={T}: {ms:.1f} ms ({T / ms * 1e3:.0f} tok/s for one layer's trunk)", flush=True)


def bench(lins, head):
    print("[4] cost (GPU time per call, CUDA events)")
    total = sum(l.nbytes for l in lins.values())
    for rows in (1, 6):
        xs = {b: torch.randn((rows, l.groups * l.d_in), device=DEV).half() for b, l in lins.items()}
        for _ in range(3):
            for b, l in lins.items():
                l(xs[b])
        torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        ts = []
        for _ in range(20):
            ev[0].record()
            for b, l in lins.items():
                l(xs[b])
            ev[1].record()
            torch.cuda.synchronize()
            ts.append(ev[0].elapsed_time(ev[1]))
        ms = statistics.median(ts)
        print(f"      layer-0 trunk, 8 linears, {total / 1e6:.0f} MB, T={rows}: {ms:.3f} ms ({total / ms / 1e6:.0f} GB/s)")
    xh = torch.randn((1, 5120), device=DEV).half()
    head(xh)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        head(xh)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1e3
    print(f"      head, {head.nbytes / 1e6:.0f} MB, T=1: {ms:.3f} ms ({head.nbytes / ms / 1e6:.0f} GB/s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    args = ap.parse_args()
    print(f"device {torch.cuda.get_device_name()}")
    t0 = time.time()
    T.ext()
    print(f"extension built/loaded in {time.time() - t0:.1f} s")
    rng = np.random.default_rng(0x7F)
    test_codewords()
    test_tiles(rng)
    if args.pack:
        lins, head = test_real(args.pack, rng)
        bench(lins, head)
        test_prefill(lins, rng)
    print(f"\n{checks - failures}/{checks} checks passed; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
