"""test_fp8_linear_sm70.py -- the sm70 fp8 dense kernels on the real card, synthetic weights.

Checks the e4m3 bit decode on every code, the plain and grouped projections against the fp32
dequantised reference at decode row counts, CUDA graph capture, and prints GB/s of fp8 read.

Usage (on the V100 host):
    docker run --rm --gpus device=0 -v ~/Workspace/dsv41-sm70:/w -w /w \
      geesegeesegeese/sglang-v100:latest python3 tools/test_fp8_linear_sm70.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fp8_linear import FP8GroupedWeight  # noqa: E402
from fp8_linear import FP8Weight  # noqa: E402
from fp8_linear import quantize_to_fp8  # noqa: E402
from fp8_linear_sm70 import fp8_grouped_linear_sm70  # noqa: E402
from fp8_linear_sm70 import fp8_linear_sm70  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def timed(fn, reps: int = 50) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main() -> int:
    dev = torch.device("cuda")
    print(f"test_fp8_linear_sm70.py on {torch.cuda.get_device_name()}\n")
    g = torch.Generator(device=dev).manual_seed(1)

    print("[1] every e4m3 code decodes exactly")
    codes = torch.arange(256, dtype=torch.uint8, device=dev)
    finite = codes[(codes & 0x7F) != 0x7F]  # 0x7F/0xFF are NaN in e4m3fn
    k_all = (finite.numel() // 32) * 32
    w = finite[:k_all].repeat(32, 1).contiguous().view(torch.float8_e4m3fn)
    W = FP8Weight(w, torch.full((1, k_all // 32), 127, dtype=torch.uint8, device=dev))
    eye = torch.eye(k_all, dtype=torch.float16, device=dev)
    got = torch.cat([fp8_linear_sm70(eye[k0:k0 + 32], W) for k0 in range(0, k_all, 32)]).float()
    ref = eye.float() @ W.dequant().float().T
    check(f"{k_all} codes equal torch's e4m3 -> fp32", torch.equal(got, ref),
          f"max abs diff {float((got - ref).abs().max()):.3e}")

    print("\n[2] plain projection vs fp32 dequant reference")
    for N, K in ((4096, 5120), (5120, 4096), (2304, 5120), (1024, 5120)):
        Wq = quantize_to_fp8(torch.randn(N, K, generator=g, device=dev) * 0.02)
        Wf = Wq.dequant().float()
        for T in (1, 2, 4, 6, 16):
            x = (torch.randn(T, K, generator=g, device=dev)).to(torch.float16)
            e = rel(fp8_linear_sm70(x, Wq), x.float() @ Wf.T)
            check(f"N={N} K={K} T={T}", e < 2e-3, f"rel {e:.2e}")

    print("\n[3] grouped projection (wo_a shape)")
    G, R, K = 8, 1024, 4096
    Wg = quantize_to_fp8(torch.randn(G * R, K, generator=g, device=dev) * 0.02)
    WG = FP8GroupedWeight(Wg.w, Wg.s, G, R)
    for T in (1, 4, 6):
        x = torch.randn(T, G, K, generator=g, device=dev).to(torch.float16)
        ref = torch.einsum("tgk,grk->tgr", x.float(), WG.dequant().float())
        e = rel(fp8_grouped_linear_sm70(x, WG), ref)
        check(f"G={G} R={R} K={K} T={T}", e < 2e-3, f"rel {e:.2e}")

    print("\n[4] CUDA graph")
    Wq = quantize_to_fp8(torch.randn(4096, 5120, generator=g, device=dev) * 0.02)
    x = torch.randn(1, 5120, generator=g, device=dev).to(torch.float16)
    out = fp8_linear_sm70(x, Wq)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = fp8_linear_sm70(x, Wq)
    graph.replay()
    torch.cuda.synchronize()
    check("captures and replays", torch.equal(out, out_g))

    print("\n[5] speed (GB/s of fp8 weights read)")
    for N, K in ((4096, 5120), (32768, 1024), (5120, 8192)):
        Wq = quantize_to_fp8(torch.randn(N, K, generator=g, device=dev) * 0.02)
        Wb = Wq.dequant().half()
        row = []
        for T in (1, 4, 8):
            x = torch.randn(T, K, generator=g, device=dev).to(torch.float16)
            dt = timed(lambda: fp8_linear_sm70(x, Wq))
            dtb = timed(lambda: torch.nn.functional.linear(x, Wb))
            row.append(
                f"T={T}: {dt * 1e6:6.1f} us {N * K / dt / 1e9:5.0f} GB/s (fp16 cuBLAS {N * K * 2 / dtb / 1e9:4.0f} GB/s)"
            )
        print(f"  N={N:5d} K={K:5d}  " + " | ".join(row))

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
