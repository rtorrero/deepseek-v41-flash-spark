"""test_decode_attn_sm70.py -- the sinked decode attention in fp16 on the card, synthetic inputs.

The shapes are the engine's (64 heads, head_dim 512, 128 window + 512 CSA2 keys, T = 1/5/6); the
reference is the fp32 torch path `decode_attention_ref` replaces. Prints the launch configs that
compile on this SM and their time.

Usage (on the V100 host):
    docker run --rm --gpus device=0 -v ~/Workspace/dsv41-sm70:/w -w /w \\
      geesegeesegeese/sglang-v100:latest python3 tools/test_decode_attn_sm70.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decode_attn as A  # noqa: E402

H, D = 64, 512
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def case(t: int, n: int, dtype: torch.dtype, seed: int = 0, masked_row: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(t, H, D, generator=g, device="cuda") * 0.5).to(dtype)
    kv = (torch.randn(t, n, D, generator=g, device="cuda") * 0.5).to(dtype)
    mask = torch.ones(t, n, dtype=torch.bool, device="cuda")
    mask[:, n // 3: n // 3 + 7] = False
    if masked_row:
        mask[0] = False
    sink = (torch.randn(H, generator=g, device="cuda") * 0.5).float()
    return q, kv, mask, sink


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def main() -> int:
    print(f"test_decode_attn_sm70.py on {torch.cuda.get_device_name()}\n")
    scale = D ** -0.5
    print("[1] fp16 against the fp32 reference")
    for t, n, lbl in ((6, 640, "verify"), (5, 133, "draft"), (1, 640, "single token")):
        q, kv, mask, sink = case(t, n, torch.float16)
        ref = A.decode_attention_ref(q, kv, mask, sink, scale)
        for sp in (1, 2, 4):
            try:
                got = A.decode_attention(q, kv, None, mask, sink, scale, split=sp, backend=A.AttnBackend.TRITON)
            except Exception as e:  # noqa: BLE001 - the failure is the finding
                msg = str(e)
                check(f"T={t} n={n} split={sp} ({lbl}) compiles", False, f"{type(e).__name__}: {msg[-300:]}")
                continue
            check(f"T={t} n={n} split={sp} ({lbl})", got.dtype == torch.float16 and rel(got, ref) < 2e-3,
                  f"rel {rel(got, ref):.2e}")

    for be in A.AttnBackend:
        print(f"  -- {be} --")
        for t, n in ((6, 640), (5, 133), (1, 640)):
            q, kv, mask, sink = case(t, n, torch.float16, seed=t)
            e = rel(A.decode_attention(q, kv, None, mask, sink, scale, backend=be),
                    A.decode_attention_ref(q, kv, mask, sink, scale))
            check(f"{be} T={t} n={n}", e < 2e-3, f"rel {e:.2e}")
        q, kv, mask, sink = case(6, 640, torch.float16, seed=3, masked_row=True)
        got = A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
        check(f"{be}: an all-masked row is zero and the rest finite",
              bool(got[0].eq(0).all()) and bool(got.isfinite().all()))

        q, kv, mask, sink = case(6, 640, torch.float16, seed=5)
        one = A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
        got = A.decode_attention(q, kv[:, :128].contiguous(), kv[:, 128:].contiguous(), mask, sink, scale,
                                 backend=be)
        e = rel(got, one)
        check(f"{be}: two key segments match one", e < 1e-3, f"rel {e:.2e}")
        win = kv[0, :128][None].expand(6, -1, -1)
        e = rel(A.decode_attention(q, win, kv[:, 128:], mask, sink, scale, backend=be),
                A.decode_attention_ref(q, torch.cat([win, kv[:, 128:]], 1), mask, sink, scale))
        check(f"{be}: stride-0 broadcast window", e < 2e-3, f"rel {e:.2e}")

        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            out_g = A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
        graph.replay()
        torch.cuda.synchronize()
        check(f"{be}: captures and replays in a CUDA graph", torch.equal(out_g, one))
        for t in (1, 6):
            q, kv, mask, sink = case(t, 640, torch.float16)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
            torch.cuda.current_stream().wait_stream(side)
            with torch.cuda.graph(graph):
                A.decode_attention(q, kv, None, mask, sink, scale, backend=be)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                graph.replay()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / 100 * 1e6
            print(f"       {be} T={t} n=640 graph replay: {us:6.1f} us per layer, {us * 40 / 1e3:.2f} ms per step")
    print(f"  default on this card: {A.default_attn_backend()}")

    print("\n[2] Triton launch configs, T=6 n=640 (block_n x split)")
    q, kv, mask, sink = case(6, 640, torch.float16)
    best = None
    for bn in (16, 32, 64):
        for sp in (1, 2, 4, 8):
            try:
                fn = lambda: A.decode_attention(q, kv, None, mask, sink, scale, split=sp, block_n=bn,  # noqa: E731
                                                backend=A.AttnBackend.TRITON)
                fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(50):
                    fn()
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) / 50 * 1e6
            except Exception as e:  # noqa: BLE001
                print(f"  block_n={bn:3d} split={sp}: {type(e).__name__}")
                continue
            print(f"  block_n={bn:3d} split={sp}: {us:7.1f} us")
            if best is None or us < best[0]:
                best = (us, bn, sp)
    if best:
        print(f"  best: block_n={best[1]} split={best[2]} at {best[0]:.1f} us per layer, "
              f"{best[0] * 40 / 1e3:.2f} ms per 40-layer step")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
