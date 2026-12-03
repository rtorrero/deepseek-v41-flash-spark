"""trunk_sweep.py -- one layer's trunk linears at T = 1 (and 7), each K split S, timed in CUDA graphs.

    python3 tools/trunk_sweep.py --pack /mnt/12tb/dsv41-loop/stq-1.75bpw [--layer 30]

Prints per linear: shape, rate, warps launched, time per S, weights/s; then the layer total at the
current default splits and at the best S per linear.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stq_pair1 as P  # noqa: E402
import stq_trunk_sm70 as T  # noqa: E402

LINEARS = ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
           "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")
SPLITS = (1, 2, 4, 8, 16, 32, 64)


def graph_us(fn, reps=50):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 7])
    args = ap.parse_args()
    dev = "cuda:0"
    st = P.SafeTensors(os.path.join(args.pack, f"model-trunk-{args.layer:02d}.safetensors"))
    lins = {b: T.StqLinear.from_pack(st, f"layers.{args.layer}.{b}", dev) for b in LINEARS}
    for rows in args.rows:
        print(f"\n== T = {rows}", flush=True)
        tot_def, tot_best = 0.0, 0.0
        for b, l in lins.items():
            x = torch.randn((rows, l.groups * l.d_in), device=dev).half()
            G, K, N = l.groups, l.d_in, l.d_out
            res = {}
            for S in sorted(set(SPLITS) | {l.splits}):
                if K // 16 < S:
                    continue
                xt = torch.empty((G, rows, K), dtype=torch.float16, device=dev)
                part = torch.empty(S * G * rows * N, dtype=torch.float32, device=dev)
                y = torch.empty((rows, G * N), dtype=torch.float16, device=dev)
                res[S] = graph_us(lambda: T.ext().linear_stq(x, l.trellis, l.suh, l.svh, l.window, xt, part, y, S))
            best = min(res, key=res.get)
            tot_def += res[l.splits]
            tot_best += res[best]
            w = G * K * N
            warps = G * N // 32
            print(f"{b:24s} G={G} {K:5d}->{N:5d} n={l.n} {l.nbytes / 1e6:5.1f} MB warps/S={warps:5d} "
                  f"default S={l.splits}: {res[l.splits]:6.1f} us; best S={best}: {res[best]:6.1f} us "
                  f"({w / res[best] / 1e3:.0f} Gw/s) | " + " ".join(f"{s}:{v:.0f}" for s, v in res.items()), flush=True)
        print(f"layer trunk T={rows}: default {tot_def:.0f} us, best per linear {tot_best:.0f} us", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
