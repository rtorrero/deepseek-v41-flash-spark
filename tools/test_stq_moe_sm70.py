"""test_stq_moe_sm70.py -- the STQ/PAIR1 kernels (stq_moe_sm70_cuda.cu) on the real card.

  [1] The pair decode, every codeword at every rate, bit-exact against tools/stq_pair1.py.
  [2] Whole tiles through the GEMV's own tap/placement code, bit-exact: sushi's fixture plus random tiles.
  [3] One projection (the GEMV and the two rotations) against the float64 oracle, at the real shapes
      (gate/up 5120 -> 2304, down 2304 -> 5120), one bank mixing rates so the run-time n is exercised,
      including n > 32 where a step spans two words per lane.
  [4] The whole routed MoE (top-6, a negative slot, duplicate slots) against the float64 expert.
  [5] With --pack: the same on real experts of layer 0, one from each rate group.
  [6] Cost: ms per top-6 call at T = 1 and the trellis bytes it streams, sweeping the K split.
  [7] The prefill path (pairs grouped by expert on the host) against the per-pair path, and its cost.
  [8] The DSpark verify path (moe_verify_stq: pairs grouped by expert on the device) against the per-pair path,
      in a CUDA graph replayed on other routings, and its cost on block-like routing.

Usage (on the V100 host):
    docker run --rm --gpus device=0 --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \\
      -e TORCH_EXTENSIONS_DIR=/torch-ext -v /mnt/12tb/dsv41-sm70/scratch/torch_ext:/torch-ext \\
      --entrypoint python3 -v ~/Workspace/dsv41-sm70:/work -w /work \\
      -v /mnt/12tb/dsv41-loop/stq-1.75bpw:/pack:ro geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v4 \\
      tools/test_stq_moe_sm70.py [--pack /pack]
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

import stq_moe_sm70 as M  # noqa: E402
import stq_pair1 as S  # noqa: E402

DEV = "cuda"
failures = checks = 0


def check(ok: bool, what: str) -> None:
    global failures, checks
    checks += 1
    failures += 0 if ok else 1
    print(f"  {'PASS' if ok else 'FAIL'}  {what}", flush=True)


def rel(got, want) -> float:
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-30))


def test_codewords() -> None:
    print("[1] every codeword, every rate")
    out = torch.empty(65536, dtype=torch.int32, device=DEV)
    bad = []
    for n in S.RATES:
        M.ext().decode_codewords(n, out)
        got = out.cpu().numpy().view(np.uint32)
        want = S.decode_all_codewords(n)
        if not np.array_equal(got, want):
            bad.append((n, int(np.flatnonzero(got != want)[0])))
    check(not bad, f"{len(S.RATES)} rates x 65536 codewords bit-exact" + (f" -- first bad (n, cw) {bad[0]}" if bad else ""))


def test_tiles(rng) -> None:
    print("[2] whole tiles through the GEMV's placement")
    fx = S.SafeTensors(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "exl3_pair1_tiles.safetensors"))
    bad = []
    for n in S.RATES:
        tiles = np.concatenate([fx.get(f"trellis_n{n}"), rng.integers(0, 1 << 16, (61, n)).astype(np.uint16)])
        want = S.decode_tiles(tiles, n).reshape(len(tiles), 256).view(np.uint16)
        out = torch.empty((len(tiles), 256), dtype=torch.float16, device=DEV)
        M.ext().decode_tiles(torch.from_numpy(tiles.view(np.int16).copy()).to(DEV), n, out)
        got = out.cpu().numpy().view(np.uint16)
        if not np.array_equal(got, want):
            bad.append((n, int(np.flatnonzero(got != want)[0])))
    fx.close()
    check(not bad, f"{len(S.RATES)} rates x 64 tiles (3 sushi fixture + 61 random) bit-exact"
          + (f" -- first bad (n, flat) {bad[0]}" if bad else ""))


def synth_groups(rng, rates, d_in, d_out):
    """One expert per rate, random bitstreams (every halfword pattern is a valid PAIR1 stream).

    The scales follow the real pack (layer 0, measured): |suh| ~0.005-0.04 around 0.02, |svh| ~0.7-3.6
    around 1. Signs are random, as the real ones are.
    """
    groups = []
    for n in rates:
        tpm = rng.integers(0, 1 << 16, (1, d_out // 32, d_in // 16, 2, n)).astype(np.uint16)
        sign_i, sign_o = rng.choice([-1, 1], (1, d_in)), rng.choice([-1, 1], (1, d_out))
        suh = (sign_i * rng.uniform(0.005, 0.04, (1, d_in))).astype(np.float16)
        svh = (sign_o * rng.uniform(0.7, 2.0, (1, d_out))).astype(np.float16)
        groups.append((tpm, suh, svh))
    return groups


def host_bank(groups, e):
    """Expert e of a group list as the reference's (trellis pack order, suh, svh, n)."""
    for tpm, suh, svh in groups:
        if e < tpm.shape[0]:
            return S.from_pair_major(tpm[e]), suh[e], svh[e], tpm.shape[-1]
        e -= tpm.shape[0]
    raise IndexError(e)


def test_projection(rng) -> None:
    print("[3] one projection vs float64, run-time rates in one bank")
    rates = (24, 26, 28, 32, 34, 40, 48, 64)
    for name, d_in, d_out in (("gate-like 5120->2304", M.DIM, M.INTER), ("down-like 2304->5120", M.INTER, M.DIM)):
        groups = synth_groups(rng, rates, d_in, d_out)
        bank = M.StqBank.from_groups(groups, DEV)
        x = rng.standard_normal((2, d_in)).astype(np.float32)
        slots = np.array([0, 3, 5, 7, 1, -1, 6, 2], dtype=np.int32)   # pair p reads row p // 4
        for splits in (1, 3):
            out = M.project(torch.from_numpy(x).half().to(DEV), torch.from_numpy(slots).to(DEV), bank, rdiv=4,
                            splits=splits).cpu().numpy()
            worst = 0.0
            for p, s in enumerate(slots):
                if s < 0:
                    continue
                want = S.project_f64(x[p // 4].astype(np.float16).astype(np.float32), *host_bank(groups, s))
                worst = max(worst, rel(out[p], want))
            check(worst < 3e-3, f"{name}, split {splits}: worst rel over rates {rates} = {worst:.1e}")


def moe_truth(x, slots, wgt, groups3, limit=10.0):
    T, K = slots.shape
    y = np.zeros((T, x.shape[1]))
    for t in range(T):
        for k in range(K):
            s = slots[t, k]
            if s < 0:
                continue
            banks = [host_bank(g, s) for g in groups3]
            xf = x[t].astype(np.float16).astype(np.float32)
            y[t] += wgt[t, k] * S.expert_f64(xf, *banks, limit=limit)
    return y


def test_moe(rng) -> None:
    print("[4] the routed MoE vs float64 (synthetic experts)")
    rates = (24, 26, 32, 40)
    g3 = [synth_groups(rng, rates, M.DIM, M.INTER), synth_groups(rng, rates, M.DIM, M.INTER),
          synth_groups(rng, rates, M.INTER, M.DIM)]
    ex = M.StqExperts(*(M.StqBank.from_groups(g, DEV) for g in g3))
    x = (rng.standard_normal((2, M.DIM)) * 0.5).astype(np.float32)
    slots = np.array([[0, 1, 2, 3, -1, 2], [3, 3, 1, 0, 2, 1]], dtype=np.int32)
    wgt = rng.uniform(0.05, 0.3, slots.shape).astype(np.float32)
    got = M.moe_forward_stq(torch.from_numpy(x).half().to(DEV), torch.from_numpy(slots).to(DEV),
                            torch.from_numpy(wgt).to(DEV), ex).float().cpu().numpy()
    want = moe_truth(x, slots, wgt, g3)
    r = rel(got, want)
    check(np.isfinite(got).all() and r < 5e-3, f"T=2 top-6 with a negative and duplicate slots: rel {r:.1e}")


def load_layer(pack, layer):
    st = S.SafeTensors(os.path.join(pack, f"model-layer-{layer:02d}.safetensors"))
    pre = f"model.layers.{layer}.mlp.switch_mlp"
    g3 = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        gs = sorted({k.split(".")[6] for k in st.keys() if k.startswith(f"{pre}.{proj}.")}, key=lambda g: int(g[1:]))
        g3.append([(st.get(f"{pre}.{proj}.{g}.trellis_pm"), st.get(f"{pre}.{proj}.{g}.suh"),
                    st.get(f"{pre}.{proj}.{g}.svh")) for g in gs])
    return st, g3


def test_pack(pack, rng):
    print(f"[5] real experts, layer 0 of {pack}")
    st, g3 = load_layer(pack, 0)
    t0 = time.time()
    ex = M.StqExperts(*(M.StqBank.from_groups(g, DEV) for g in g3))
    torch.cuda.synchronize()
    sizes = [g[0].shape[0] for g in g3[0]]
    gb = sum(b.words.numel() * 2 for b in (ex.gate, ex.up, ex.down)) / 1e9
    print(f"      groups {sizes}, {gb:.2f} GB of trellis on the card in {time.time() - t0:.1f} s")
    firsts = np.cumsum([0] + sizes[:-1])                      # first expert of every rate group
    pick = [int(f) for f in firsts] + [int(firsts[-1]) + 100, 383]
    slots = np.array([pick[:6]], dtype=np.int32)
    wgt = np.full(slots.shape, 1 / 6, dtype=np.float32)
    x = (rng.standard_normal((1, M.DIM))).astype(np.float32)
    got = M.moe_forward_stq(torch.from_numpy(x).half().to(DEV), torch.from_numpy(slots).to(DEV),
                            torch.from_numpy(wgt).to(DEV), ex).float().cpu().numpy()
    want = moe_truth(x, slots, wgt, g3)
    r = rel(got, want)
    check(np.isfinite(got).all() and r < 5e-3, f"slots {slots[0].tolist()} (every rate group): rel {r:.1e}, "
          f"|y| rms {np.sqrt((want ** 2).mean()):.3f}")
    return ex


def test_prefill(ex, rng, label):
    """[7] the grouped prefill path against the per-pair decode path, and its cost at prefill sizes."""
    print(f"[7] prefill path (each expert decoded once per item of its pairs), {label}")
    E = ex.gate.experts
    T = 96
    x = torch.randn((T, M.DIM), device=DEV).half()
    sl = np.stack([rng.choice(E, 6, replace=False) for _ in range(T)]).astype(np.int32)
    sl[:24, 0] = sl[0, 0]             # one hot expert with 24 pairs: three items of 8
    sl[5, 2] = -1                     # a negative slot
    slots = torch.from_numpy(sl).to(DEV)
    wgt = torch.from_numpy(rng.uniform(0.05, 0.3, sl.shape).astype(np.float32)).to(DEV)
    ref = M.moe_forward_stq(x, slots, wgt, ex, splits=1).float()
    got = M.moe_prefill_stq(x, slots, wgt, ex, mma=False).float()
    r = float((got - ref).norm() / ref.norm())
    check(torch.isfinite(got).all().item() and r < 1e-4, f"FMA buckets only, T={T}, top-6, a hot expert, a negative "
          f"slot: rel {r:.1e} against the decode path")
    got = M.moe_prefill_stq(x, slots, wgt, ex, mma=True).float()
    r = float((got - ref).norm() / ref.norm())
    check(torch.isfinite(got).all().item() and r < 1e-3, f"FMA buckets + tensor cores (hot expert), same routing: rel {r:.1e} "
          f"against the decode path")
    sl2 = sl.copy()
    sl2[:, 1] = sl2[0, 1]             # an expert with 96 pairs: one item, six 16-row blocks
    s2 = torch.from_numpy(sl2).to(DEV)
    ref2 = M.moe_forward_stq(x, s2, wgt, ex, splits=1).float()
    got2 = M.moe_prefill_stq(x, s2, wgt, ex, mma=True).float()
    r2 = float((got2 - ref2).norm() / ref2.norm())
    check(r2 < 1e-3, f"an expert with 96 pairs (items of 64 + 32 on the tensor cores): rel {r2:.1e}")
    # concentrated routing, as real text gives: a few experts take most pairs
    T2 = 256
    x2 = torch.randn((T2, M.DIM), device=DEV).half()
    hot = rng.choice(E, 24, replace=False)
    sl3 = np.stack([rng.choice(hot, 6, replace=False) if t % 4 else rng.choice(E, 6, replace=False)
                    for t in range(T2)]).astype(np.int32)
    s3 = torch.from_numpy(sl3).to(DEV)
    w3 = torch.full(sl3.shape, 1 / 6, device=DEV)
    for mma in (False, True):
        M.moe_prefill_stq(x2, s3, w3, ex, mma=mma)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            M.moe_prefill_stq(x2, s3, w3, ex, mma=mma)
        torch.cuda.synchronize()
        print(f"      concentrated routing (3/4 of tokens on 24 experts), T={T2}, "
              f"{'with' if mma else 'without'} tensor cores: {(time.perf_counter() - t0) / 3 * 1e3:.1f} ms", flush=True)
    for T in (64, 256, 512, 1024):
        x = torch.randn((T, M.DIM), device=DEV).half()
        sl = torch.from_numpy(np.stack([rng.choice(E, 6, replace=False) for _ in range(T)]).astype(np.int32)).to(DEV)
        w = torch.full(sl.shape, 1 / 6, device=DEV)
        res = {}
        for mma in (False, True):
            M.moe_prefill_stq(x, sl, w, ex, mma=mma)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                M.moe_prefill_stq(x, sl, w, ex, mma=mma)
            torch.cuda.synchronize()
            res[mma] = (time.perf_counter() - t0) / 3 * 1e3
        ms = res[True]
        t1 = time.perf_counter()
        M.moe_forward_stq(x, sl, w, ex, splits=1)
        torch.cuda.synchronize()
        old = (time.perf_counter() - t1) * 1e3
        print(f"      uniform routing, T={T}: with tensor cores {ms:.1f} ms per layer; FMA buckets only "
              f"{res[False]:.1f} ms; per-pair path {old:.1f} ms", flush=True)


def bench(ex, rng, label):
    print(f"[6] cost, {label}")
    E = ex.gate.experts
    for T in (1, 2, 6):
        x = torch.randn((T, M.DIM), device=DEV).half()
        res = []
        for splits in (1, 2, 4, 8):
            times, nbytes = [], 0
            for rep in range(30):
                sl = np.stack([rng.choice(E, 6, replace=False) for _ in range(T)]).astype(np.int32)
                slots = torch.from_numpy(sl).to(DEV)
                wgt = torch.full(sl.shape, 1 / 6, device=DEV)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                M.moe_forward_stq(x, slots, wgt, ex, splits=splits)
                torch.cuda.synchronize()
                if rep >= 5:
                    times.append(time.perf_counter() - t0)
                    u = sorted(set(sl.reshape(-1).tolist()))
                    nbytes = (ex.gate.nbytes(u) + ex.up.nbytes(u) + ex.down.nbytes(u))
            ms = statistics.median(times) * 1e3
            res.append(f"S={splits}: {ms:.3f} ms ({nbytes / ms / 1e6:.0f} GB/s)")
        print(f"      T={T}: " + " | ".join(res), flush=True)


def block_routing(rng, E, T=7, k=6, reuse=0.55):
    """A DSpark block's routing: T tokens of k distinct experts, each pick reusing an expert an earlier token of
    the block chose with probability `reuse`. 0.55 gives ~23 distinct experts per 42 pairs, the mean measured on
    generated code, prose and reasoning (tools/verify_probe.py, 2026-12-03: 22.6-24.1)."""
    seen, out = [], []
    for _ in range(T):
        row = []
        while len(row) < k:
            pool = [e for e in seen if e not in row]
            e = int(rng.choice(pool)) if pool and rng.random() < reuse else int(rng.integers(E))
            if e not in row:
                row.append(e)
        seen += [e for e in row if e not in seen]
        out.append(row)
    return np.array(out, dtype=np.int32)


def test_verify(ex, rng, label):
    """[8] the verify path (pairs grouped by expert on the device) against the per-pair path, in a CUDA graph,
    and its cost on DSpark-block routing."""
    print(f"[8] verify path (moe_verify_stq), {label}")
    E = ex.gate.experts
    cases = [("block routing", block_routing(rng, E)), ("T=1", block_routing(rng, E, T=1)),
             ("T=8", block_routing(rng, E, T=8)),
             ("all tokens on the same 6", np.tile(rng.choice(E, 6, replace=False).astype(np.int32), (7, 1))),
             ("all distinct", rng.choice(E, 42, replace=False).astype(np.int32).reshape(7, 6))]
    neg = block_routing(rng, E)
    neg[2, 1] = -1
    neg[4, 5] = -1
    cases.append(("negative slots", neg))
    for name, sl in cases:
        T = sl.shape[0]
        x = torch.randn((T, M.DIM), device=DEV).half()
        slots = torch.from_numpy(sl).to(DEV)
        wgt = torch.rand(sl.shape, device=DEV)
        ref = M.moe_forward_stq(x, slots, wgt, ex, splits=1, return_parts=True)
        for S, per in ((1, 2), (1, 4), (4, 4)):
            got = M.moe_verify_stq(x, slots, wgt, ex, splits=S, per=per, return_parts=True)
            torch.cuda.synchronize()
            r = rel(got.cpu().numpy(), ref.cpu().numpy())
            check(torch.isfinite(got).all().item() and r < 1e-3,
                  f"{name}: {len(set(sl[sl >= 0].tolist()))} experts, S={S}, items of {per}: rel {r:.1e}")
    # captured once, replayed on other routing: the grouping must follow the slots, not the capture
    T = 7
    x = torch.randn((T, M.DIM), device=DEV).half()
    slots = torch.from_numpy(block_routing(rng, E)).to(DEV)
    wgt = torch.rand((T, 6), device=DEV)
    M.moe_verify_stq(x, slots, wgt, ex)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = M.moe_verify_stq(x, slots, wgt, ex)
    worst = 0.0
    for _ in range(5):
        slots.copy_(torch.from_numpy(block_routing(rng, E)).to(DEV))
        g.replay()
        torch.cuda.synchronize()
        want = M.moe_forward_stq(x, slots, wgt, ex, splits=1)
        worst = max(worst, rel(out.float().cpu().numpy(), want.float().cpu().numpy()))
    check(worst < 1e-3, f"in a CUDA graph, replayed on 5 other routings: worst rel {worst:.1e}")
    # cost on block routing
    def timed(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps * 1e3
    wins = [torch.from_numpy(block_routing(rng, E)).to(DEV) for _ in range(12)]
    w = torch.full((T, 6), 1 / 6, device=DEV)
    res = {"per-pair S=4": np.mean([timed(lambda: M.moe_forward_stq(x, s, w, ex, splits=4)) for s in wins])}
    for S in (4, 8):
        res[f"grouped S={S}"] = np.mean([timed(lambda: M.moe_verify_stq(x, s, w, ex, splits=S)) for s in wins])
    res["T=1 per-pair S=4"] = np.mean([timed(lambda: M.moe_forward_stq(x[:1].contiguous(), s[:1], w[:1], ex,
                                                                    splits=4)) for s in wins])
    print("      7-token blocks (eager, launch overhead included): "
          + " | ".join(f"{k} {v:.3f} ms" for k, v in res.items()), flush=True)

    def graphed(fn, routes):
        # every routing's call captured in one graph, as the engine runs them: no launch or Python overhead
        for r in routes:
            fn(r)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for r in routes:
                fn(r)
        g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 10 / len(routes) * 1e3
    res = {"per-pair S=4": graphed(lambda s: M.moe_forward_stq(x, s, w, ex, splits=4), wins)}
    for S in (2, 4, 8):
        res[f"grouped S={S}"] = graphed(lambda s: M.moe_verify_stq(x, s, w, ex, splits=S), wins)
    res["T=1 per-pair S=4"] = graphed(lambda s: M.moe_forward_stq(x[:1].contiguous(), s[:1], w[:1], ex, splits=4),
                                      wins)
    nexp = np.mean([len(set(s.reshape(-1).tolist())) for s in wins])
    print(f"      7-token blocks in a CUDA graph ({nexp:.1f} experts a block): "
          + " | ".join(f"{k} {v:.3f} ms" for k, v in res.items()), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", help="the downloaded STQ pack (checks [5] and the real-layer bench)")
    ap.add_argument("--skip-slow", action="store_true", help="skip the float64 checks [3]-[4]")
    args = ap.parse_args()
    print(f"device {torch.cuda.get_device_name()}, capability {torch.cuda.get_device_capability()}")
    t0 = time.time()
    M.ext()
    print(f"extension built/loaded in {time.time() - t0:.1f} s")
    rng = np.random.default_rng(0x5171)
    test_codewords()
    test_tiles(rng)
    if not args.skip_slow:
        test_projection(rng)
        test_moe(rng)
    if args.pack:
        ex = test_pack(args.pack, rng)
        bench(ex, rng, "real layer 0 (384 experts, mixed rates)")
        test_prefill(ex, rng, "real layer 0")
        test_verify(ex, rng, "real layer 0")
    else:
        g3 = [synth_groups(rng, (24,) * 16, M.DIM, M.INTER), synth_groups(rng, (24,) * 16, M.DIM, M.INTER),
              synth_groups(rng, (24,) * 16, M.INTER, M.DIM)]
        bench(M.StqExperts(*(M.StqBank.from_groups(g, DEV) for g in g3)), rng, "16 synthetic experts at n=24")
    print(f"\n{checks - failures}/{checks} checks passed; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
