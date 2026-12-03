"""tp_layer_proto.py -- one decoder layer of DeepSeek-V4.1-Flash-1017 (STQ pack) in tensor parallel over the
four V100, to measure what TP would buy before the engine is changed.

    torchrun --nproc_per_node 4 tools/tp_layer_proto.py --layer 30

The engine splits the 40 layers over the cards (11/10/10/9), so a decode step runs on one card at a time:
~1.5 ms of kernels a layer, about half of it small glue kernels (docs/stq-sm70.md). Here every rank holds a
quarter of the layer:

  split    wq_b and the attention heads (16 of 64), wo_a (2 of 8 groups), wo_b's input (2 x 1024);
           every routed expert's and the shared expert's intermediate dim, in 128-blocks (the trellis
           banks' Hadamard size): 2304 = 18 blocks -> 5/5/4/4;
  replicated  HC mixes, norms, wq_a, wkv, the router, the compressed-KV gather (each rank does it all);
  all-reduce  after wo_b and after routed + shared experts: two per layer, fp32 [T, 5120].

Rank 0 also builds the whole layer on its card (tp = 1, same code, no all-reduce) and the two are compared
on the same random state. Timings are CUDA graphs of the layer applied `--reps` times back to back, as the
decode step replays its graphs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v41_ref as R  # noqa: E402
from decode_attn import decode_attention  # noqa: E402
from engine import model as M  # noqa: E402
from engine.fastdecode import _fp32_lin  # noqa: E402
from engine.hc_sinkhorn import hc_split_sinkhorn  # noqa: E402
from engine.stq_tier import PROJS, router_permutation  # noqa: E402
import stq_moe_sm70 as SM  # noqa: E402
import stq_pair1 as SP  # noqa: E402
import stq_trunk_sm70 as ST  # noqa: E402
from engine import glue_sm70 as G  # noqa: E402

HAD = 128  # the trellis banks' Hadamard block: every split falls on a multiple of it


def blocks(n: int, r: int, tp: int) -> tuple[int, int]:
    """Rank r's contiguous share of n blocks (18 -> 5, 5, 4, 4)."""
    base, extra = divmod(n, tp)
    b0 = r * base + min(r, extra)
    return b0, b0 + base + (r < extra)


# ----------------------------------------------------------------------------- sliced STQ banks
def _arrs(st, base):
    return st.get(base + ".trellis"), np.asarray(st.get(base + ".suh")), np.asarray(st.get(base + ".svh"))


def lin_out(st, base, c0, c1, dev):
    """Output columns [c0, c1) of a trunk bank (pack order [IT, OT, n]): column-parallel."""
    tr, suh, svh = _arrs(st, base)
    return ST.StqLinear(tr[:, c0 // 16:c1 // 16], suh, svh.reshape(-1)[c0:c1], dev)


def lin_in(st, base, k0, k1, dev):
    """Input rows [k0, k1): row-parallel, the result is a partial sum (the output Hadamard is linear)."""
    tr, suh, svh = _arrs(st, base)
    return ST.StqLinear(tr[k0 // 16:k1 // 16], suh.reshape(-1)[k0:k1], svh, dev)


def lin_groups(st, base, g0, g1, dev):
    """Groups [g0, g1) of the grouped wo_a ([G, IT, OT, n])."""
    tr, suh, svh = _arrs(st, base)
    G = tr.shape[0]
    return ST.StqLinear(tr[g0:g1], suh.reshape(G, -1)[g0:g1], svh.reshape(G, -1)[g0:g1], dev)


def experts(pack, L, b0, b1, dev) -> SM.StqExperts:
    """Every routed expert of layer L, intermediate 128-blocks [b0, b1): gate/up keep those output columns
    (pair_major [E, OT/2, IT, 2, n]: 4 tile pairs a block), down keeps those input rows (8 tiles a block)."""
    st = SP.SafeTensors(os.path.join(pack, f"model-layer-{L:02d}.safetensors"))
    pre = f"model.layers.{L}.mlp.switch_mlp"
    banks = []
    for p in PROJS:
        gs = sorted({k.split(".")[6] for k in st.keys() if k.startswith(f"{pre}.{p}.")}, key=lambda g: int(g[1:]))
        groups = []
        for g in gs:
            tpm = st.get(f"{pre}.{p}.{g}.trellis_pm")
            suh, svh = np.asarray(st.get(f"{pre}.{p}.{g}.suh")), np.asarray(st.get(f"{pre}.{p}.{g}.svh"))
            if p == "down_proj":
                tpm, suh = tpm[:, :, b0 * 8:b1 * 8], suh[:, b0 * HAD:b1 * HAD]
            else:
                tpm, svh = tpm[:, b0 * 4:b1 * 4], svh[:, b0 * HAD:b1 * HAD]
            groups.append((tpm, suh, svh))
        banks.append(SM.StqBank.from_groups(groups, dev))
    st.close()
    return SM.StqExperts(*banks)


# ----------------------------------------------------------------------------- one layer, one rank's share
class Layer:
    def __init__(self, a, lw, trunk, pack, L, dev, r, tp, group):
        self.a, self.w, self.dev, self.r, self.tp, self.group = a, lw, dev, r, tp, group
        H, G = a.n_heads, a.o_groups
        self.h0, self.h1 = H * r // tp, H * (r + 1) // tp
        g0, g1 = G * r // tp, G * (r + 1) // tp
        hd, olr = a.head_dim, a.o_lora_rank
        b0, b1 = blocks(a.moe_inter_dim // HAD, r, tp)
        base = f"layers.{L}."
        # replicated
        lw.wq_a = ST.StqLinear.from_pack(trunk, base + "attn.wq_a", dev)
        lw.wkv = ST.StqLinear.from_pack(trunk, base + "attn.wkv", dev)
        # split
        lw.wq_b = lin_out(trunk, base + "attn.wq_b", self.h0 * hd, self.h1 * hd, dev)
        lw.wo_a = lin_groups(trunk, base + "attn.wo_a", g0, g1, dev)
        lw.wo_b = lin_in(trunk, base + "attn.wo_b", g0 * olr, g1 * olr, dev)
        lw.sh_w1 = lin_out(trunk, base + "ffn.shared_experts.w1", b0 * HAD, b1 * HAD, dev)
        lw.sh_w3 = lin_out(trunk, base + "ffn.shared_experts.w3", b0 * HAD, b1 * HAD, dev)
        lw.sh_w2 = lin_in(trunk, base + "ffn.shared_experts.w2", b0 * HAD, b1 * HAD, dev)
        self.sink = lw.attn_sink[self.h0:self.h1].contiguous()
        self.ex = experts(pack, L, b0, b1, dev)
        self.share = (b1 - b0, self.h1 - self.h0)

    def bind(self, s: dict):
        """Static state (copied from rank 0's seed on every rank): the layer's input, its window ring, the
        source layer's compressed KV and the indexer's top-k, the router lut, the outputs."""
        self.s = {k: v.to(self.dev).clone() for k, v in s.items()}
        a = self.a
        fc = R.precompute_freqs_cis(a.rope_head_dim, 32768 + 8, a.original_seq_len, a.compress_rope_theta,
                                    a.rope_factor, a.beta_fast, a.beta_slow, self.dev)
        self.fq = fc[self.s["pos"]]
        self.win_off = torch.arange(a.window_size - 1, -1, -1, device=self.dev)
        self.h_out = torch.zeros_like(self.s["h"])
        self.h_mid = torch.zeros_like(self.s["h"])
        self.slots = torch.zeros(1, a.n_activated_experts, dtype=torch.int32, device=self.dev)
        self.pre_out = torch.zeros_like(self.s["pre_mix"])
        self.route = torch.zeros(1, a.n_activated_experts, dtype=torch.long, device=self.dev)

    def _rope(self, x, inverse=False):
        rd = self.a.rope_head_dim
        return torch.cat([x[..., :-rd], R.apply_rotary(x[..., -rd:], self.fq, inverse=inverse)], dim=-1)

    def _hc(self, x, fn, scale, base):
        a = self.a
        xb = x.flatten(1)
        rsqrt = torch.rsqrt(xb.float().square().mean(-1, keepdim=True) + a.norm_eps)
        return hc_split_sinkhorn(_fp32_lin(xb, fn) * rsqrt, scale, base, a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps)

    def _reduce(self, x, on: bool):
        if self.tp > 1 and on:
            dist.all_reduce(x, group=self.group)
        return x

    def attention(self, x):
        a, w, s = self.a, self.w, self.s
        qr = R.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
        q = self._rope(R.dense(qr, w.wq_b).view(1, self.h1 - self.h0, a.head_dim))
        kv = self._rope(R.rmsnorm(R.dense(x, w.wkv), w.kv_norm, a.norm_eps))
        pos = s["pos"]
        wpos = pos[:, None] - self.win_off[None, :]
        ring = s["ring"]
        ring[pos % M.RING] = kv
        kv1 = ring[wpos.clamp_min(0) % M.RING]
        idx = s["topk"]
        kv2 = s["ckv"][idx.clamp_min(0)]
        mask = torch.cat([wpos >= 0, idx >= 0], dim=1)
        o = decode_attention(q, kv1, kv2, mask, self.sink, a.head_dim ** -0.5)
        o = self._rope(o, inverse=True).reshape(1, self.w.wo_a.groups, -1)
        o = R.wo_a_proj(o, w.wo_a)
        return w.wo_b.apply(o.flatten(1), out_dtype=torch.float32)  # partial sum over this rank's groups

    def step(self, ar: bool = True, part: str = "all"):
        a, w, s = self.a, self.w, self.s
        h = s["h"]
        attn_pre, attn_post, attn_comb = self._hc(h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base)
        if part in ("all", "attn"):
            y = R.rmsnorm(R.hc_pre(h, s["pre_mix"]), w.attn_norm, a.norm_eps)
            y = self._reduce(self.attention(y), ar)
            h = R.hc_post(y.to(R.CDT), h, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = self._hc(h, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base)
        if part in ("all", "ffn"):
            y = R.rmsnorm(R.hc_pre(h, attn_pre), w.ffn_norm, a.norm_eps)
            scores = F.softplus(R.mm(y.float(), w.gate_w)).sqrt()
            idx = (scores + w.gate_bias).topk(a.n_activated_experts, dim=-1)[1]
            wts = scores.gather(1, idx)
            wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * a.route_scale
            self.route.copy_(idx)
            K = a.n_activated_experts
            moe = SM.moe_forward_stq(y.to(torch.float16).contiguous(), s["lut"][idx], wts.float(), self.ex,
                                     a.swiglu_limit, splits=4, return_parts=True).view(K, 1, -1).sum(0)
            moe = moe + R.expert_ffn(y, w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float()
            moe = self._reduce(moe, ar)
            h = R.hc_post(moe.to(R.CDT), h, ffn_post, ffn_comb)
        self.h_out.copy_(h)
        self.pre_out.copy_(ffn_pre)


def _step_fused(self, ar: bool = True):
    """step() with engine/glue_sm70.py's fused kernels."""
    a, w, s = self.a, self.w, self.s
    hd, rd = a.head_dim, a.rope_head_dim
    hca = (a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps, a.norm_eps)
    h = s["h"]
    attn_pre, attn_post, attn_comb = G.hc_mix(h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base, *hca)
    x = G.hc_pre_norm(h, s["pre_mix"], w.attn_norm, a.norm_eps)
    qr = G.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
    q = R.dense(qr, w.wq_b).view(1, self.h1 - self.h0, hd)
    G.rope_(q, self.fq, rd)
    G.norm_rope_ring(R.dense(x, w.wkv), w.kv_norm, a.norm_eps, self.fq, rd, s["pos"], s["ring"])
    o = G.attention(q, s["ring"], s["pos"], a.window_size, s["ckv"], s["topk"], self.sink, hd ** -0.5)
    G.rope_(o, self.fq, rd, inverse=True)
    o = R.wo_a_proj(o.reshape(1, w.wo_a.groups, -1), w.wo_a)
    y = self._reduce(w.wo_b.apply(o.flatten(1), out_dtype=torch.float32), ar)
    h2 = G.hc_post(y, h, attn_post, attn_comb, out=self.h_mid)
    ffn_pre, ffn_post, ffn_comb = G.hc_mix(h2, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, *hca)
    y = G.hc_pre_norm(h2, attn_pre, w.ffn_norm, a.norm_eps)
    K = a.n_activated_experts
    idx, wts, slots = G.router(y, w.gate_w, w.gate_bias, s["lut"], K, a.route_scale, idx=self.route,
                               slots=self.slots)
    moe = SM.moe_forward_stq(y, slots, wts, self.ex, a.swiglu_limit, splits=4, return_parts=True).view(K, 1, -1).sum(0)
    moe = self._reduce(moe + G.expert_ffn(y, w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float(), ar)
    G.hc_post(moe, h2, ffn_post, ffn_comb, out=self.h_out)
    self.pre_out.copy_(ffn_pre)


Layer.step_fused = _step_fused


def graph_time(fn, reps: int, iters: int, sync) -> float:
    """us per call of fn, from a CUDA graph of `reps` calls replayed `iters` times."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / iters / reps * 1e6
    del g
    return us


def profile(layer, ref, r, n=5):
    """GPU kernels of one layer step, eager, grouped by name: where the ~1.3 ms go."""
    from torch.profiler import ProfilerActivity, profile as prof

    def run(lay, label):
        for _ in range(3):
            lay.step()
        torch.cuda.synchronize()
        with prof(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(n):
                lay.step()
            torch.cuda.synchronize()
        if r != 0:
            return
        agg = {}
        for e in p.events():
            if e.device_type.name != "CUDA":
                continue
            k = e.name[:70]
            c, t = agg.get(k, (0, 0.0))
            agg[k] = (c + 1, t + e.device_time)
        tot = sum(t for _, t in agg.values()) / n
        cnt = sum(c for c, _ in agg.values()) / n
        print(f"--- {label}: {cnt:.0f} kernels/layer, {tot:.0f} us of kernel time/layer", flush=True)
        for k, (c, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:28]:
            print(f"  {t / n:7.1f} us {c / n:5.1f}x  {k}", flush=True)

    dist.barrier()
    if ref is not None:
        run(ref, "tp1 (whole layer, one card)")
    dist.barrier()
    run(layer, "tp4 (rank 0's share)")
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--model-dir", default="/mnt/12tb/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--pack", default="/mnt/12tb/dsv41-loop/stq-1.75bpw")
    ap.add_argument("--pos", type=int, default=4000, help="token position: the window is full, top-k is 512")
    ap.add_argument("--reps", type=int, default=40, help="layers per graph (a decode step has 40)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--profile", action="store_true", help="per-kernel GPU time of one layer (tp1 and tp4, rank 0)")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    r, tp = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(r)
    dev = f"cuda:{r}"
    torch.set_grad_enabled(False)
    R.MM_TILE = 0
    R.act_qdq_fp8 = lambda x, block=32: x.to(R.CDT)  # as engine/model.Model (no activation quantization)
    SM.ext(), ST.ext()
    a = R.Args.from_json(os.path.join(args.model_dir, "inference", "config.json"))
    L = args.layer
    assert a.compress_ratios[L] == 1 and L not in a.kv_source_layers and L not in a.index_source_layers, \
        "the prototype runs a decoder layer that reads layer 20's KV and the last indexer's top-k"
    from safetensors import safe_open

    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        f = wm[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(args.model_dir, f), "pt", device="cpu")
        return handles[f].get_tensor(name)

    trunk = SP.SafeTensors(os.path.join(args.pack, f"model-trunk-{L:02d}.safetensors"))
    gname = f"layers.{L}.ffn.gate.weight"
    rel_gate = SP.SafeTensors(os.path.join(args.model_dir, wm[gname]))
    perm = router_permutation(trunk.get(gname), rel_gate.get(gname))  # release id -> pack slot, as StqTier.lut
    t0 = time.time()
    layer = Layer(a, R.LayerWeights(get, L, a, dev), trunk, args.pack, L, dev, r, tp, None)
    ref = Layer(a, R.LayerWeights(get, L, a, dev), trunk, args.pack, L, dev, 0, 1, None) if r == 0 else None
    torch.cuda.synchronize()
    print(f"[{r}] layer {L}: {layer.share[0]} of 18 inter blocks, heads {layer.h0}-{layer.h1 - 1}, loaded in "
          f"{time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    # the same random state on every rank
    g = torch.Generator().manual_seed(1234)
    n_ckv = 32768 + 1
    clen = args.pos + 1  # ratio 1: one compressed row per position
    topk = torch.sort(torch.randperm(clen, generator=g)[:a.index_topk]).values
    state = {
        "h": (torch.randn(1, a.hc_mult, a.dim, generator=g) * 10).to(R.RDT),
        "pre_mix": torch.softmax(torch.randn(1, a.hc_mult, generator=g), -1),
        "pos": torch.tensor([args.pos]),
        "ring": torch.randn(M.RING, a.head_dim, generator=g).to(R.CDT),
        "ckv": torch.randn(n_ckv, a.head_dim, generator=g).to(R.CDT),
        "topk": topk[None],
        "lut": torch.from_numpy(perm),
    }
    layer.bind(state)
    if ref is not None:
        ref.bind(state)

    # correctness: tp = 4 against tp = 1 on rank 0
    layer.step()
    torch.cuda.synchronize()
    if ref is not None:
        ref.step()
        torch.cuda.synchronize()
        x, y = layer.h_out.float(), ref.h_out.float()
        rel = float((x - y).norm() / y.norm())
        same = sorted(layer.route[0].tolist()) == sorted(ref.route[0].tolist())
        print(f"check: tp4 vs tp1 h_out rel {rel:.2e}, max |d| {float((x - y).abs().max()):.3e}, "
              f"router top-6 identical {same}", flush=True)
    layer.step_fused()
    torch.cuda.synchronize()
    if ref is not None:
        x = layer.h_out.float()
        print(f"check: tp4 fused vs tp1 h_out rel {float((x - y).norm() / y.norm()):.2e}, router identical "
              f"{sorted(layer.route[0].tolist()) == sorted(ref.route[0].tolist())}", flush=True)
        ref.step_fused()
        torch.cuda.synchronize()
        x = ref.h_out.float()
        print(f"check: tp1 fused vs tp1 h_out rel {float((x - y).norm() / y.norm()):.2e}", flush=True)

    if args.profile:
        profile(layer, ref, r)
    sync = lambda: dist.barrier()  # noqa: E731
    res = {}
    for name, fn in (("tp4 layer", layer.step), ("tp4 no all-reduce", lambda: layer.step(ar=False)),
                     ("tp4 layer FUSED", layer.step_fused),
                     ("tp4 FUSED no all-reduce", lambda: layer.step_fused(ar=False))):
        res[name] = graph_time(fn, args.reps, args.iters, sync)
    dist.barrier()
    if ref is not None:  # alone on its card now: the others wait at the barrier below
        for name, fn in (("tp1 layer", ref.step), ("tp1 layer FUSED", ref.step_fused)):
            res[name] = graph_time(fn, args.reps, args.iters, lambda: None)
    dist.barrier()
    if r == 0:
        for k, v in res.items():
            print(f"  {k:22s} {v:7.1f} us/layer", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)  # destroy_process_group() hangs at exit on this host (measured with NCCL 2.27)


if __name__ == "__main__":
    main()
