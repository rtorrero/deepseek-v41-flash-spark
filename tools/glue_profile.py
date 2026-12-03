"""glue_profile.py -- where one decode layer's GPU time goes, section by section (one card, T = 1).

    python3 tools/glue_profile.py --layer 30

Builds the whole layer as tools/tp_layer_proto.py does (tp = 1) and runs a copy of its step with every
section in a record_function range; prints each section's kernel count and kernel time, eager, averaged.
"""

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import tp_layer_proto as P  # noqa: E402

R, M, SM, SP, ST = P.R, P.M, P.SM, P.SP, P.ST


def sectioned_step(lay, sec):
    a, w, s = lay.a, lay.w, lay.s
    h = s["h"]
    with sec("01 hc mix (attn)"):
        attn_pre, attn_post, attn_comb = lay._hc(h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base)
    with sec("02 hc_pre + attn_norm"):
        x = R.rmsnorm(R.hc_pre(h, s["pre_mix"]), w.attn_norm, a.norm_eps)
    with sec("03 wq_a + q_norm"):
        qr = R.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
    with sec("04 wq_b"):
        qb = R.dense(qr, w.wq_b)
    with sec("05 q rope"):
        q = lay._rope(qb.view(1, lay.h1 - lay.h0, a.head_dim))
    with sec("06 wkv"):
        kvl = R.dense(x, w.wkv)
    with sec("07 kv_norm + rope"):
        kv = lay._rope(R.rmsnorm(kvl, w.kv_norm, a.norm_eps))
    with sec("08 window ring + gather"):
        pos = s["pos"]
        wpos = pos[:, None] - lay.win_off[None, :]
        ring = s["ring"]
        ring[pos % M.RING] = kv
        kv1 = ring[wpos.clamp_min(0) % M.RING]
    with sec("09 compressed gather + mask"):
        idx = s["topk"]
        kv2 = s["ckv"][idx.clamp_min(0)]
        mask = torch.cat([wpos >= 0, idx >= 0], dim=1)
    with sec("10 attention core"):
        o = P.decode_attention(q, kv1, kv2, mask, lay.sink, a.head_dim ** -0.5)
    with sec("11 inverse rope"):
        o = lay._rope(o, inverse=True).reshape(1, w.wo_a.groups, -1)
    with sec("12 wo_a"):
        o = R.wo_a_proj(o, w.wo_a)
    with sec("13 wo_b"):
        y = w.wo_b.apply(o.flatten(1), out_dtype=torch.float32)
    with sec("14 hc_post (attn)"):
        h = R.hc_post(y.to(R.CDT), h, attn_post, attn_comb)
    with sec("15 hc mix (ffn)"):
        ffn_pre, ffn_post, ffn_comb = lay._hc(h, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base)
    with sec("16 hc_pre + ffn_norm"):
        y = R.rmsnorm(R.hc_pre(h, attn_pre), w.ffn_norm, a.norm_eps)
    with sec("17 router"):
        scores = F.softplus(R.mm(y.float(), w.gate_w)).sqrt()
        idx = (scores + w.gate_bias).topk(a.n_activated_experts, dim=-1)[1]
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * a.route_scale
        slots = s["lut"][idx]
    with sec("18 routed experts"):
        K = a.n_activated_experts
        moe = SM.moe_forward_stq(y.to(torch.float16).contiguous(), slots, wts.float(), lay.ex,
                                 a.swiglu_limit, splits=4, return_parts=True).view(K, 1, -1).sum(0)
    with sec("19 shared expert"):
        sh = R.expert_ffn(y, w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float()
    with sec("20 hc_post (ffn) + out"):
        h = R.hc_post((moe + sh).to(R.CDT), h, ffn_post, ffn_comb)
        lay.h_out.copy_(h)
        lay.pre_out.copy_(ffn_pre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--model-dir", default="/mnt/12tb/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--pack", default="/mnt/12tb/dsv41-loop/stq-1.75bpw")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = "cuda:0"
    torch.cuda.set_device(0)
    R.MM_TILE = 0
    R.act_qdq_fp8 = lambda x, block=32: x.to(R.CDT)
    SM.ext(), ST.ext()
    a = R.Args.from_json(os.path.join(args.model_dir, "inference", "config.json"))
    L = args.layer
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
    perm = P.router_permutation(trunk.get(gname), SP.SafeTensors(os.path.join(args.model_dir, wm[gname])).get(gname))
    lay = P.Layer(a, R.LayerWeights(get, L, a, dev), trunk, args.pack, L, dev, 0, 1, None)
    g = torch.Generator().manual_seed(1234)
    pos = 4000
    state = {
        "h": (torch.randn(1, a.hc_mult, a.dim, generator=g) * 10).to(R.RDT),
        "pre_mix": torch.softmax(torch.randn(1, a.hc_mult, generator=g), -1),
        "pos": torch.tensor([pos]),
        "ring": torch.randn(M.RING, a.head_dim, generator=g).to(R.CDT),
        "ckv": torch.randn(32769, a.head_dim, generator=g).to(R.CDT),
        "topk": torch.sort(torch.randperm(pos + 1, generator=g)[:a.index_topk]).values[None],
        "lut": torch.from_numpy(perm),
    }
    lay.bind(state)
    null = lambda name: contextlib.nullcontext()  # noqa: E731
    for _ in range(5):
        sectioned_step(lay, null)
    torch.cuda.synchronize()
    # one section profiled at a time (the others run unprofiled), so every kernel is attributed to its section
    names = []
    sectioned_step(lay, lambda name: names.append(name) or contextlib.nullcontext())
    tot_t = tot_n = 0
    print(f"{'section':32s} {'kernels':>8s} {'us':>8s}  top kernels")
    for target in names:
        acc = []

        @contextlib.contextmanager
        def sec(name):
            if name != target:
                yield
                return
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                yield
                torch.cuda.synchronize()
            acc.append([(e.name, e.device_time) for e in pr.events() if e.device_type.name == "CUDA"])

        for _ in range(args.n):
            sectioned_step(lay, sec)
        torch.cuda.synchronize()
        n = sum(len(x) for x in acc) / len(acc)
        t = sum(d for x in acc for _, d in x) / len(acc)
        by = {}
        for x in acc:
            for k, d in x:
                by[k[:38]] = by.get(k[:38], 0) + d / len(acc)
        top = ", ".join(f"{k} {v:.0f}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:3])
        tot_t += t
        tot_n += n
        print(f"{target:32s} {n:8.1f} {t:8.1f}  {top}")
    print(f"{'total':32s} {tot_n:8.1f} {tot_t:8.1f}")

if __name__ == "__main__":
    main()
