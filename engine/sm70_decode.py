"""sm70_decode.py -- decode in CUDA graphs over several GPUs, with the GPU/RAM expert tier of
engine/tiered.py: one token per step (T = 1), or a DSpark verify block (T = 6) plus the drafter.

The math is engine/fastdecode.py's (itself engine/model.py's with static buffers); what differs:
  * any T: the ratio-2 compressor pairs the block (behind the pending token on odd start
    positions) and an unpaired last token becomes the next pending one;
  * every layer's state lives on its layer's device, and the step crosses devices between graphs;
  * per layer there are three graphs: A = attention + HC + router, B1 = the GPU-resident routed
    experts + the shared expert, B2 = add the RAM tier's output + the HC residual. Between A and
    B2 the host runs the RAM-tier experts on the router's output, while the GPU runs B1.
  * with a tier that has no RAM part (`tier.all_gpu`, engine/stq_tier.py) the three are captured
    as one graph per layer and the host never waits inside a step: it queues all 40 layers and
    the device crossings, then synchronizes once for the logits (see `fuse`).
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import fp4_moe_sm70 as S  # noqa: E402
import v41_ref as R  # noqa: E402
from decode_attn import decode_attention  # noqa: E402
from engine import model as M  # noqa: E402
from engine.fastdecode import _fp32_lin  # noqa: E402
from engine.hc_sinkhorn import hc_split_sinkhorn  # noqa: E402
from engine import glue_sm70 as G  # noqa: E402

# The decode layer's small kernels fused (engine/glue_sm70.py). Measured on layer 30 with the STQ pack, one
# card, T = 1, in CUDA graphs (tools/tp_layer_proto.py, 2026-12-03): 1367 -> 871 us a layer, 165 -> ~60
# kernels; every fused function against its reference in engine/test_glue_sm70.py. End to end (STQ pack,
# greedy, 5 prompts): 15.4 -> 22.5 tok/s; teacher-forced over 576 positions (tools/glue_tf.py) the fused
# step's logits are KL 7.3e-4 mean / 8.6e-6 median from the torch path's, top-1 99.5 % the same -- the
# order of the SWA replay's KL (5.6e-4). DSV41_GLUE=0 restores the torch path (for A/B runs).
GLUE = os.environ.get("DSV41_GLUE", "1") == "1"

def _select_candidates(logits, compress_lens, topk_blocks, block_size):
    """`Model._select_candidates` without `repeat_interleave`, whose output size is computed on
    the host and so cannot be captured: the block mask is widened with an expand instead."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = ((compress_lens - 1) // block_size)[:, None]
    blocks = torch.arange(num_blocks, device=logits.device)[None, :]
    scores = scores.masked_fill(blocks == last, float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep[..., None].expand(*keep.shape, block_size).flatten(-2)[..., :width]


class SM70Decoder:
    def __init__(self, model: M.Model, tier, use_graphs: bool = True, T: int = 1, dspark_arena=None):
        """T = 1: plain decode. T > 1 with `dspark_arena` (the drafter's 3 x 128 experts on the last
        GPU): DSpark, i.e. `draft` proposes T - 1 tokens and `step` verifies a block of T."""
        self.m, self.tier = model, tier
        self.a = a = model.args
        self.W, self.c = model.W, model.c
        self.use_graphs = use_graphs
        self.T = T
        self.spec = dspark_arena is not None
        self.dspark_arena = dspark_arena
        T = self.T
        self.layer_dev = [str(torch.device(d)) for d in model.layer_dev]
        self.devs = list(dict.fromkeys(self.layer_dev))
        k = a.n_activated_experts
        n_cand = self.c.max_seq + 1
        self.st = {}
        for d in self.devs:
            self.st[d] = {
                "pos": torch.zeros(T, dtype=torch.long, device=d),
                "h": torch.zeros(T, a.hc_mult, a.dim, dtype=R.RDT, device=d),
                "pre_mix": torch.zeros(T, a.hc_mult, dtype=torch.float32, device=d),
                "ffn_pre": torch.zeros(T, a.hc_mult, dtype=torch.float32, device=d),
                "ffn_post": torch.zeros(T, a.hc_mult, dtype=torch.float32, device=d),
                "ffn_comb": torch.zeros(T, a.hc_mult, a.hc_mult, dtype=torch.float32, device=d),
                "y": torch.zeros(T, a.dim, dtype=R.CDT, device=d),
                "route_idx": torch.zeros(T, k, dtype=torch.long, device=d),
                "route_w": torch.zeros(T, k, dtype=torch.float32, device=d),
                "slots": torch.zeros(T, k, dtype=torch.long, device=d),  # lut[route_idx], from G.router
                "moe": torch.zeros(T, a.dim, dtype=torch.float32, device=d),
                "cpu_out": torch.zeros(T, a.dim, dtype=torch.float32, device=d),
                "topk": torch.full((T, a.index_topk), -1, dtype=torch.long, device=d),
                "candidates": torch.zeros(T, n_cand, dtype=torch.bool, device=d),
                "win_off": torch.arange(a.window_size - 1, -1, -1, device=d),
            }
        self.eg_rows = {
            L: torch.zeros(
                T,
                a.engram_n_heads * (a.engram_max_ngram_size - 1),
                a.engram_head_dim,
                dtype=torch.float32,
                device=self.layer_dev[L],
            )
            for L in a.engram_layer_ids
        }
        self.pend_buf, self.kvl_buf, self.sc_buf = {}, {}, {}
        for L in a.kv_source_layers:
            if a.compress_ratios[L] > 1:
                d = self.layer_dev[L]
                self.pend_buf[L] = torch.zeros(2, a.head_dim, dtype=torch.float32, device=d)
                self.kvl_buf[L] = torch.zeros(T, a.head_dim, dtype=torch.float32, device=d)
                self.sc_buf[L] = torch.zeros(T, a.head_dim, dtype=torch.float32, device=d)
        last = self.layer_dev[-1]
        self.logits = torch.zeros(T, a.vocab_size, dtype=torch.float32, device=last)
        self.ar = {d: torch.arange(T, device=d) for d in self.devs}
        if self.spec:
            td = T - 1
            assert all(self.layer_dev[L] == last for L in a.dspark_target_layer_ids)
            self.main_hidden = torch.zeros(T, a.dim * len(a.dspark_target_layer_ids), dtype=torch.float32, device=last)
            self.d_tok = torch.zeros(1, dtype=torch.long, device=last)
            self.d_last = torch.zeros(1, dtype=torch.long, device=last)
            self.d_temp = torch.zeros(1, dtype=torch.float32, device=last)
            self.d_noise = torch.zeros(td, a.vocab_size, dtype=torch.float32, device=last)
            self.d_out = torch.zeros(td, dtype=torch.long, device=last)
            self.d_probs = torch.zeros(td, a.vocab_size, dtype=torch.float32, device=last)
            # the drafter's input rows: the last token's embedding, then the noise token's
            self.d_emb = self.W.embed[torch.full((td,), a.dspark_noise_token_id, device=self.layer_dev[0])].to(last)
            self.d_win_off = torch.arange(a.window_size - 1, -1, -1, device=last)
            self.g_draft = None
        # host side of the RAM tier: pinned copies of the router's output and of the tier's result
        self.h_idx = torch.zeros(T, k, dtype=torch.long, pin_memory=True)
        self.h_w = torch.zeros(T, k, dtype=torch.float32, pin_memory=True)
        self.h_y = torch.zeros(T, a.dim, dtype=torch.float32, pin_memory=True)
        # one per device: a layer's H2D may still be in flight when the next device's layer starts
        self.h_out = {
            d: torch.zeros(T, a.dim, dtype=torch.float32, pin_memory=True) for d in self.devs
        }
        self.graphs: dict[int, list] = {}
        self.pools = {}
        # torch.cuda.graph's default capture stream is one stream, made on whichever device asked
        # first: every other device needs its own or its layers capture onto the wrong GPU
        self.cap_streams = {d: torch.cuda.Stream(device=d) for d in self.devs}
        R.MM_TILE = 0
        self.route_trace: list | None = None  # (layer, router ids) per layer and step, when set
        # One graph per layer (A + B1 + B2) when the tier has no RAM part. With StqTier nothing is ever
        # cold, yet the split path still waited on the host for every layer's router (record an event,
        # synchronize, copy it down: `dec_wait_s` 52 of a 63 ms step). Measured A/B in one load
        # (2026-12-02, STQ pack, T=1): step 63.0-63.9 -> 62.3-62.7 ms, tokens identical. Small, because
        # those waits were hidden behind B1 on the GPU: the step is GPU-bound (the four cards run one
        # after another, ~1.5 ms of kernels a layer; docs/stq-sm70.md). Set False to run the split path
        # anyway (A/B); a route trace needs the router ids on the host, so it also takes the split path.
        self.fuse = bool(getattr(tier, "all_gpu", False))
        # Looped depth (engine/loop.py): the plan the step walks, and the per-token state the loop keeps --
        # the anchor after layer 23 (on the first core layer's card) and s_{T-2} for LoopCD (on the last's).
        self.loop = getattr(model, "loop", None)
        if self.loop is not None:
            c0, c1 = self.loop.core[0], self.loop.core[-1]
            d0, d1 = self.layer_dev[c0], self.layer_dev[c1]
            self.anchor_h = torch.zeros(T, a.hc_mult, a.dim, dtype=R.RDT, device=d0)
            self.anchor_pre = torch.zeros(T, a.hc_mult, dtype=torch.float32, device=d0)
            self.loop_prev = torch.zeros(T, a.hc_mult, a.dim, dtype=R.RDT, device=d1)
            self.plan = self.loop.plan(a.n_layers)
        else:
            self.plan = [("layer", L, 0) for L in range(a.n_layers)]
        self.stats = {
            "steps": 0,
            "step_s": 0.0,
            "cpu_s": 0.0,
            "wait_s": 0.0,
            "launch_s": 0.0,  # host time queueing the layers (in the split path, with its waits)
            "sync_s": 0.0,    # host time waiting at the end of the step for the GPUs to finish
            "cpu_pairs": 0,
            "gpu_pairs": 0,
        }

    # ------------------------------------------------------------------ helpers
    def _freqs(self, d, ratio):
        fc, fw = self.m._freqs[d]
        return fc if ratio else fw

    def _rope(self, x, fq, inverse=False):
        rd = self.a.rope_head_dim
        return torch.cat([x[..., :-rd], R.apply_rotary(x[..., -rd:], fq, inverse=inverse)], dim=-1)

    def _hc_mixes(self, x, hc_fn, hc_scale, hc_base):
        a = self.a
        if GLUE:
            return G.hc_mix(x, hc_fn, hc_scale, hc_base, a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps, a.norm_eps)
        xb = x.flatten(1)
        rsqrt = torch.rsqrt(xb.float().square().mean(-1, keepdim=True) + self.a.norm_eps)
        mixes = _fp32_lin(xb, hc_fn) * rsqrt
        return hc_split_sinkhorn(
            mixes, hc_scale, hc_base, self.a.hc_mult, self.a.hc_sinkhorn_iters, self.a.hc_eps
        )

    # ------------------------------------------------------------------ attention
    def _attention(self, x, w, L, st, sh):
        a = self.a
        T = self.T
        d = self.layer_dev[L]
        pos = st["pos"]
        fq = self._freqs(d, w.ratio)[pos]
        if GLUE:
            return self._attention_glue(x, w, L, st, sh, fq)
        qr = R.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
        q = self._rope(R.dense(qr, w.wq_b).view(T, a.n_heads, a.head_dim), fq)
        kv = self._rope(R.rmsnorm(R.dense(x, w.wkv), w.kv_norm, a.norm_eps), fq)
        ring = self.loop.ring(L) if self.loop is not None else self.c.win[L]
        wpos = pos[:, None] - st["win_off"][None, :]
        ring[pos % M.RING] = kv
        kv1 = ring[wpos.clamp_min(0) % M.RING]
        kv2 = None
        mask = wpos >= 0
        if w.ratio:
            kv2, cmask = self._compressed(x, qr, w, L, st, sh)
            mask = torch.cat([mask, cmask], dim=1)
        o = decode_attention(q, kv1, kv2, mask, w.attn_sink, a.head_dim**-0.5)
        o = self._rope(o, fq, inverse=True).reshape(T, a.o_groups, -1)
        o = R.wo_a_proj(o, w.wo_a)
        return R.dense(o.flatten(1), w.wo_b)

    def _attention_glue(self, x, w, L, st, sh, fq):
        """_attention with the fused kernels: q's norm and RoPE, kv's norm + RoPE + ring write, one gather of
        the window and compressed keys, the sinked softmax, the inverse RoPE."""
        a, T = self.a, self.T
        rd = a.rope_head_dim
        qr = G.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
        q = R.dense(qr, w.wq_b).view(T, a.n_heads, a.head_dim)
        G.rope_(q, fq, rd)
        ring = self.loop.ring(L) if self.loop is not None else self.c.win[L]
        G.norm_rope_ring(R.dense(x, w.wkv), w.kv_norm, a.norm_eps, fq, rd, st["pos"], ring)
        ckv = idx = None
        if w.ratio:
            ckv, idx = self._compressed(x, qr, w, L, st, sh, gather=False)
        o = G.attention(q, ring, st["pos"], a.window_size, ckv, idx, w.attn_sink, a.head_dim ** -0.5)
        G.rope_(o, fq, rd, inverse=True)
        o = R.wo_a_proj(o.reshape(T, a.o_groups, -1), w.wo_a)
        return R.dense(o.flatten(1), w.wo_b)

    def _compressed(self, x, qr, w, L, st, sh, gather: bool = True):
        """sh: {'parity', 'src'} for the graph being built; the source caches are resolved per device."""
        a = self.a
        T = self.T
        r = w.ratio
        c = self.c
        d = self.layer_dev[L]
        pos = st["pos"]
        fc = self.m._freqs[d][0]
        if w.is_kv_source:
            if r > 1:
                kvl, sc = _fp32_lin(x, w.comp_wkv), _fp32_lin(x, w.comp_wgate)
                self.kvl_buf[L].copy_(kvl)
                self.sc_buf[L].copy_(sc)
                buf = self.pend_buf[L]
                par = sh["parity"]
                if par == 1:  # the pending token pairs with this one
                    kv_all = torch.cat([buf[0][None], kvl])
                    sc_all = torch.cat([buf[1][None], sc])
                else:
                    kv_all, sc_all = kvl, sc
                n = kv_all.size(0)
                groups = n // r
                if n % r:  # the last token waits for its partner
                    buf[0].copy_(kvl[T - 1])
                    buf[1].copy_(sc[T - 1])
                if groups:
                    g_kv = kv_all[: groups * r].unflatten(0, (-1, r))
                    g_sc = sc_all[: groups * r].unflatten(0, (-1, r))
                    latent = (g_kv * g_sc.softmax(dim=1)).sum(dim=1)
                    latent = R.rmsnorm(latent.to(R.CDT), w.comp_norm, a.norm_eps)
                else:
                    latent = None
                j0 = (pos[0] - par) // r
            else:
                latent = R.rmsnorm(R.dense(x, w.comp_wkv), w.comp_norm, a.norm_eps)
                j0 = pos[0]
            if latent is not None:
                nj = latent.size(0)
                jidx = j0 + torch.arange(nj, device=d)
                fj = fc[jidx * r]
                if L in self.W.indexers:
                    iw = self.W.indexers[L]
                    kk = R.rmsnorm(R.dense(latent, iw.wk), iw.k_norm, a.norm_eps)
                    c.ik[L][jidx] = self._rope(kk, fj)
                c.ckv[L][jidx] = self._rope(latent, fj)
            sh["src"] = L
        ckv, ik = c.shared_on(sh["src"], d)
        compress_lens = (pos + 1) // r
        if L in self.W.indexers:
            top = self._indexer(x, qr, L, st, compress_lens, ik)
            if top is not st["topk"]:
                st["topk"].copy_(top)
        idx = st["topk"]
        if not gather:  # the fused attention gathers the rows itself (G.attention)
            return ckv, idx
        return ckv[idx.clamp_min(0)], idx >= 0

    def _indexer(self, x, qr, L, st, compress_lens, ik):
        a = self.a
        T = self.T
        iw = self.W.indexers[L]
        d = self.layer_dev[L]
        q = self._rope(
            R.dense(qr, iw.wq_b).view(T, a.index_n_heads, a.index_head_dim),
            self.m._freqs[d][0][st["pos"]],
        )
        wts = R.dense(x, iw.weights_proj).float() * (a.index_head_dim**-0.5 * a.index_n_heads**-0.5)
        sc = torch.einsum("thd,nd->thn", q, ik)
        score = (sc.float().relu_() * wts[:, :, None]).sum(dim=1)  # [T, N]
        cpos = torch.arange(score.size(1), device=d)
        score.masked_fill_(cpos[None, :] >= compress_lens[:, None], float("-inf"))
        cand = st["candidates"]
        if L == a.candidate_source_layer:
            cand[:, : score.size(1)].copy_(
                _select_candidates(
                    score, compress_lens, a.candidate_topk_blocks, a.candidate_block_size
                )
            )
        elif 0 <= a.candidate_source_layer < L:
            score = score.masked_fill(~cand[:, : score.size(1)], float("-inf"))
        idx = score.topk(a.index_topk, dim=-1, sorted=False).indices
        if GLUE:  # the same sort + mask, written straight into st["topk"] (G.sorted_topk_)
            return G.sorted_topk_(idx, compress_lens, st["topk"])
        idx = idx.sort(dim=-1).values
        return torch.where(idx < compress_lens[:, None], idx, torch.full_like(idx, -1))

    # ------------------------------------------------------------------ layer pieces
    def _layer_a(self, L, sh):
        a = self.a
        w = self.W.layers[L]
        st = self.st[self.layer_dev[L]]
        h = st["h"]
        if L in self.W.engram:
            h = R.engram_forward(h, self.eg_rows[L], self.W.engram[L], a)
        if self.spec and L in a.dspark_target_layer_ids:
            i = list(a.dspark_target_layer_ids).index(L)
            self.main_hidden[:, i * a.dim : (i + 1) * a.dim] = h.float().mean(dim=1)
        if GLUE:
            return self._layer_a_glue(L, sh, w, st, h)
        residual = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(
            h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base
        )
        y = R.rmsnorm(R.hc_pre(h, st["pre_mix"]), w.attn_norm, a.norm_eps)
        y = self._attention(y, w, L, st, sh)
        h = R.hc_post(y, residual, attn_post, attn_comb)
        st["h"].copy_(h)
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base)
        st["ffn_pre"].copy_(ffn_pre)
        st["ffn_post"].copy_(ffn_post)
        st["ffn_comb"].copy_(ffn_comb)
        y = R.rmsnorm(R.hc_pre(h, attn_pre), w.ffn_norm, a.norm_eps)
        st["y"].copy_(y)
        scores = F.softplus(
            R.mm(y.float(), w.gate_w)
        ).sqrt()  # fp32, as Model.moe: the gate is full of near-ties
        idx = (scores + w.gate_bias).topk(a.n_activated_experts, dim=-1)[1]
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * a.route_scale
        st["route_idx"].copy_(idx)
        st["route_w"].copy_(wts)

    def _layer_a_glue(self, L, sh, w, st, h):
        a = self.a
        attn_pre, attn_post, attn_comb = self._hc_mixes(h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base)
        y = G.hc_pre_norm(h, st["pre_mix"], w.attn_norm, a.norm_eps)
        y = self._attention(y, w, L, st, sh)
        G.hc_post(y, h, attn_post, attn_comb, out=st["h"])  # h may be st["h"]: the kernel is in-place safe
        h = st["h"]
        hca = (a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps, a.norm_eps)
        G.hc_mix(h, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, *hca,
                 out=(st["ffn_pre"], st["ffn_post"], st["ffn_comb"]))
        G.hc_pre_norm(h, attn_pre, w.ffn_norm, a.norm_eps, out=st["y"])
        G.router(st["y"], w.gate_w, w.gate_bias, self.tier.lut[L], a.n_activated_experts, a.route_scale,
                 idx=st["route_idx"], wts=st["route_w"], slots=st["slots"])

    def _layer_b1(self, L):
        a = self.a
        w = self.W.layers[L]
        d = self.layer_dev[L]
        st = self.st[d]
        slots = st["slots"] if GLUE else self.tier.lut[L][st["route_idx"]]
        ffn = G.expert_ffn if GLUE and getattr(w.sh_w1, "is_stq", False) else R.expert_ffn
        if GLUE and getattr(self.tier, "moe_parts", False):  # StqTier: sum, round and add in one kernel
            parts = self.tier._gpu_moe(st["y"], slots, st["route_w"], d, a.swiglu_limit, parts=True)
            G.moe_combine(parts, ffn(st["y"], w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit), st["moe"])
            return
        hot = self.tier._gpu_moe(st["y"], slots, st["route_w"], d, a.swiglu_limit)
        st["moe"].copy_(hot.float() + ffn(st["y"], w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float())

    def _layer_b2(self, L, ram: bool = True):
        """ram=False (the fused graph): no RAM-tier output to add; cpu_out would be all zeros."""
        st = self.st[self.layer_dev[L]]
        if GLUE:  # the fp32 sum goes in as is: the kernel rounds it to fp16 as `.to(R.CDT)` does
            out = st["moe"] + st["cpu_out"] if ram else st["moe"]
            G.hc_post(out, st["h"], st["ffn_post"], st["ffn_comb"], out=st["h"])
            st["pre_mix"].copy_(st["ffn_pre"])
            return
        out = (st["moe"] + st["cpu_out"] if ram else st["moe"]).to(R.CDT)
        st["h"].copy_(R.hc_post(out, st["h"], st["ffn_post"], st["ffn_comb"]))
        st["pre_mix"].copy_(st["ffn_pre"])

    def _final(self):
        a = self.a
        last = self.layer_dev[-1]
        st = self.st[last]
        if GLUE:
            x = G.hc_pre_norm(st["h"], st["pre_mix"], self.W.norm, a.norm_eps)
        else:
            x = R.rmsnorm(R.hc_pre(st["h"], st["pre_mix"]), self.W.norm, a.norm_eps)
        self.logits.copy_(R.head_logits(x, self.W.head))
        if self.spec:  # the drafter's window KV for every block position (accepted or not, as fastdecode)
            m0 = self.W.mtp[0]
            main_x = R.rmsnorm(R.dense(R.unit_rms(self.main_hidden), m0.main_proj), m0.main_norm, a.norm_eps)
            fq = self.m._freqs[last][1][st["pos"]]
            for k, w in enumerate(self.W.mtp):
                kv = self._rope(R.rmsnorm(R.dense(main_x, w.wkv), w.kv_norm, a.norm_eps), fq)
                self.c.mtp_win[k][st["pos"] % M.RING] = kv

    # ------------------------------------------------------------------ device crossings (host)
    def _cross(self, src: str, dst: str):
        a, b = self.st[src], self.st[dst]
        for key in ("h", "pre_mix", "topk", "candidates", "pos"):
            b[key].copy_(a[key], non_blocking=True)

    def _sync_mirrors(self, L: int, S_: int):
        r = self.a.compress_ratios[L]
        if r == 1:
            self.c.sync_rows(L, S_, self.T)
            return
        par = S_ % r
        groups = (par + self.T) // r
        if groups:
            self.c.sync_rows(L, (S_ - par) // r, groups)

    def _cpu_part(self, L, st):
        """Router output to the host, RAM-tier experts, result back. Runs while B1 is on the GPU."""
        t0 = time.perf_counter()
        self._copied.synchronize()
        self.stats["wait_s"] += time.perf_counter() - t0
        idx = self.h_idx.numpy()
        if self.route_trace is not None:
            self.route_trace.append((L, idx.copy()))
        self.tier.observe(L, idx)
        cs = self.tier.cold_slots(L, idx)
        cold = cs >= 0
        n_cold = int(cold.sum())
        self.stats["cpu_pairs"] += n_cold
        self.stats["gpu_pairs"] += idx.size - n_cold
        h_out = self.h_out[self.layer_dev[L]]
        h_out.zero_()
        if n_cold:
            t0 = time.perf_counter()
            h_out.copy_(
                self.tier._cpu_part(
                    L, self.h_y, self.h_w.numpy(), idx, cs, cold, self.a.swiglu_limit
                )
            )
            self.stats["cpu_s"] += time.perf_counter() - t0
        st["cpu_out"].copy_(h_out, non_blocking=True)

    def _to_host(self, st):
        self.h_idx.copy_(st["route_idx"], non_blocking=True)
        self.h_w.copy_(st["route_w"], non_blocking=True)
        self.h_y.copy_(st["y"], non_blocking=True)
        self._copied = torch.cuda.Event()
        self._copied.record()

    # ------------------------------------------------------------------ capture / step
    def prepare_pending_buffers(self):
        for L, buf in self.pend_buf.items():
            p = self.c.pending.get(L)
            if p is not None:
                buf[0].copy_(p[0])
                buf[1].copy_(p[1])

    def _item_dev(self, it) -> str:
        if it[0] == "layer":
            return self.layer_dev[it[1]]
        if it[0] in ("anchor", "entry"):
            return self.layer_dev[self.loop.core[0]]
        return self.layer_dev[self.loop.core[-1]]  # save, loopcd

    def _loop_op(self, it):
        """A non-layer plan step on the current state (engine/loop.py); all on-device, capturable."""
        from engine.loop import entry_apply, loop_cd

        st = self.st[self._item_dev(it)]
        kind = it[0]
        if kind == "anchor":
            self.anchor_h.copy_(st["h"])
            self.anchor_pre.copy_(st["pre_mix"])
        elif kind == "entry":
            e = self.loop.entry(it[1])
            st["h"].copy_(entry_apply(self.anchor_h, st["h"], e["gs"], e["gm"], e["a"], e["b"]))
            st["pre_mix"].copy_(self.anchor_pre)  # every pass enters with the anchor's pre_mix
        elif kind == "save":
            self.loop_prev.copy_(st["h"])
        elif kind == "loopcd":
            st["h"].copy_(loop_cd(st["h"], self.loop_prev, self.loop.omega))

    def _set_pass(self, it) -> None:
        if self.loop is not None and it[0] == "layer":
            self.loop.set_pass(it[2])

    def _run_eager_layer(self, L, sh, S_):
        """Warm-up / ungraphed path: the same calls the graphs capture, in the same order."""
        st = self.st[self.layer_dev[L]]
        self._layer_a(L, sh)
        if L in self.c.ckv:
            self._sync_mirrors(L, S_)
        self._to_host(st)
        self._layer_b1(L)
        self._cpu_part(L, st)
        self._layer_b2(L)

    def _fused_layer(self, L, sh):
        self._layer_a(L, sh)
        self._layer_b1(L)
        self._layer_b2(L, ram=False)

    def capture(self, parity: int, S_: int, fuse: bool = False):
        """Graph set `(parity, fuse)`: per layer [A, B1, B2], or [A + B1 + B2] when fused."""
        key = (parity, fuse)
        if key in self.graphs:
            return
        parts = (
            (("A+B1+B2", lambda L, sh: self._fused_layer(L, sh)),)
            if fuse
            else (
                ("A", lambda L, sh: self._layer_a(L, sh)),
                ("B1", lambda L, sh: self._layer_b1(L)),
                ("B2", lambda L, sh: self._layer_b2(L)),
            )
        )
        sh = {"parity": parity, "src": None}
        per_layer = []
        prev = self.layer_dev[0]
        for it in self.plan:
            d = self._item_dev(it)
            L = it[1] if it[0] == "layer" else None
            self._set_pass(it)
            torch.cuda.set_device(d)
            if d != prev:
                # the warm-up runs write the caches at st["pos"]: carry the step's position (and a
                # realistic state) across, or they overwrite the previous token's window KV
                self._cross(prev, d)
                prev = d
            # one pool per graph set: the two parities interleave, and a fused and a split set of the
            # same parity are replayed in different orders
            if (d,) + key not in self.pools:
                self.pools[(d,) + key] = torch.cuda.graph_pool_handle()
            pool = self.pools[(d,) + key]
            gs = []
            item_parts = parts if L is not None else (("loop " + it[0], lambda _L, _sh, it=it: self._loop_op(it)),)
            for name, fn in item_parts:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    fn(L, sh)  # warm-up (allocations, JIT) on the real state; the capture repeats it
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(g, pool=pool, stream=self.cap_streams[d]):
                        fn(L, sh)
                except Exception as e:
                    raise RuntimeError(f"capture failed at {it} part {name}: {e}") from e
                gs.append(g)
            per_layer.append(gs)
        last = self.layer_dev[-1]
        torch.cuda.set_device(last)
        gF = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gF, pool=self.pools[(last,) + key], stream=self.cap_streams[last]):
            self._final()
        self.graphs[key] = (per_layer, gF)
        torch.cuda.synchronize()

    def _init_step(self, ids: torch.Tensor, S_: int, engram_rows) -> None:
        a = self.a
        d0 = self.layer_dev[0]
        st0 = self.st[d0]
        torch.cuda.set_device(d0)
        torch.add(self.ar[d0], S_, out=st0["pos"])
        emb = self.W.embed[ids].to(R.RDT)
        st0["h"].copy_(emb.unsqueeze(1).expand(-1, a.hc_mult, -1))
        st0["pre_mix"].zero_()
        st0["pre_mix"][:, 0] = 1.0
        for L, rows in engram_rows.items():
            self.eg_rows[L].copy_(rows)
        self.prepare_pending_buffers()

    @torch.inference_mode()
    def step(self, ids, S_: int, engram_rows) -> torch.Tensor:
        """Run T tokens (an int when T = 1, else T ids) at positions S_.. S_+T-1; returns the
        logits [T, V] (a static buffer)."""
        a = self.a
        T = self.T
        assert self.c.len == S_, (self.c.len, S_)
        t0 = time.perf_counter()
        parity = S_ % 2
        d0 = self.layer_dev[0]
        if isinstance(ids, int):
            ids = torch.tensor([ids], device=d0)
        ids = ids.to(d0)
        assert ids.numel() == T, (ids.numel(), T)
        self._init_step(ids, S_, engram_rows)
        fuse = self.fuse and self.route_trace is None
        key = (parity, fuse)
        if self.use_graphs and key not in self.graphs:
            self.capture(parity, S_, fuse)  # its warm-up runs move the state: start the step again
            self._init_step(ids, S_, engram_rows)
        graphs = self.graphs.get(key) if self.use_graphs else None
        sh = {"parity": parity, "src": None}
        d0 = self.layer_dev[0]
        torch.cuda.set_device(d0)
        prev = d0
        t1 = time.perf_counter()
        for i, it in enumerate(self.plan):
            d = self._item_dev(it)
            if d != prev:
                torch.cuda.set_device(d)
                self._cross(prev, d)
                prev = d
            st = self.st[d]
            if it[0] != "layer":  # a loop step: one graph, no host part
                if graphs is None:
                    self._loop_op(it)
                else:
                    graphs[0][i][0].replay()
                continue
            L = it[1]
            if graphs is None:
                self._set_pass(it)
                self._run_eager_layer(L, sh, S_)
                continue
            if fuse:
                # B1/B2 leave the compressed caches alone, so the mirrors can follow the whole layer;
                # their rows come from S_ on the host, which is why they stay outside the graph
                graphs[0][i][0].replay()
                if L in self.c.ckv:
                    self._sync_mirrors(L, S_)
                self.stats["gpu_pairs"] += T * a.n_activated_experts
                continue
            gA, gB1, gB2 = graphs[0][i]
            gA.replay()
            if L in self.c.ckv:
                self._sync_mirrors(L, S_)
            self._to_host(st)
            gB1.replay()
            self._cpu_part(L, st)
            gB2.replay()
        if graphs is None:
            self._final()
        else:
            graphs[1].replay()
        # host bookkeeping for the compressor's pending token (Caches.rollback layout)
        for L in self.kvl_buf:
            self.c._chunk_inputs[L] = (S_, self.kvl_buf[L], self.sc_buf[L], self.c.pending.get(L))
            self.c.pending[L] = (
                (self.kvl_buf[L][T - 1].clone(), self.sc_buf[L][T - 1].clone())
                if (parity + T) % 2
                else None
            )
        self.c.len = S_ + T
        out = self.logits
        t2 = time.perf_counter()
        torch.cuda.synchronize()
        self.stats["launch_s"] += t2 - t1
        self.stats["sync_s"] += time.perf_counter() - t2
        self.stats["steps"] += 1
        self.stats["step_s"] += time.perf_counter() - t0
        return out

    # ------------------------------------------------------------------ DSpark draft
    def _draft_attention(self, x, w, k, pos):
        a = self.a
        td = x.size(0)
        last = self.layer_dev[-1]
        fq = self.m._freqs[last][1][pos]
        qr = R.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
        q = self._rope(R.dense(qr, w.wq_b).view(td, a.n_heads, a.head_dim), fq)
        kv = self._rope(R.rmsnorm(R.dense(x, w.wkv), w.kv_norm, a.norm_eps), fq)
        ring = self.c.mtp_win[k]
        wpos = self.d_last[0] - self.d_win_off  # [128], the main stream's window
        kv1 = ring[wpos.clamp_min(0) % M.RING][None].expand(td, -1, -1)
        kv2 = kv[None].expand(td, -1, -1)
        mask = torch.cat([(wpos >= 0)[None].expand(td, -1),
                          torch.ones(td, td, dtype=torch.bool, device=last)], dim=1)
        o = decode_attention(q, kv1, kv2, mask, w.attn_sink, a.head_dim**-0.5)
        o = self._rope(o, fq, inverse=True).reshape(td, a.o_groups, -1)
        o = R.wo_a_proj(o, w.wo_a)
        return R.dense(o.flatten(1), w.wo_b)

    def _draft(self):
        """fastdecode._draft on the last GPU: T - 1 drafted tokens into d_out and their draft
        distributions into d_probs (one-hot at temperature 0, gumbel-max with d_noise above)."""
        a = self.a
        td = self.T - 1
        last = self.layer_dev[-1]
        h = self.d_emb.to(R.RDT).unsqueeze(1).repeat(1, a.hc_mult, 1)
        pre_mix = torch.zeros(td, a.hc_mult, device=last)
        pre_mix[:, 0] = 1.0
        pos = self.d_last[0] + 1 + torch.arange(td, device=last)
        for k, w in enumerate(self.W.mtp):
            residual = h
            attn_pre, attn_post, attn_comb = self._hc_mixes(h, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base)
            y = R.rmsnorm(R.hc_pre(h, pre_mix), w.attn_norm, a.norm_eps)
            y = self._draft_attention(y, w, k, pos)
            h = R.hc_post(y, residual, attn_post, attn_comb)
            residual = h
            ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base)
            y = R.rmsnorm(R.hc_pre(h, attn_pre), w.ffn_norm, a.norm_eps)
            scores = F.softplus(R.mm(y.float(), w.gate_w)).sqrt()
            idx = (scores + w.gate_bias).topk(3, dim=-1)[1]
            wts = scores.gather(1, idx)
            wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * a.route_scale
            if getattr(self.dspark_arena, "stq", False):  # engine/stq_tier.StqDrafter: the pack's experts
                out = self.dspark_arena.moe(y, idx, wts, k, a.swiglu_limit)
            else:
                slots = idx.to(torch.int32) + k * 128
                out = S.moe_forward_sm70_cuda(y, slots, wts, self.dspark_arena, a.swiglu_limit).float()
            out += R.expert_ffn(y, w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float()
            h = R.hc_post(out.to(R.CDT), residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre
        w = self.W.mtp[2]
        x = R.rmsnorm(R.hc_pre(h, pre_mix), w.norm, a.norm_eps)
        logits = R.head_logits(x, self.W.head)  # [td, V]
        prev = self.d_tok[0]
        temp = self.d_temp[0]
        for i in range(td):
            bias = F.linear(w.markov_embed[prev.view(1)], w.markov_head).float()[0]
            lg = logits[i] + bias
            greedy = lg.argmax()
            p = torch.softmax(lg / temp.clamp_min(1e-5), dim=-1)
            sampled = (torch.log(p.clamp_min(1e-30)) + self.d_noise[i]).argmax()
            nxt = torch.where(temp > 0, sampled, greedy)
            onehot = torch.zeros_like(p).scatter_(0, greedy.view(1), 1.0)
            self.d_probs[i].copy_(torch.where(temp > 0, p, onehot))
            self.d_out[i] = nxt
            prev = nxt

    @torch.inference_mode()
    def draft(self, tok: int, last_main_pos: int, temperature: float = 0.0):
        """Propose T - 1 tokens after `tok`, whose position is last_main_pos + 1."""
        last = self.layer_dev[-1]
        torch.cuda.set_device(last)
        self.d_emb[0].copy_(self.W.embed[tok])
        self.d_tok.fill_(tok)
        self.d_last.fill_(last_main_pos)
        self.d_temp.fill_(temperature)
        if temperature > 0:
            u = torch.rand_like(self.d_noise).clamp_min(1e-30)
            self.d_noise.copy_(-torch.log(-torch.log(u)))
        t0 = time.perf_counter()
        # a drafter whose experts span several cards (engine/stq_tier.StqDrafter) cannot be one graph
        if not self.use_graphs or not getattr(self.dspark_arena, "graphable", True):
            self._draft()
        else:
            if self.g_draft is None:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    self._draft()
                torch.cuda.current_stream().wait_stream(side)
                self.g_draft = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g_draft, pool=torch.cuda.graph_pool_handle(),
                                      stream=self.cap_streams[last]):
                    self._draft()
            self.g_draft.replay()
        self.stats["draft_s"] = self.stats.get("draft_s", 0.0) + time.perf_counter() - t0
        return self.d_out, self.d_probs
