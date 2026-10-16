"""sm70_decode.py -- single-token decode in CUDA graphs over several GPUs, with the GPU/RAM expert
tier of engine/tiered.py.

The math is engine/fastdecode.py's (itself engine/model.py's with static buffers); what differs:
  * T = 1 (plain decode, no DSpark), so the ratio-2 compressor pairs the new token with the pending
    one on odd positions and parks it as the pending one on even positions;
  * every layer's state lives on its layer's device, and the step crosses devices between graphs;
  * per layer there are three graphs: A = attention + HC + router, B1 = the GPU-resident routed
    experts + the shared expert, B2 = add the RAM tier's output + the HC residual. Between A and
    B2 the host runs the RAM-tier experts on the router's output, while the GPU runs B1.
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

T = 1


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
    def __init__(self, model: M.Model, tier, use_graphs: bool = True):
        self.m, self.tier = model, tier
        self.a = a = model.args
        self.W, self.c = model.W, model.c
        self.use_graphs = use_graphs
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
        self.stats = {
            "steps": 0,
            "step_s": 0.0,
            "cpu_s": 0.0,
            "wait_s": 0.0,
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
        xb = x.flatten(1)
        rsqrt = torch.rsqrt(xb.float().square().mean(-1, keepdim=True) + self.a.norm_eps)
        mixes = _fp32_lin(xb, hc_fn) * rsqrt
        return hc_split_sinkhorn(
            mixes, hc_scale, hc_base, self.a.hc_mult, self.a.hc_sinkhorn_iters, self.a.hc_eps
        )

    # ------------------------------------------------------------------ attention
    def _attention(self, x, w, L, st, sh):
        a = self.a
        d = self.layer_dev[L]
        pos = st["pos"]
        fq = self._freqs(d, w.ratio)[pos]
        qr = R.rmsnorm(R.dense(x, w.wq_a), w.q_norm, a.norm_eps)
        q = self._rope(R.dense(qr, w.wq_b).view(T, a.n_heads, a.head_dim), fq)
        kv = self._rope(R.rmsnorm(R.dense(x, w.wkv), w.kv_norm, a.norm_eps), fq)
        ring = self.c.win[L]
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

    def _compressed(self, x, qr, w, L, st, sh):
        """sh: {'parity', 'src'} for the graph being built; the source caches are resolved per device."""
        a = self.a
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
            st["topk"].copy_(self._indexer(x, qr, L, st, compress_lens, ik))
        idx = st["topk"]
        return ckv[idx.clamp_min(0)], idx >= 0

    def _indexer(self, x, qr, L, st, compress_lens, ik):
        a = self.a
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
        idx = score.topk(a.index_topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idx < compress_lens[:, None], idx, torch.full_like(idx, -1))

    # ------------------------------------------------------------------ layer pieces
    def _layer_a(self, L, sh):
        a = self.a
        w = self.W.layers[L]
        st = self.st[self.layer_dev[L]]
        h = st["h"]
        if L in self.W.engram:
            h = R.engram_forward(h, self.eg_rows[L], self.W.engram[L], a)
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

    def _layer_b1(self, L):
        a = self.a
        w = self.W.layers[L]
        d = self.layer_dev[L]
        st = self.st[d]
        slots = self.tier.lut[L][st["route_idx"]]
        hot = S.moe_forward_sm70_cuda(
            st["y"], slots, st["route_w"], self.tier.arena[d], a.swiglu_limit
        )
        st["moe"].copy_(
            hot.float() + R.expert_ffn(st["y"], w.sh_w1, w.sh_w2, w.sh_w3, a.swiglu_limit).float()
        )

    def _layer_b2(self, L):
        st = self.st[self.layer_dev[L]]
        out = (st["moe"] + st["cpu_out"]).to(R.CDT)
        st["h"].copy_(R.hc_post(out, st["h"], st["ffn_post"], st["ffn_comb"]))
        st["pre_mix"].copy_(st["ffn_pre"])

    def _final(self):
        st = self.st[self.layer_dev[-1]]
        x = R.rmsnorm(R.hc_pre(st["h"], st["pre_mix"]), self.W.norm, self.a.norm_eps)
        self.logits.copy_(R.head_logits(x, self.W.head))

    # ------------------------------------------------------------------ device crossings (host)
    def _cross(self, src: str, dst: str):
        a, b = self.st[src], self.st[dst]
        for key in ("h", "pre_mix", "topk", "candidates", "pos"):
            b[key].copy_(a[key], non_blocking=True)

    def _sync_mirrors(self, L: int, S_: int):
        r = self.a.compress_ratios[L]
        if r == 1:
            self.c.sync_rows(L, S_, 1)
        elif S_ % 2 == 1:
            self.c.sync_rows(L, (S_ - 1) // r, 1)

    def _cpu_part(self, L, st):
        """Router output to the host, RAM-tier experts, result back. Runs while B1 is on the GPU."""
        t0 = time.perf_counter()
        self._copied.synchronize()
        self.stats["wait_s"] += time.perf_counter() - t0
        idx = self.h_idx.numpy()
        cs = self.tier.cpu_slot[L][idx]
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

    def capture(self, parity: int, S_: int):
        if parity in self.graphs:
            return
        sh = {"parity": parity, "src": None}
        per_layer = []
        prev = self.layer_dev[0]
        for L in range(self.a.n_layers):
            d = self.layer_dev[L]
            torch.cuda.set_device(d)
            if d != prev:
                # the warm-up runs write the caches at st["pos"]: carry the step's position (and a
                # realistic state) across, or they overwrite the previous token's window KV
                self._cross(prev, d)
                prev = d
            if (d, parity) not in self.pools:  # one pool per parity: the two graph sets interleave
                self.pools[(d, parity)] = torch.cuda.graph_pool_handle()
            gs = []
            for fn in (
                lambda: self._layer_a(L, sh),
                lambda: self._layer_b1(L),
                lambda: self._layer_b2(L),
            ):
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    fn()  # warm-up (allocations, JIT) on the real state; the capture repeats it
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(g, pool=self.pools[(d, parity)], stream=self.cap_streams[d]):
                        fn()
                except Exception as e:
                    raise RuntimeError(f"capture failed at layer {L} part {'A B1 B2'.split()[len(gs)]}: {e}") from e
                gs.append(g)
            per_layer.append(gs)
        torch.cuda.set_device(self.layer_dev[-1])
        gF = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gF, pool=self.pools[(self.layer_dev[-1], parity)], stream=self.cap_streams[self.layer_dev[-1]]):
            self._final()
        self.graphs[parity] = (per_layer, gF)
        torch.cuda.synchronize()

    def _init_step(self, tok: int, S_: int, engram_rows) -> None:
        a = self.a
        d0 = self.layer_dev[0]
        st0 = self.st[d0]
        torch.cuda.set_device(d0)
        st0["pos"].fill_(S_)
        emb = self.W.embed[torch.tensor([tok], device=d0)].to(R.RDT)
        st0["h"].copy_(emb.unsqueeze(1).expand(-1, a.hc_mult, -1))
        st0["pre_mix"].zero_()
        st0["pre_mix"][:, 0] = 1.0
        for L, rows in engram_rows.items():
            self.eg_rows[L].copy_(rows)
        self.prepare_pending_buffers()

    @torch.inference_mode()
    def step(self, tok: int, S_: int, engram_rows) -> torch.Tensor:
        """Decode one token at position S_; returns the logits row (a view of a static buffer)."""
        a = self.a
        assert self.c.len == S_, (self.c.len, S_)
        t0 = time.perf_counter()
        parity = S_ % 2
        self._init_step(tok, S_, engram_rows)
        if self.use_graphs and parity not in self.graphs:
            self.capture(parity, S_)  # its warm-up runs move the state: start the step again
            self._init_step(tok, S_, engram_rows)
        graphs = self.graphs.get(parity) if self.use_graphs else None
        sh = {"parity": parity, "src": None}
        d0 = self.layer_dev[0]
        torch.cuda.set_device(d0)
        prev = d0
        for L in range(a.n_layers):
            d = self.layer_dev[L]
            if d != prev:
                torch.cuda.set_device(d)
                self._cross(prev, d)
                prev = d
            st = self.st[d]
            if graphs is None:
                self._run_eager_layer(L, sh, S_)
                continue
            gA, gB1, gB2 = graphs[0][L]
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
                None
                if parity == 1
                else (self.kvl_buf[L][T - 1].clone(), self.sc_buf[L][T - 1].clone())
            )
        self.c.len = S_ + T
        out = self.logits[0]
        torch.cuda.synchronize()
        self.stats["steps"] += 1
        self.stats["step_s"] += time.perf_counter() - t0
        return out
