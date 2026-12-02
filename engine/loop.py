"""loop.py -- looped depth for DeepSeek-V4.1-Flash-1017: the stem loop adapters of jasontitus/dsv41-loop-eval.

The article (blog.tiltastech.com, "looped DeepSeek-V4.1") runs the core layers 24..35 more than once per token,
with a small trained adapter (R4-B'@200 was trained against the STQ-1.75bpw pack this engine serves; R5-A
against the release's MXFP4/FP8 weights). Per token:

    prelude 0..23                       stock; its output (h, pre_mix) after layer 23 is the ANCHOR
    pass 0: core 24..35                 stock, the base window ring of each layer
    pass p >= 1: core 24..35            entered with entry_p(anchor, s_{p-1}) and the ANCHOR's pre_mix,
                                        with the core LoRA on and a window ring of its own per layer
    LoopCD                              s_final = loop_cd(s_{T-1}, s_{T-2}, omega) before layer 36
    coda 36..39                         with the coda LoRA on (whenever T > 1)

Everything else stays: layers 21..39 only READ layer 20's compressed KV (they are CED consumers), so a pass
writes nothing global -- only its own 128-token sliding-window ring (separate per pass, or pass 1 would
overwrite the window pass 0 still reads at the next token). The index-source layers 24/28/32 re-run their
indexer each pass on that pass's queries, which happens by itself here: the attention computes it per call.

The math is a port of the kit's `vllm_loop/dsv41_loop/math_ops.py` (`entry_apply`, `loop_cd`, `lora_delta`,
`grouped_wo_a_lora_delta`, the sushi export loader), itself bit-matched to the trainer's exl3_mlx/loop.py.
With every gate and LoRA at zero the loop is the stock model exactly (entry returns the anchor, every pass
equals pass 0, LoopCD of two equal states is the state): that is the "Gate 0" check of
tools/test_loop_gate0.py / `--loop-zero`.

The plan (`LoopAdapter.plan`) is one list both the eager model (prefill, replay) and the graph decoder walk:
("layer", L, p), ("anchor",), ("entry", p), ("save",), ("loopcd",).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import stq_pair1 as SP  # noqa: E402  (the mmap safetensors reader)

ENTRY_EPS = 1e-6


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(anchor, s, gs, gm, a, b):
    """WorkspaceEntry per hyper-connection stream (math_ops.entry_apply): [T, hc, D] in anchor's dtype."""
    af, sf = anchor.float(), s.float()
    rms_af = _rms(af)
    ns, na = sf / _rms(sf), af / rms_af
    s_hat = ns * (rms_af / _rms(ns))
    delta = torch.matmul(torch.matmul(torch.cat((ns, na), dim=-1), a), b)
    return (af + torch.tanh(gs) * (s_hat - af) + gm * delta).to(anchor.dtype)


def loop_cd(final, ref, omega: float):
    """LoopCD-Hidden (math_ops.loop_cd): push `final` away from `ref`, RMS matched back, once rounded."""
    if omega == 0.0:
        return final
    mf, rf = final.float(), ref.float()
    pushed = mf + float(omega) * (mf - rf)
    return (pushed * (_rms(mf) / _rms(pushed))).to(final.dtype)


class LoraLinear:
    """A trunk bank (StqLinear) plus a rank-r LoRA, on only while `active` (the pass decides).

    delta = (scale * ((x_f32 @ A) @ B)).to(out dtype) added to the bank's output (math_ops.lora_delta); the
    grouped wo_a takes one (A, B) per group on that group's slice (grouped_wo_a_lora_delta). tools/v41_ref.py
    dispatches on `is_stq` exactly as for the bare bank, so no call site changes. `active` is read when a CUDA
    graph is captured, so the decoder captures each pass's layers separately.
    """

    is_stq = True

    def __init__(self, base, a: torch.Tensor, b: torch.Tensor, scale: float):
        self.base, self.a, self.b, self.scale = base, a, b, float(scale)
        self.groups, self.d_in, self.d_out = base.groups, base.d_in, base.d_out
        self.active = False

    def apply(self, x: torch.Tensor, out_dtype=None) -> torch.Tensor:
        y = self.base.apply(x, out_dtype)
        if not self.active:
            return y
        lead = x.shape[:-1]
        xf = x.reshape(-1, x.shape[-1]).float()
        if self.groups == 1:
            z = torch.matmul(torch.matmul(xf, self.a), self.b)
        else:
            xg = xf.view(-1, self.groups, self.d_in).transpose(0, 1)          # [G, T, K]
            z = torch.bmm(torch.bmm(xg, self.a), self.b).transpose(0, 1)       # [T, G, N]
            z = z.reshape(-1, self.groups * self.d_out)
        d = (z * self.scale).to(y.dtype)
        return y + d.reshape(*lead, -1)


TARGETS = {  # LayerWeights field -> adapter key under blocks.L.
    "wq_a": "attn.linears.wq_a", "wq_b": "attn.linears.wq_b", "wkv": "attn.linears.wkv", "wo_b": "attn.linears.wo_b",
    "sh_w1": "ffn.shared_experts.w1", "sh_w3": "ffn.shared_experts.w3", "sh_w2": "ffn.shared_experts.w2",
}


class LoopAdapter:
    def __init__(self, adapter_dir: str, W, caches, layer_dev: list[str], depth: int = 2, omega: float = 0.3,
                 zero: bool = False, log=print):
        meta = json.load(open(os.path.join(adapter_dir, "loop.json")))
        assert meta.get("format", "").endswith("dsv41-loop-v1"), meta.get("format")
        self.core = list(range(int(meta["core"][0]), int(meta["core"][1])))
        self.coda = [int(L) for L in meta["coda"]]
        self.trained_passes = int(meta["passes"])
        self.depth, self.omega, self.zero = int(depth), float(omega), bool(zero)
        assert self.depth >= 1
        self.layer_dev = layer_dev
        scale = float(meta["lora_scale"])
        n_layers = len(W.layers)
        assert self.coda == list(range(self.core[-1] + 1, n_layers)), (self.coda, self.core)

        def t(arr, dev):
            x = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(dev)
            return torch.zeros_like(x) if zero else x

        # entry p (1 .. trained_passes-1), on the first core layer's card
        e_dev = layer_dev[self.core[0]]
        et = SP.SafeTensors(os.path.join(adapter_dir, "entry.safetensors"))
        self.entries = {}
        for p in range(1, self.trained_passes):
            self.entries[p] = {k: t(et.get(f"entry.p{p}.{k}"), e_dev) for k in ("gs", "gm", "a", "b")}
        et.close()

        # LoRA wrappers around each core / coda layer's trunk banks
        self.wrapped: dict[int, list[LoraLinear]] = {}
        for part, layers in (("core", self.core), ("coda", self.coda)):
            st = SP.SafeTensors(os.path.join(adapter_dir, part, "adapter.safetensors"))
            for L in layers:
                dev, lw, ws = layer_dev[L], W.layers[L], []
                for field, key in TARGETS.items():
                    base = getattr(lw, field)
                    assert getattr(base, "is_stq", False), f"layer {L} {field}: the loop needs the STQ trunk"
                    ll = LoraLinear(base, t(st.get(f"blocks.{L}.{key}.lora_a"), dev),
                                    t(st.get(f"blocks.{L}.{key}.lora_b"), dev), scale)
                    setattr(lw, field, ll)
                    ws.append(ll)
                g = lw.wo_a.groups
                a = np.stack([st.get(f"blocks.{L}.attn.linears.wo_a.g{i}.lora_a") for i in range(g)])
                b = np.stack([st.get(f"blocks.{L}.attn.linears.wo_a.g{i}.lora_b") for i in range(g)])
                ll = LoraLinear(lw.wo_a, t(a, dev), t(b, dev), scale)
                lw.wo_a = ll
                ws.append(ll)
                self.wrapped[L] = ws
            st.close()

        # a window ring per extra pass for each core layer (the base ring is pass 0's)
        self.win = {p: {L: torch.zeros_like(caches.win[L]) for L in self.core} for p in range(1, self.depth)}
        self.base_win = caches.win
        self.set_pass(0)
        n_bytes = sum(x.numel() * 4 for ws in self.wrapped.values() for ll in ws for x in (ll.a, ll.b))
        log(f"loop: core {self.core[0]}-{self.core[-1]} x{self.depth}, coda {self.coda[0]}-{self.coda[-1]}, "
            f"LoopCD omega {self.omega}, adapter {os.path.basename(adapter_dir.rstrip('/'))} "
            f"({n_bytes / 1e6:.0f} MB of LoRA{', ZEROED (gate 0)' if zero else ''})")

    # ------------------------------------------------------------------ state
    def set_pass(self, p: int) -> None:
        """Core LoRA on for passes >= 1; coda LoRA on whenever the loop runs more than one pass."""
        self.cur = p
        for L in self.core:
            for ll in self.wrapped[L]:
                ll.active = p >= 1
        for L in self.coda:
            for ll in self.wrapped[L]:
                ll.active = self.depth > 1

    def ring(self, L: int) -> torch.Tensor:
        """The window ring layer L uses in the current pass."""
        if self.cur >= 1 and L in self.win.get(self.cur, {}):
            return self.win[self.cur][L]
        return self.base_win[L]

    def entry(self, p: int):
        return self.entries[min(p, self.trained_passes - 1)]  # depth extrapolation clamps (math_ops)

    def plan(self, n_layers: int, first: int = 0):
        """Execution order from layer `first`: ('layer', L, pass), ('anchor',), ('entry', p), ('save',),
        ('loopcd',). 'save' keeps s_{T-2} for LoopCD after the next-to-last pass's last core layer."""
        out = []
        c0, c1 = self.core[0], self.core[-1]
        for L in range(first, c0):
            out.append(("layer", L, 0))
        if first <= c0:
            out.append(("anchor",))
        for p in range(self.depth):
            if p >= 1:
                out.append(("entry", p))
            for L in self.core:
                if L >= first:
                    out.append(("layer", L, p))
            if p == self.depth - 2:
                out.append(("save",))
        if self.depth >= 2 and self.omega != 0.0:
            out.append(("loopcd",))
        for L in range(c1 + 1, n_layers):
            out.append(("layer", L, self.depth - 1))
        return out
