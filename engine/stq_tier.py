"""stq_tier.py -- every routed expert of DeepSeek-V4.1-Flash-1017 on the GPUs, from the STQ-1.75bpw pack.

A drop-in for `engine.tiered.TieredExperts` with no RAM tier: the pack stores the 15,360 routed experts in
119.6 GB, so with the layers split 11/10/10/9 over four V100-32GB every expert is resident and the CPU never
runs one (docs/stq-sm70.md). The rest of the model -- attention, the shared expert, the router, norms,
embedding, head -- is loaded by the engine as usual from the Flash-1017 checkpoint, the one the pack was
quantised from, so this module only swaps the routed experts.

Expert ids. The engine routes with the release's router, in the release's expert order. The pack stores a
layer's experts in rate-group order, with its router rows permuted to match (the rows themselves are the
release's, byte for byte: tools/test_stq_spec1.py measures cos 1.000). So the permutation is read off the
two routers exactly, by matching row bytes, and folded into `lut[L]`: release id -> slot in the device's
bank, where one bank per device holds all of that device's layers back to back.

The interface the engine uses: `lut`, `_gpu_moe` (sm70_decode's graph B1), `forward` (Model.forward,
prefill), `cold_slots` (always -1: nothing is cold), `observe`, `end_step`, `stats`, `layer_dev`.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import stq_moe_sm70 as SM  # noqa: E402
import stq_pair1 as SP  # noqa: E402

# DSpark verify blocks (2..8 tokens) through SM.moe_verify_stq: each expert decoded once for the block's tokens
# routed to it instead of once per pair. Measured: 1.52 -> 1.22 ms a layer in a CUDA graph (real layer 0, ~23
# experts for 42 pairs, as on generated text); greedy DSpark 19.1 -> 20.7 tok/s on code, the same tokens
# (docs/stq-sm70.md). DSV41_VERIFY_GROUPED=0: the per-pair GEMV.
VERIFY_GROUPED = os.environ.get("DSV41_VERIFY_GROUPED", "1") == "1"

N_EXPERTS = 384
PROJS = ("gate_proj", "up_proj", "down_proj")


def _bf16_rows(a: np.ndarray) -> list[bytes]:
    a = np.ascontiguousarray(a.view(np.uint16))
    return [a[i].tobytes() for i in range(a.shape[0])]


def router_permutation(pack_gate: np.ndarray, release_gate: np.ndarray, n: int = N_EXPERTS) -> np.ndarray:
    """pack_of_release[r] = the pack's index of release expert r, by exact row match (bf16 bytes)."""
    where = {}
    for i, row in enumerate(_bf16_rows(pack_gate)):
        assert row not in where, "two identical router rows: the permutation is ambiguous"
        where[row] = i
    out = np.empty(n, dtype=np.int64)
    for r, row in enumerate(_bf16_rows(release_gate)):
        if row not in where:
            raise ValueError(f"release router row {r} has no identical row in the pack: wrong checkpoint?")
        out[r] = where[row]
    assert len(set(out.tolist())) == n
    return out


TRUNK_LINEARS = {  # LayerWeights field -> the pack's trunk bank
    "wq_a": "attn.wq_a", "wq_b": "attn.wq_b", "wkv": "attn.wkv", "wo_a": "attn.wo_a", "wo_b": "attn.wo_b",
    "sh_w1": "ffn.shared_experts.w1", "sh_w2": "ffn.shared_experts.w2", "sh_w3": "ffn.shared_experts.w3",
}


class HostEmbedding:
    """The token embedding in page-locked host memory, gathered per call and copied to the ids' device.

    Measured (2026-12-02): with every STQ expert on the cards, cuda:0 kept 0.7 GiB free and a 2,048-token
    prefill ran out of memory in the sparse attention's gather (256 MiB). The embedding is 1.3 GB of cuda:0
    and every lookup of it happens outside the decoder's CUDA graphs (the step's input, the prefill's), a few
    rows at a time, so it costs one small host gather and copy per step to give that memory back.
    """

    def __init__(self, table: torch.Tensor):
        self.dtype = table.dtype
        self.shape = table.shape
        self.table = table.to("cpu").pin_memory()

    def __getitem__(self, ids):
        if isinstance(ids, int):
            return self.table[ids]
        dev = ids.device
        rows = self.table[ids.to("cpu")]
        return rows.pin_memory().to(dev, non_blocking=True)


def swap_trunk(W, pack_dir: str, layer_dev: list[str], log=print) -> None:
    """Replace the release's FP8 trunk linears of every layer, and the bf16 head, by the pack's STQ banks.

    Measured, first full load (2026-12-02): with the FP8 trunk and every STQ expert resident, cuda:0 had
    0.3 GiB free and the decoder's graph capture ran out of memory. The STQ trunk is half the FP8 one
    (~81 MB a layer instead of ~162) and the STQ head 0.5 GB instead of 1.3 -- and it is the trunk the pack
    and the looped-depth adapter were made with. The compressor, indexer and Engram projections the pack
    also stores as trellis stay the release's: they are small and their call sites differ.
    """
    import stq_trunk_sm70 as ST

    t0 = time.time()
    freed = 0
    for L, lw in enumerate(W.layers):
        dev = layer_dev[L]
        st = SP.SafeTensors(os.path.join(pack_dir, f"model-trunk-{L:02d}.safetensors"))
        for field, base in TRUNK_LINEARS.items():
            old = getattr(lw, field)
            freed += sum(t.numel() * t.element_size() for t in vars(old).values() if torch.is_tensor(t)) \
                if not torch.is_tensor(old) else old.numel() * old.element_size()
            setattr(lw, field, ST.StqLinear.from_pack(st, f"layers.{L}.{base}", dev))
            del old
        st.close()
    head_dev = layer_dev[-1]
    # the DSpark stages' trunk (loaded only with --spec), next to the head on the last card
    for k, mw in enumerate(getattr(W, "mtp", []) or []):
        st = SP.SafeTensors(os.path.join(pack_dir, f"model-mtp-trunk-{k}.safetensors"))
        fields = dict(TRUNK_LINEARS, **({"main_proj": "main_proj"} if hasattr(mw, "main_proj") else {}))
        for field, base in fields.items():
            name = f"mtp.{k}.{base}"
            if name + ".trellis" not in st.header:
                continue
            old = getattr(mw, field)
            freed += sum(t.numel() * t.element_size() for t in vars(old).values() if torch.is_tensor(t)) \
                if not torch.is_tensor(old) else old.numel() * old.element_size()
            setattr(mw, field, ST.StqLinear.from_pack(st, name, head_dev))
            del old
        st.close()
    g = SP.SafeTensors(os.path.join(pack_dir, "model-globals.safetensors"))
    old = W.head
    W.head = ST.StqLinear.from_pack(g, "head", head_dev)
    del old
    g.close()
    W.embed = HostEmbedding(W.embed)  # 1.3 GB of cuda:0 back (see HostEmbedding)
    for d in dict.fromkeys(layer_dev):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
    log(f"STQ trunk: {len(W.layers)} layers x {len(TRUNK_LINEARS)} linears and the head swapped in "
        f"({time.time() - t0:.0f}s, ~{freed / 1e9:.1f} GB of FP8 freed)")


class StqDrafter:
    """The DSpark drafter's routed experts (3 stages x 128, PAIR1 n=32, ~3.4 GB) from the pack, on the cards
    that have room -- the `dspark_arena` engine/sm70_decode.py's draft hands its MoE to.

    Measured (2026-12-02): with every main expert resident (layers 11/10/10/9) cuda:3 has ~3.2 GiB free, and
    no contiguous layer split leaves room there for the drafter's 3.85 GB (trunk + experts) without pushing
    another card below zero (layers are 2.6-3.7 GB each). So the experts fill the last card first, stage by
    stage, and whatever does not fit goes to the other cards: a stage whose experts sit on more than one card
    runs its MoE on each and sums (a slot a card does not hold is -1, which contributes nothing). Then the
    draft cannot be one CUDA graph (`graphable` False) and runs eagerly; the draft is ~3 % of a step's work.
    Speculative decoding is lossless, so none of this can change an answer, only how many drafts are taken.
    """

    stq = True
    N_STAGE = 128

    def __init__(self, pack_dir: str, release_dir: str, release_index: dict, W, devices: list[str],
                 reserve_gib: dict, log=print):
        """devices: the cards in fill order (the last layer's first). reserve_gib: free memory each must keep."""
        SM.ext()
        self.last = devices[0]
        n_stages = len(W.mtp)
        rel_open: dict[str, SP.SafeTensors] = {}

        def release(name):
            f = release_index[name]
            if f not in rel_open:
                rel_open[f] = SP.SafeTensors(os.path.join(release_dir, f))
            return rel_open[f].get(name)

        stages, self.perm = [], []
        for k in range(n_stages):
            st = SP.SafeTensors(os.path.join(pack_dir, f"model-mtp-{k}.safetensors"))
            tr = SP.SafeTensors(os.path.join(pack_dir, f"model-mtp-trunk-{k}.safetensors"))
            perm = router_permutation(tr.get(f"mtp.{k}.ffn.gate.weight"), release(f"mtp.{k}.ffn.gate.weight"),
                                      n=self.N_STAGE)
            self.perm.append(torch.from_numpy(perm).to(self.last))
            pre = f"mtp.{k}.mlp.switch_mlp"
            per_proj = {}
            for p in PROJS:
                gs = sorted({x.split(".")[5] for x in st.keys() if x.startswith(f"{pre}.{p}.")}, key=lambda g: int(g[1:]))
                tpm = np.concatenate([st.get(f"{pre}.{p}.{g}.trellis_pm") for g in gs])
                suh = np.concatenate([st.get(f"{pre}.{p}.{g}.suh") for g in gs])
                svh = np.concatenate([st.get(f"{pre}.{p}.{g}.svh") for g in gs])
                per_proj[p] = (tpm, suh, svh)
            stages.append(per_proj)
        e_bytes = sum(int(np.prod(stages[0][p][0].shape[1:])) * 2 for p in PROJS)

        # place the n_stages * 128 experts, stage-major, filling the cards in order
        order = [(k, e) for k in range(n_stages) for e in range(self.N_STAGE)]
        at, self.place = 0, {}
        for dev in devices:
            free = torch.cuda.mem_get_info(dev)[0] - reserve_gib.get(dev, 0.6) * 2**30
            fit = max(0, int(free // e_bytes))
            take = order[at:at + fit]
            if take:
                self.place[dev] = take
            at += len(take)
            if at == len(order):
                break
        if at < len(order):
            raise RuntimeError(f"DSpark experts: {len(order) - at} of {len(order)} do not fit in the free memory")

        self.ex, self.lut, self.stage_devs = {}, {}, [[] for _ in range(n_stages)]
        for dev, take in self.place.items():
            lut = np.full(n_stages * self.N_STAGE, -1, dtype=np.int32)
            groups = {p: [] for p in PROJS}
            for k in range(n_stages):
                es = np.array([e for kk, e in take if kk == k], dtype=np.int64)
                if es.size == 0:
                    continue
                self.stage_devs[k].append(dev)
                base = int((lut >= 0).sum())
                lut[k * self.N_STAGE + es] = base + np.arange(es.size, dtype=np.int32)
                for p in PROJS:
                    tpm, suh, svh = stages[k][p]
                    groups[p].append((tpm[es], suh[es], svh[es]))
            with torch.cuda.device(dev):
                banks = [_DeviceBank.build([groups[p]], dev) for p in PROJS]
                torch.cuda.synchronize()
            self.ex[dev] = SM.StqExperts(*banks)
            self.lut[dev] = torch.from_numpy(lut).to(dev)
        for f in rel_open.values():
            f.close()
        self.graphable = all(len(ds) == 1 and ds[0] == self.last for ds in self.stage_devs)
        log("DSpark experts (STQ): " + ", ".join(f"{d} {len(t)}" for d, t in self.place.items()) +
            ("; draft in a CUDA graph" if self.graphable else "; draft runs eagerly (experts on several cards)"))

    def moe(self, y: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor, k: int, limit: float) -> torch.Tensor:
        """Stage k's routed MoE for y [td, D] on the last card; idx [td, 3] release expert ids. fp32 [td, D]."""
        pk = (self.perm[k][idx] + k * self.N_STAGE).to(torch.int64)
        out = None
        for dev in self.stage_devs[k]:
            sl = self.lut[dev][pk.to(dev)]
            part = SM.moe_forward_stq(y.to(dev).to(torch.float16).contiguous(), sl, wts.to(dev).float(),
                                      self.ex[dev], limit)
            part = part.to(self.last).float()
            out = part if out is None else out + part
        return out


class _DeviceBank:
    """One projection of all routed experts of a device's layers, built straight into GPU memory."""

    @staticmethod
    def build(layer_groups, device) -> SM.StqBank:
        """layer_groups: per layer, [(trellis_pm, suh, svh)] in pack order; layers back to back."""
        groups = [g for gs in layer_groups for g in gs]
        total = sum(int(np.prod(t.shape)) for t, _, _ in groups)            # halfwords
        words = torch.empty(total, dtype=torch.int16, device=device)
        offs, rates, suhs, svhs = [], [], [], []
        at = 0                                                                # halfwords
        for tpm, suh, svh in groups:
            e, q, it, two, n = tpm.shape
            per = q * it * two * n
            src = torch.from_numpy(np.array(tpm, copy=True).reshape(-1).view(np.int16))  # off the read-only mmap
            words[at:at + e * per].copy_(src, non_blocking=False)
            offs += [(at + i * per) // 2 for i in range(e)]                  # u32 words
            rates += [n] * e
            at += e * per
            suhs.append(np.asarray(suh, np.float16))
            svhs.append(np.asarray(svh, np.float16))
        d_in, d_out = groups[0][0].shape[2] * 16, groups[0][0].shape[1] * 32
        return SM.StqBank(words, torch.tensor(offs, dtype=torch.int64, device=device),
                          torch.tensor(rates, dtype=torch.int32, device=device),
                          torch.from_numpy(np.concatenate(suhs)).to(device),
                          torch.from_numpy(np.concatenate(svhs)).to(device), d_in, d_out)


class StqTier:
    DECODE_PAIRS = 64  # above this a call is prefill-sized (a DSpark block of 6 x 6 = 36 stays below)
    # Nothing is ever cold: engine/sm70_decode.py then runs each layer as one CUDA graph, with no host
    # round trip for a RAM tier (TieredExperts has no such attribute and keeps the split graphs).
    all_gpu = True

    def __init__(self, pack_dir: str, release_dir: str, release_index: dict, layer_dev: list[str],
                 log=print, prefill_pairs: int = 3072, splits: int = 4):
        """prefill_pairs: pairs per prefill kernel call (512 tokens x 6); its scratch is
        ~(2 * 5120 * 4 + 3 * 5120 * 2 + 2304 * 2) B a pair = ~270 MB at 3072."""
        self.layer_dev = [str(torch.device(d)) for d in layer_dev]
        self.prefill_pairs, self.splits = prefill_pairs, splits
        self.stats = {"gpu_pairs": 0, "cpu_pairs": 0, "wait_s": 0.0, "cpu_s": 0.0, "cold_loads": 0}
        cfg = json.load(open(os.path.join(pack_dir, "config.json")))
        eq = cfg.get("expert_quant", {})
        assert eq.get("format") == "stq" and eq.get("codebook") == "pair1" and eq.get("tile_order") == "pair_major", eq
        SM.ext()  # build/load the kernels now: never inside a CUDA graph capture

        n_layers = len(self.layer_dev)
        rel_open: dict[str, SP.SafeTensors] = {}

        def release(name):
            f = release_index[name]
            if f not in rel_open:
                rel_open[f] = SP.SafeTensors(os.path.join(release_dir, f))
            return rel_open[f].get(name)

        self.ex: dict[str, SM.StqExperts] = {}
        self.lut: list[torch.Tensor] = [None] * n_layers
        t0 = time.time()
        for dev in dict.fromkeys(self.layer_dev):
            layers = [L for L in range(n_layers) if self.layer_dev[L] == dev]
            per_proj = {p: [] for p in PROJS}
            base = 0
            for L in layers:
                st = SP.SafeTensors(os.path.join(pack_dir, f"model-layer-{L:02d}.safetensors"))
                tr = SP.SafeTensors(os.path.join(pack_dir, f"model-trunk-{L:02d}.safetensors"))
                perm = router_permutation(tr.get(f"layers.{L}.ffn.gate.weight"), release(f"layers.{L}.ffn.gate.weight"))
                self.lut[L] = torch.from_numpy(perm + base).to(dev)
                pre = f"model.layers.{L}.mlp.switch_mlp"
                count = 0
                for p in PROJS:
                    gs = sorted({k.split(".")[6] for k in st.keys() if k.startswith(f"{pre}.{p}.")},
                                key=lambda g: int(g[1:]))
                    groups = [(st.get(f"{pre}.{p}.{g}.trellis_pm"), st.get(f"{pre}.{p}.{g}.suh"),
                               st.get(f"{pre}.{p}.{g}.svh")) for g in gs]
                    per_proj[p].append(groups)
                    count = sum(t.shape[0] for t, _, _ in groups)
                assert count == N_EXPERTS, (L, count)
                base += N_EXPERTS
            with torch.cuda.device(dev):
                banks = [_DeviceBank.build(per_proj[p], dev) for p in PROJS]
                torch.cuda.synchronize()
            self.ex[dev] = SM.StqExperts(*banks)
            gb = sum(b.words.numel() * 2 + (b.suh.numel() + b.svh.numel()) * 2 for b in banks) / 1e9
            log(f"STQ experts of layers {layers[0]}-{layers[-1]} on {dev}: {gb:.1f} GB ({time.time() - t0:.0f}s)")
        for f in rel_open.values():
            f.close()

    # ------------------------------------------------------------------ the TieredExperts interface
    moe_parts = True  # _gpu_moe(..., parts=True) for decode-sized calls (sm70_decode._layer_b1 with the glue)

    def _gpu_moe(self, y, slots, weights, dev, limit, parts: bool = False):
        """y [T, D], slots [T, k] (bank slots, via lut), weights [T, k] -> fp16 [T, D]; with `parts` (decode-sized
        calls only) the per-pair fp32 rows [k*T, D] before the sum, for glue_sm70.moe_combine.

        Decode-sized calls (at most DECODE_PAIRS pairs: a step, a DSpark block) need no host sync, so they capture
        in a CUDA graph: a step takes the per-pair GEMV, a DSpark block the pairs grouped by expert on the device
        (VERIFY_GROUPED). Anything larger is a prefill chunk: its pairs are grouped
        by expert on the host and each expert is decoded once per 8 of its pairs (moe_prefill_stq), in calls
        of at most `prefill_pairs` pairs to bound the scratch (~45 MB per 512 pairs)."""
        ex = self.ex[dev]
        y16 = y.to(torch.float16).contiguous()
        T, k = slots.shape
        if T * k <= self.DECODE_PAIRS:
            if VERIFY_GROUPED and 1 < T <= SM.VERIFY_TOKENS:
                return SM.moe_verify_stq(y16, slots, weights, ex, limit, splits=4, return_parts=parts)
            return SM.moe_forward_stq(y16, slots, weights, ex, limit, splits=self.splits, return_parts=parts)
        assert not parts, "parts only for decode-sized calls"
        step = max(1, self.prefill_pairs // k)
        return torch.cat([SM.moe_prefill_stq(y16[i:i + step], slots[i:i + step], weights[i:i + step], ex, limit)
                          for i in range(0, T, step)])

    def forward(self, L: int, y: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, limit: float) -> torch.Tensor:
        """Y [T, D], router indices/weights [T, k] (release ids) -> fp32 [T, D] routed output."""
        dev = self.layer_dev[L]
        self.stats["gpu_pairs"] += indices.numel()
        return self._gpu_moe(y, self.lut[L][indices], weights.float(), dev, limit).float()

    def cold_slots(self, L: int, idx: np.ndarray) -> np.ndarray:
        return np.full(idx.shape, -1, dtype=np.int64)

    def observe(self, L: int, idx: np.ndarray) -> None:
        pass

    def end_step(self) -> None:
        pass
