"""tiered.py -- the routed experts split between GPU HBM and host DDR4, for boxes where neither holds
all 288.8 GB but both together do (4x V100-32GB + 256 GB, NOTES: docs/sm70-port.md).

Every expert is resident somewhere, in the checkpoint's own FP4 bytes, and nothing is streamed:
  * hot experts (the most-routed per layer, from a routing trace) sit in a per-device arena and run
    in `fp4_moe_sm70`'s CUDA kernels (decode) or the dequant fallback (prefill);
  * every other expert sits in one NUMA-interleaved host arena and runs in `fp4_expert_cpu`'s int8
    AVX2 kernels, while the GPU works on the hot part of the same layer.

The GPU side sees a cold expert as slot -1 and skips it; the CPU side gets the router's indices,
weights and the layer input through a side stream, so waiting for them does not wait for the GPU's
own MoE kernel.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import fp4_expert_cpu as C  # noqa: E402
import fp4_moe_sm70 as S  # noqa: E402
from engine import experts as EX  # noqa: E402
from engine import moe_fallback as K  # noqa: E402

N_EXPERTS = 384
ARENA_FIELDS = ("w1", "s1", "w3", "s3", "w2", "s2")
PACK_CHUNK = 256 << 20


def _pack_meta(path: str) -> dict | None:
    import json

    try:
        return json.load(open(path + ".json"))
    except (OSError, ValueError):
        return None


def save_pack(path: str, arena, keys: list) -> None:
    """Write an arena's six tensors back to back, plus a sidecar naming the experts in slot order.
    Read back sequentially, a 177 GB tier loads in about a minute from NVMe instead of twenty
    from the shards.
    """
    import json

    tmp = path + ".tmp"
    # a stale pack is replaced, not kept alongside: two 180 GB packs do not fit next to each other
    for stale in (path, path + ".json", tmp):
        if os.path.exists(stale):
            os.remove(stale)
    need = sum(getattr(arena, name).numel() for name in ARENA_FIELDS)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if free < need + (10 << 30):
        print(
            f"pack {path} not written: {need / 1e9:.0f} GB needed, {free / 1e9:.0f} GB free",
            flush=True,
        )
        return
    with open(tmp, "wb") as f:
        for name in ARENA_FIELDS:
            t = getattr(arena, name).view(-1)
            for o in range(0, t.numel(), PACK_CHUNK):
                f.write(t[o : o + PACK_CHUNK].cpu().numpy().tobytes())
    os.replace(tmp, path)
    json.dump({"keys": [list(k) for k in keys]}, open(path + ".json", "w"))


def load_pack(path: str, arena, keys: list) -> bool:
    """Fill `arena` from a pack written by `save_pack` for exactly these experts; False if absent."""
    meta = _pack_meta(path)
    if meta is None or [tuple(k) for k in meta["keys"]] != [tuple(k) for k in keys]:
        return False
    stage = torch.empty(PACK_CHUNK, dtype=torch.uint8, pin_memory=True)
    with open(path, "rb", buffering=0) as f:
        for name in ARENA_FIELDS:
            t = getattr(arena, name).view(-1)
            n = t.numel()
            for o in range(0, n, PACK_CHUNK):
                m = min(PACK_CHUNK, n - o)
                if t.is_cuda:
                    got = f.readinto(memoryview(stage.numpy())[:m])
                    t[o : o + m].copy_(stage[:m])
                else:
                    got = f.readinto(memoryview(t[o : o + m].numpy()))
                assert got == m, (path, name, o, got, m)
    return True


def rank_hot(coverage_json: str, n_layers: int, per_layer: list[int]) -> dict[int, list[int]]:
    """The `per_layer[L]` most-routed experts of each layer, from a routing trace's counts."""
    import json

    pl = json.load(open(coverage_json))["per_layer"]
    out = {}
    for L in range(n_layers):
        counts = pl[str(L)]["counts"]
        order = sorted(range(N_EXPERTS), key=lambda e: -counts[e])
        out[L] = sorted(order[: per_layer[L]])
    return out


class TieredExperts:
    def __init__(
        self,
        store: EX.ExpertStore,
        layer_dev: list[str],
        hot: dict[int, list[int]],
        lazy_cold: bool = False,
        io_threads: int = 12,
        max_tokens: int = 2048,
        log=print,
        hot_pack_dir: str | None = None,
        cold_pack: str | None = None,
    ):
        """`hot_pack_dir` / `cold_pack`: where to read the tiers' packs from, or write them to after a
        load from the shards. A pack only matches the exact expert placement it was written for.
        """
        self.store = store
        self.layer_dev = [str(torch.device(d)) for d in layer_dev]
        self.n_layers = len(layer_dev)
        self.log = log
        self.stats = {"gpu_pairs": 0, "cpu_pairs": 0, "cpu_s": 0.0, "wait_s": 0.0, "cold_loads": 0}

        hot_keys: dict[str, list[tuple[int, int]]] = {}
        for L in range(self.n_layers):
            hot_keys.setdefault(self.layer_dev[L], []).extend((L, e) for e in hot.get(L, []))
        self.arena: dict[str, K.ExpertArena] = {}
        gpu_slot: dict[tuple[int, int], int] = {}
        for dev, keys in hot_keys.items():
            self.arena[dev] = K.ExpertArena(max(1, len(keys)), dev)
            for i, k in enumerate(keys):
                gpu_slot[k] = i
        self.gpu_slot = gpu_slot
        self.lut = {}
        for L in range(self.n_layers):
            lut = torch.full((N_EXPERTS,), -1, dtype=torch.int32)
            for e in hot.get(L, []):
                lut[e] = gpu_slot[(L, e)]
            self.lut[L] = lut.to(self.layer_dev[L])

        hot_set = {(L, e) for L in range(self.n_layers) for e in hot.get(L, [])}
        cold = [
            (L, e) for L in range(self.n_layers) for e in range(N_EXPERTS) if (L, e) not in hot_set
        ]
        self.cpu_slot = np.full((self.n_layers, N_EXPERTS), -1, dtype=np.int64)
        for i, (L, e) in enumerate(cold):
            self.cpu_slot[L, e] = i
        self.cpu_arena = C.ExpertArenaCPU(len(cold))
        self.cpu_loaded = np.zeros(len(cold), dtype=bool)
        self.kernels = C.kernels()
        self.pool = ThreadPoolExecutor(io_threads, thread_name_prefix="tier-load")

        t0 = time.time()
        packed = 0
        for dev, keys in hot_keys.items():
            path = (
                os.path.join(hot_pack_dir, f"hot-{dev.replace(':', '')}.pack")
                if hot_pack_dir
                else None
            )
            if path and load_pack(path, self.arena[dev], keys):
                packed += 1
                continue
            list(self.pool.map(lambda k: self._load_gpu(k, gpu_slot[k]), keys))
            if path:
                os.makedirs(hot_pack_dir, exist_ok=True)
                save_pack(path, self.arena[dev], keys)
        log(
            f"tier: {len(gpu_slot)} hot experts on {len(self.arena)} GPUs "
            f"({len(gpu_slot) * EX.EXPERT_BYTES / 1e9:.1f} GB, {packed} from packs) in {time.time() - t0:.0f}s"
        )
        if not lazy_cold:
            t0 = time.time()
            if cold_pack and load_pack(cold_pack, self.cpu_arena, cold):
                self.cpu_loaded[:] = True
                src = "pack"
            else:
                list(self.pool.map(lambda k: self._load_cpu(*k), cold))
                src = "shards"
                if cold_pack:
                    os.makedirs(os.path.dirname(cold_pack), exist_ok=True)
                    save_pack(cold_pack, self.cpu_arena, cold)
            log(
                f"tier: {len(cold)} cold experts in RAM ({len(cold) * EX.EXPERT_BYTES / 1e9:.1f} GB, "
                f"interleaved {self.cpu_arena.interleaved}) from {src} in {time.time() - t0:.0f}s"
            )

        # side streams and pinned buffers for the host copies of the router's output
        self.side = {dev: torch.cuda.Stream(device=dev) for dev in self.arena}
        self.max_tokens = max_tokens
        self.pin_idx = torch.empty(max_tokens * 8, dtype=torch.int64, pin_memory=True)
        self.pin_w = torch.empty(max_tokens * 8, dtype=torch.float32, pin_memory=True)
        self.pin_y = torch.empty(max_tokens * 5120, dtype=torch.float32, pin_memory=True)

    # ------------------------------------------------------------------ quality experiments
    @torch.no_grad()
    def simulate_codebook(self, targets: dict[int, list[int]], bits: int = 3) -> int:
        """Re-quantize the experts in `targets` in place to a `bits`-bit per-row codebook of the FP4
        grid (engine/codebook_sim.py), wherever they live. The arithmetic is the packed format's
        (cb3 at bits=3), so the FP4 kernels then compute what that format would; nothing is saved in
        memory. Irreversible for this process. Returns the number of experts changed."""
        from engine.codebook_sim import CodebookSim

        sims = {}
        done = 0
        for L, experts in targets.items():
            dev = self.layer_dev[L]
            sim = sims.get(dev) or sims.setdefault(dev, CodebookSim(bits, dev))
            for e in experts:
                if (L, e) in self.gpu_slot:
                    sim.requant_slot(self.arena[dev], self.gpu_slot[(L, e)])
                else:
                    slot = int(self.cpu_slot[L, e])
                    for wn, sn in (("w1", "s1"), ("w2", "s2"), ("w3", "s3")):
                        w = getattr(self.cpu_arena, wn)[slot]
                        sc = getattr(self.cpu_arena, sn)[slot].to(dev)
                        w.copy_(sim.requant_packed(w.to(dev), sc).cpu())
                done += 1
        torch.cuda.synchronize()
        return done

    # ------------------------------------------------------------------ loading
    def _load_gpu(self, key: tuple[int, int], slot: int) -> None:
        dev = self.layer_dev[key[0]]
        arena = self.arena[dev]

        def sink(v):
            with torch.cuda.device(dev):
                arena.load_slot(
                    slot,
                    v[0].view(*EX.W13_SHAPE),
                    v[1].view(*EX.S13_SHAPE),
                    v[2].view(*EX.W2_SHAPE),
                    v[3].view(*EX.S2_SHAPE),
                    v[4].view(*EX.W13_SHAPE),
                    v[5].view(*EX.S13_SHAPE),
                )
                torch.cuda.current_stream().synchronize()

        self.store._read_leased(key[0], key[1], None, sink)

    def _load_cpu(self, L: int, e: int) -> None:
        slot = int(self.cpu_slot[L, e])

        def sink(v):
            self.cpu_arena.load_slot(
                slot,
                v[0].view(*EX.W13_SHAPE),
                v[1].view(*EX.S13_SHAPE),
                v[2].view(*EX.W2_SHAPE),
                v[3].view(*EX.S2_SHAPE),
                v[4].view(*EX.W13_SHAPE),
                v[5].view(*EX.S13_SHAPE),
            )

        self.store._read_leased(L, e, None, sink)
        self.cpu_loaded[slot] = True

    # ------------------------------------------------------------------ forward
    def forward(
        self, L: int, y: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, limit: float
    ) -> torch.Tensor:
        """Y [T, D] (compute dtype), router indices/weights [T, K] -> fp32 [T, D] routed output."""
        dev = self.layer_dev[L]
        T, k = indices.shape
        n = T * k
        assert T <= self.max_tokens, (T, self.max_tokens)
        ready = torch.cuda.Event()
        ready.record()
        side = self.side[dev]
        with torch.cuda.stream(side):
            side.wait_event(ready)
            idx_h = self.pin_idx[:n].view(T, k)
            w_h = self.pin_w[:n].view(T, k)
            y_h = self.pin_y[: T * y.size(1)].view(T, y.size(1))
            idx_h.copy_(indices, non_blocking=True)
            w_h.copy_(weights, non_blocking=True)
            y_h.copy_(y, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record(side)

        slots = self.lut[L][indices]
        if n <= S.CUDA_MAX_PAIRS:
            gpu = S.moe_forward_sm70_cuda(
                y.to(torch.float16).contiguous(), slots, weights, self.arena[dev], limit
            )
        else:
            gpu = K.moe_forward(y, slots, weights, self.arena[dev], limit)

        t0 = time.perf_counter()
        copied.synchronize()
        self.stats["wait_s"] += time.perf_counter() - t0
        cs = self.cpu_slot[L][idx_h.numpy()]  # [T, k], -1 = on the GPU
        cold = cs >= 0
        n_cold = int(cold.sum())
        self.stats["gpu_pairs"] += n - n_cold
        self.stats["cpu_pairs"] += n_cold
        if n_cold == 0:
            return gpu.float()
        t0 = time.perf_counter()
        out = self._cpu_part(L, y_h, w_h.numpy(), idx_h.numpy(), cs, cold, limit)
        self.stats["cpu_s"] += time.perf_counter() - t0
        return gpu.float() + out.to(dev, non_blocking=True)

    def _cpu_part(self, L, y_h, w_np, idx_np, cs, cold, limit) -> torch.Tensor:
        T, D = y_h.shape
        out = torch.zeros(T, D, dtype=torch.float32)
        ts, ks = np.nonzero(cold)
        by_slot: dict[int, dict[int, float]] = {}
        for t, kk in zip(ts.tolist(), ks.tolist()):
            slot = int(cs[t, kk])
            if not self.cpu_loaded[slot]:
                self._load_cpu(L, int(idx_np[t, kk]))
                self.stats["cold_loads"] += 1
            tok = by_slot.setdefault(slot, {})
            tok[t] = tok.get(t, 0.0) + float(w_np[t, kk])  # duplicate routes fold: h is linear in w
        if self.kernels.has_moe_q8() and self.kernels.int8:
            n = sum(len(tok) for tok in by_slot.values())
            slots = np.empty(n, dtype=np.int64)
            toks = np.empty(n, dtype=np.int64)
            wts = np.empty(n, dtype=np.float32)
            i = 0
            for slot, tok in by_slot.items():
                for t, wv in tok.items():
                    slots[i], toks[i], wts[i] = slot, t, wv
                    i += 1
            self.kernels.moe_q8(self.cpu_arena, slots, toks, wts, y_h, out, limit)
            return out
        for slot, tok in by_slot.items():
            rows = list(tok)
            x = y_h[rows]
            wts = torch.tensor([tok[t] for t in rows], dtype=torch.float32)
            y = C.expert_forward_slot(
                x,
                slot,
                self.cpu_arena,
                swiglu_limit=limit,
                weights=wts,
                out_dtype=torch.float32,
                cache=self.kernels,
            )
            out[rows] += y
        return out
