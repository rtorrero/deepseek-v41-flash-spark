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
import cb3_sm70 as C3  # noqa: E402
import fp4_moe_sm70 as S  # noqa: E402
from engine import experts as EX  # noqa: E402
from engine import moe_fallback as K  # noqa: E402

N_EXPERTS = 384
ARENA_FIELDS = ("w1", "s1", "w3", "s3", "w2", "s2")
PACK_CHUNK = 256 << 20


def _fields(arena) -> list[torch.Tensor]:
    """The tensors a pack holds, in order: a CB3 arena names its own, an FP4 one has ARENA_FIELDS."""
    if hasattr(arena, "fields"):
        return arena.fields()
    return [getattr(arena, name) for name in ARENA_FIELDS]


# bytes of one expert in each FP4 pack field, ARENA_FIELDS order
_FP4_FIELD_BYTES = {
    "w1": EX.W13_SHAPE[0] * EX.W13_SHAPE[1], "s1": EX.S13_SHAPE[0] * EX.S13_SHAPE[1],
    "w3": EX.W13_SHAPE[0] * EX.W13_SHAPE[1], "s3": EX.S13_SHAPE[0] * EX.S13_SHAPE[1],
    "w2": EX.W2_SHAPE[0] * EX.W2_SHAPE[1], "s2": EX.S2_SHAPE[0] * EX.S2_SHAPE[1],
}


class PackReader:
    """One expert at a time out of an FP4 pack written by `save_pack` (memory-mapped), for building
    other tiers from the packs instead of the shards."""

    def __init__(self, path: str):
        meta = _pack_meta(path)
        if meta is None or not os.path.exists(path):
            raise FileNotFoundError(path)
        self.index = {tuple(k): i for i, k in enumerate(meta["keys"])}
        n = len(self.index)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.base, off = {}, 0
        for name in ARENA_FIELDS:
            self.base[name] = off
            off += n * _FP4_FIELD_BYTES[name]
        assert off == self.mm.size, (path, off, self.mm.size)

    def __contains__(self, key) -> bool:
        return tuple(key) in self.index

    def field(self, key, name: str) -> np.ndarray:
        size = _FP4_FIELD_BYTES[name]
        o = self.base[name] + self.index[tuple(key)] * size
        return self.mm[o : o + size]

    def expert(self, key) -> list[torch.Tensor]:
        """(w1, s1, w2, s2, w3, s3) as host uint8 tensors, the ExpertStore order."""
        return [torch.from_numpy(np.array(self.field(key, n))) for n in ("w1", "s1", "w2", "s2", "w3", "s3")]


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
    need = sum(t.numel() for t in _fields(arena))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if free < need + (10 << 30):
        print(
            f"pack {path} not written: {need / 1e9:.0f} GB needed, {free / 1e9:.0f} GB free",
            flush=True,
        )
        return
    with open(tmp, "wb") as f:
        for field in _fields(arena):
            for part in _slot_chunks(field):
                f.write(part.contiguous().cpu().numpy().tobytes())
    os.replace(tmp, path)
    json.dump({"keys": [list(k) for k in keys]}, open(path + ".json", "w"))


def load_pack(path: str, arena, keys: list) -> bool:
    """Fill `arena` from a pack written by `save_pack` for exactly these experts; False if absent."""
    meta = _pack_meta(path)
    if meta is None or [tuple(k) for k in meta["keys"]] != [tuple(k) for k in keys]:
        return False
    stage = torch.empty(PACK_CHUNK, dtype=torch.uint8, pin_memory=True)
    with open(path, "rb", buffering=0) as f:
        for field in _fields(arena):
            for part in _slot_chunks(field):
                m = part.numel()
                if part.is_cuda or not part.is_contiguous():
                    got = f.readinto(memoryview(stage.numpy())[:m])
                    part.copy_(stage[:m].view(part.shape))
                else:
                    got = f.readinto(memoryview(part.view(-1).numpy()))
                assert got == m, (path, got, m)
    return True


def _slot_chunks(field: torch.Tensor):
    """`field` [slots, ...] in runs of whole slots of at most PACK_CHUNK bytes. A pack holds every
    field slot-major, whatever the arena's memory layout (a node-major host arena's slot is
    [parts, rows / parts, row_bytes]), so one pack serves a GPU, an interleaved or a node-major arena."""
    per = max(1, PACK_CHUNK // max(1, field[0].numel()))
    for s0 in range(0, field.size(0), per):
        yield field[s0 : s0 + per]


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
        hot_format: str = "fp4",
        cold_format: str = "fp4",
        static: dict[int, list[int]] | None = None,
    ):
        """`hot_pack_dir` / `cold_pack`: where to read the tiers' packs from, or write them to after a
        load from the shards. A pack only matches the exact expert placement it was written for.

        hot_format "cb3": the GPU tier holds the hot experts in the 3-bit CB3 format (tools/cb3_sm70.py),
        ~30 % more of them in the same memory; built from the FP4 packs (or the shards), packed as
        hot-cb3-<device>.pack, and the cold tier then reads its experts out of the FP4 cold pack
        without rewriting it. The FP4 packs are never modified in this mode.

        cold_format "cb3": the RAM tier holds its experts in CB3 too (23 % fewer bytes per expert, so
        23 % less DDR4 traffic per cold route), converted on the GPUs from the FP4 packs at start.

        static: the part of `hot` that stays on the GPUs for good; the rest of the GPU slots become a
        cache of the RAM tier (engine/expert_cache.py), whose experts all live in RAM too. Needs both
        tiers in CB3, so a swap is a copy.
        """
        assert hot_format in ("fp4", "cb3"), hot_format
        assert cold_format in ("fp4", "cb3"), cold_format
        assert not (lazy_cold and cold_format == "cb3"), "a CB3 RAM tier is built up front"
        self.hot_format = hot_format
        self.cold_format = cold_format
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
            arena_cls = C3.CB3Arena if hot_format == "cb3" else K.ExpertArena
            self.arena[dev] = arena_cls(max(1, len(keys)), dev)
            for i, k in enumerate(keys):
                gpu_slot[k] = i
        self.gpu_slot = gpu_slot
        self.lut = {}
        for L in range(self.n_layers):
            lut = torch.full((N_EXPERTS,), -1, dtype=torch.int32)
            for e in hot.get(L, []):
                lut[e] = gpu_slot[(L, e)]
            self.lut[L] = lut.to(self.layer_dev[L])
        self.lut_h = {L: self.lut[L].cpu().numpy() for L in range(self.n_layers)}  # host mirror

        if static is not None:
            assert hot_format == cold_format == "cb3", "the expert cache copies CB3 slots between tiers"
            assert all(set(static.get(L, [])) <= set(hot.get(L, [])) for L in range(self.n_layers))
        resident = static if static is not None else hot
        hot_set = {(L, e) for L in range(self.n_layers) for e in resident.get(L, [])}
        cold = [
            (L, e) for L in range(self.n_layers) for e in range(N_EXPERTS) if (L, e) not in hot_set
        ]
        self.cpu_slot = np.full((self.n_layers, N_EXPERTS), -1, dtype=np.int64)
        for i, (L, e) in enumerate(cold):
            self.cpu_slot[L, e] = i
        self.cpu_arena = C3.CB3Arena(len(cold), "cpu") if cold_format == "cb3" else C.ExpertArenaCPU(len(cold))
        self.cold_keys = cold
        self.cpu_loaded = np.zeros(len(cold), dtype=bool)
        self.kernels = C.kernels()
        self.pool = ThreadPoolExecutor(io_threads, thread_name_prefix="tier-load")

        # FP4 packs that can serve single experts: the build source of a CB3 tier and of a cold tier
        # whose expert set is a subset of an existing pack's
        self.readers = []
        for path in ([os.path.join(hot_pack_dir, f"hot-{d.replace(':', '')}.pack") for d in hot_keys]
                     if hot_pack_dir else []) + ([cold_pack] if cold_pack else []):
            try:
                self.readers.append(PackReader(path))
            except (FileNotFoundError, AssertionError):
                pass

        t0 = time.time()
        packed = 0
        prefix = "hot-cb3-" if hot_format == "cb3" else "hot-"
        for dev, keys in hot_keys.items():
            path = (
                os.path.join(hot_pack_dir, f"{prefix}{dev.replace(':', '')}.pack")
                if hot_pack_dir
                else None
            )
            if path and load_pack(path, self.arena[dev], keys):
                packed += 1
                continue
            if hot_format == "cb3":
                self._build_cb3(dev, keys)
            else:
                list(self.pool.map(lambda k: self._load_gpu(k, gpu_slot[k]), keys))
            if path:
                os.makedirs(hot_pack_dir, exist_ok=True)
                save_pack(path, self.arena[dev], keys)
        hot_bytes = C3.CB3_BYTES if hot_format == "cb3" else EX.EXPERT_BYTES
        log(
            f"tier: {len(gpu_slot)} hot experts ({hot_format}) on {len(self.arena)} GPUs "
            f"({len(gpu_slot) * hot_bytes / 1e9:.1f} GB, {packed} from packs) in {time.time() - t0:.0f}s"
        )
        if not lazy_cold and cold_format == "cb3":
            # no pack: converting from the FP4 packs on four GPUs runs at ~80 experts/s, faster than
            # reading a 118 GB CB3 pack back from a hard disk
            t0 = time.time()
            self._build_cold_cb3(cold)
            src = "FP4, converted on the GPUs"
            self.cpu_loaded[:] = True
            log(
                f"tier: {len(cold)} cold experts in RAM (cb3, {len(cold) * C3.CB3_BYTES / 1e9:.1f} GB, "
                f"{'node-major' if self.cpu_arena.part_slots else 'interleaved'}) from {src} in "
                f"{time.time() - t0:.0f}s"
            )
        elif not lazy_cold:
            t0 = time.time()
            if cold_pack and load_pack(cold_pack, self.cpu_arena, cold):
                self.cpu_loaded[:] = True
                src = "pack"
            elif all(any(k in r for r in self.readers) for k in cold):
                self._cold_from_readers(cold)
                src = "FP4 packs, by expert"
            else:
                list(self.pool.map(lambda k: self._load_cpu(*k), cold))
                src = "shards"
                if cold_pack:
                    os.makedirs(os.path.dirname(cold_pack), exist_ok=True)
                    save_pack(cold_pack, self.cpu_arena, cold)
            log(
                f"tier: {len(cold)} cold experts in RAM ({len(cold) * EX.EXPERT_BYTES / 1e9:.1f} GB, "
                f"{self.cpu_arena.layout}) from {src} in {time.time() - t0:.0f}s"
            )

        # side streams and pinned buffers for the host copies of the router's output
        self.side = {dev: torch.cuda.Stream(device=dev) for dev in self.arena}
        self.max_tokens = max_tokens
        self.pin_idx = torch.empty(max_tokens * 8, dtype=torch.int64, pin_memory=True)
        self.pin_w = torch.empty(max_tokens * 8, dtype=torch.float32, pin_memory=True)
        self.pin_y = torch.empty(max_tokens * 5120, dtype=torch.float32, pin_memory=True)
        self.cache = None
        if static is not None:
            from engine.expert_cache import ExpertCache

            self.cache = ExpertCache(self, static)
            log(f"tier: expert cache of {self.cache.slots} GPU slots over {len(cold)} RAM experts")

    def cold_slots(self, L: int, idx: np.ndarray) -> np.ndarray:
        """RAM-tier slots of router ids `idx` (any shape), -1 where the expert is on a GPU."""
        cs = self.cpu_slot[L][idx]
        return np.where(self.lut_h[L][idx] >= 0, -1, cs)

    def observe(self, L: int, idx: np.ndarray) -> None:
        if self.cache is not None:
            self.cache.observe(L, idx)

    def end_step(self) -> None:
        """Between two decode steps (nothing in flight)."""
        if self.cache is not None:
            t0 = time.perf_counter()
            self.stats["swaps"] = self.stats.get("swaps", 0) + self.cache.end_step()
            self.stats["swap_s"] = self.stats.get("swap_s", 0.0) + time.perf_counter() - t0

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
                    assert self.cold_format == "fp4", "simulate_codebook re-quantizes FP4 experts"
                    slot = int(self.cpu_slot[L, e])
                    for wn, sn in (("w1", "s1"), ("w2", "s2"), ("w3", "s3")):
                        w = getattr(self.cpu_arena, wn)[slot]
                        sc = self.cpu_arena.matrix(sn, slot).to(dev)
                        q = sim.requant_packed(self.cpu_arena.matrix(wn, slot).to(dev), sc)
                        w.copy_(q.cpu().view(w.shape))
                done += 1
        torch.cuda.synchronize()
        return done

    # ------------------------------------------------------------------ loading
    def _fp4_expert(self, key) -> list[torch.Tensor]:
        for r in self.readers:
            if key in r:
                return r.expert(key)
        return self.store.read_expert(key[0], key[1])

    @torch.no_grad()
    def _build_cb3(self, dev: str, keys: list) -> None:
        from engine.codebook_sim import CodebookSim

        sim = CodebookSim(3, dev)
        arena = self.arena[dev]
        t0 = time.time()
        for i, k in enumerate(keys):
            v = self._fp4_expert(k)
            arena.load_fp4(self.gpu_slot[k], sim, v[0].view(*EX.W13_SHAPE), v[1].view(*EX.S13_SHAPE),
                           v[2].view(*EX.W2_SHAPE), v[3].view(*EX.S2_SHAPE), v[4].view(*EX.W13_SHAPE),
                           v[5].view(*EX.S13_SHAPE))
            if i % 500 == 499:
                self.log(f"tier: {dev} cb3 {i + 1}/{len(keys)} ({time.time() - t0:.0f}s)")
        torch.cuda.synchronize(dev)

    @torch.no_grad()
    def _build_cold_cb3(self, cold: list) -> None:
        """Convert the RAM tier's experts from FP4 (packs, else shards) to CB3, one worker per GPU."""
        from engine.codebook_sim import CodebookSim

        devs = sorted(self.arena) or ["cuda:0"]
        sims = {d: CodebookSim(3, d) for d in devs}
        t0 = time.time()
        done = [0]

        def work(i_dev):
            dev = devs[i_dev]
            with torch.cuda.device(dev):
                for i in range(i_dev, len(cold), len(devs)):
                    v = self._fp4_expert(cold[i])
                    self.cpu_arena.load_fp4(
                        i, sims[dev], v[0].view(*EX.W13_SHAPE), v[1].view(*EX.S13_SHAPE),
                        v[2].view(*EX.W2_SHAPE), v[3].view(*EX.S2_SHAPE), v[4].view(*EX.W13_SHAPE),
                        v[5].view(*EX.S13_SHAPE))
                    done[0] += 1
                    if done[0] % 1000 == 0:
                        self.log(f"tier: cold cb3 {done[0]}/{len(cold)} ({time.time() - t0:.0f}s)")

        with ThreadPoolExecutor(len(devs)) as ex:
            list(ex.map(work, range(len(devs))))

    def _cold_from_readers(self, cold: list) -> None:
        """Fill the RAM tier field by field from the FP4 packs: each field is a near-sequential
        pass over a pack whose keys are in the same (layer, expert) order."""
        for name in ARENA_FIELDS:
            dst = getattr(self.cpu_arena, name)
            for i, k in enumerate(cold):
                r = next(r for r in self.readers if k in r)
                dst[i].copy_(torch.from_numpy(np.asarray(r.field(k, name))).view(dst[i].shape))
        self.cpu_loaded[:] = True

    def _gpu_moe(self, y, slots, weights, dev, limit):
        arena = self.arena[dev]
        if slots.numel() <= S.CUDA_MAX_PAIRS:
            y16 = y.to(torch.float16).contiguous()
            if self.hot_format == "cb3":
                return C3.moe_forward_sm70_cb3(y16, slots, weights, arena, limit)
            return S.moe_forward_sm70_cuda(y16, slots, weights, arena, limit)
        # prefill through the decode kernel, CUDA_MAX_PAIRS pairs per call: an expert is read once per
        # call at HBM speed, where dequantising it to fp16 in torch per call was 6x slower end to end
        fn = C3.moe_forward_sm70_cb3 if self.hot_format == "cb3" else S.moe_forward_sm70_cuda
        step = max(1, S.CUDA_MAX_PAIRS // slots.size(1))
        y16 = y.to(torch.float16).contiguous()
        return torch.cat([fn(y16[i : i + step], slots[i : i + step], weights[i : i + step], arena, limit)
                          for i in range(0, y.size(0), step)])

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

        gpu = self._gpu_moe(y, self.lut[L][indices], weights, dev, limit)

        t0 = time.perf_counter()
        copied.synchronize()
        self.stats["wait_s"] += time.perf_counter() - t0
        cs = self.cold_slots(L, idx_h.numpy())  # [T, k], -1 = on the GPU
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
        if self.cold_format == "cb3" or (self.kernels.has_moe_q8() and self.kernels.int8):
            n = sum(len(tok) for tok in by_slot.values())
            slots = np.empty(n, dtype=np.int64)
            toks = np.empty(n, dtype=np.int64)
            wts = np.empty(n, dtype=np.float32)
            i = 0
            for slot, tok in by_slot.items():
                for t, wv in tok.items():
                    slots[i], toks[i], wts[i] = slot, t, wv
                    i += 1
            fn = self.kernels.moe_cb3 if self.cold_format == "cb3" else self.kernels.moe_q8
            fn(self.cpu_arena, slots, toks, wts, y_h, out, limit)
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
