"""expert_cache.py -- part of each layer's GPU expert slots as a cache of the RAM tier.

The static hot set comes from a routing trace over many prompts; one conversation reuses a much
narrower set. On the wide benchmark's decode traces, giving ~25 % of each layer's GPU slots to the
cold experts the current text keeps routing to halves the experts read from DDR4 per step
(329 -> ~140, at ~14 swaps a step).

Mechanics (TieredExperts holds both tiers in the same CB3 bytes, so a swap is a plain copy):
  * every expert outside the static set is in the RAM tier; the cache's experts are copies;
  * `observe` records each decode step's routes per layer;
  * `end_step`, between two steps (nothing in flight): finishes the copies started a step earlier
    (lut entry -> the slot), then promotes cold experts routed `thresh` times in the last `window`
    steps into the slot of the cache entry used least recently. The victim's lut entry goes to -1
    at once, so the RAM tier computes it from then on, and the copy into its slot runs on a side
    stream during the next step.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch


class ExpertCache:
    def __init__(
        self,
        tier,
        static: dict[int, list[int]],
        window: int = 8,
        thresh: int = 3,
        max_per_layer: int = 1,
        max_per_step: int = 16,
    ):
        self.tier = tier
        self.window, self.thresh = window, thresh
        self.max_per_layer, self.max_per_step = max_per_layer, max_per_step
        self.t = 0
        self.resident: dict[
            int, dict[int, int]
        ] = {}  # layer -> {expert: GPU slot}, cache region only
        for L in range(tier.n_layers):
            st = set(static.get(L, []))
            self.resident[L] = {
                e: s for (l2, e), s in tier.gpu_slot.items() if l2 == L and e not in st
            }
        self.hist = {L: deque(maxlen=window) for L in range(tier.n_layers)}
        self.last_use = {
            L: np.full(tier.lut_h[L].shape, -(10**9), dtype=np.int64) for L in range(tier.n_layers)
        }
        self.pending: list[tuple[int, int, int, torch.cuda.Event]] = []
        # the RAM tier as page-locked memory: a swap is then DMA straight out of the arena, with no
        # CPU staging copy (that copy cost ~5 ms per expert, most of what the cache saved)
        t0 = time.time()
        for f in tier.cpu_arena.fields():
            st = f.untyped_storage()
            rc = torch.cuda.cudart().cudaHostRegister(st.data_ptr(), st.nbytes(), 1)  # portable
            assert int(rc) == 0, f"cudaHostRegister failed: {rc}"
        tier.log(f"tier: RAM tier page-locked for the cache's copies in {time.time() - t0:.0f}s")
        self.swaps = 0

    @property
    def slots(self) -> int:
        return sum(len(r) for r in self.resident.values())

    def observe(self, L: int, idx: np.ndarray) -> None:
        used = np.unique(idx)
        self.last_use[L][used] = self.t
        self.hist[L].append(used)

    def _finish(self) -> None:
        for L, e, slot, ev in self.pending:
            ev.synchronize()
            self.tier.lut[L][e] = slot
            self.tier.lut_h[L][e] = slot
            self.resident[L][e] = slot
        self.pending.clear()

    @torch.no_grad()
    def end_step(self) -> int:
        """Between decode steps: complete last step's swaps and start this step's. Returns the number
        started.
        """
        tier = self.tier
        self._finish()
        started = 0
        for L in range(tier.n_layers):
            if started >= self.max_per_step or not self.hist[L] or not self.resident[L]:
                continue
            now = self.hist[L][-1]
            cold = now[(tier.lut_h[L][now] < 0) & (tier.cpu_slot[L][now] >= 0)]
            if cold.size == 0:
                continue
            counts = np.zeros(len(cold), dtype=np.int64)
            for h in self.hist[L]:
                counts += np.isin(cold, h)
            order = np.argsort(-counts, kind="stable")
            for j in order[: self.max_per_layer]:
                if counts[j] < self.thresh or started >= self.max_per_step:
                    break
                res = self.resident[L]
                victim = min(res, key=lambda v: self.last_use[L][v])
                if self.last_use[L][victim] >= self.t - 1:
                    break
                self._swap(L, victim, int(cold[j]))
                started += 1
        self.t += 1
        return started

    def _swap(self, L: int, victim: int, e: int) -> None:
        tier = self.tier
        dev = tier.layer_dev[L]
        slot = self.resident[L].pop(victim)
        tier.lut[L][victim] = -1  # on the device's stream: ordered before the next step's graphs
        tier.lut_h[L][victim] = -1
        cslot = int(tier.cpu_slot[L][e])
        side = tier.side[dev]
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for src, dst in zip(tier.cpu_arena.fields(), tier.arena[dev].fields()):
                s = src[cslot]
                d = dst[slot].view(s.shape)
                if s.is_contiguous():
                    d.copy_(s, non_blocking=True)
                else:  # node-major: one contiguous run per NUMA node
                    for p in range(s.shape[0]):
                        d[p].copy_(s[p], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(side)
        self.pending.append((L, e, slot, ev))
        self.swaps += 1
