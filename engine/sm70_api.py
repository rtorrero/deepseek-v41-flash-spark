"""sm70_api.py -- the sm70 engine (engine/sm70_engine.py) behind the OpenAI-compatible server.

    python3 server/app.py --engine sm70 --model-dir .../DeepSeek-V4.1-Flash-1017 \\
        --engine-kwargs '{"stq_pack": ".../stq-1.75bpw", "layer_split": "11,10,10,9", "loop": ".../r4bp-000200"}'

Implements server/engine_api.Engine: `generate` streams bursts of token ids. Plain decoding yields one token
per step with temperature / top-p sampling (seeded when the request has a seed); with `spec` it streams
DSpark's verified blocks instead, greedy or sampled (speculative sampling, SM70Engine.spec_iter: the same
distribution as plain sampling). DSV41_SPEC_SAMPLE=0 keeps sampled requests on plain decoding.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Iterator, List, Optional, Set

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine_api import Engine  # noqa: E402
from engine.sm70_engine import SM70Engine  # noqa: E402

SPEC_SAMPLE = os.environ.get("DSV41_SPEC_SAMPLE", "1") == "1"


def _split(v):
    return [int(c) for c in v.split(",")] if isinstance(v, str) else v


class SM70ApiEngine(Engine):
    # DSpark verifies a block of dspark_block_size + 1 = 7 tokens past the last accepted one
    context_margin = 8
    # The server's decoding gate (server/tool_grammar.py): the tool-call grammar on requests with tools, the
    # plain-text gate on the others. Measured (bench/agentic_bench.py, 2026-12-03): without it the loop
    # adapter wrote malformed DSML in 4 of 13 tasks ("<｜DSML｜ calls>", "<place_order\">", runs of
    # "</function>") that the server could not parse as tool calls. With it: 12/13 (the miss is a wrong answer, two
    # events booked instead of one, not a format error); the stock model 13/13 either way.
    supports_grammar = True

    def __init__(self, model_dir: str, *, max_seq: int = 32768, devices: str = "cuda:0,cuda:1,cuda:2,cuda:3",
                 stq_pack: Optional[str] = None, layer_split=None, swa_replay: Optional[bool] = None,
                 prefill_chunk: Optional[int] = None, spec: bool = False, loop: Optional[str] = None,
                 loop_depth: int = 2, loop_cd: float = 0.3, **_ignored) -> None:
        # the same prefill-chunk rule as sm70_engine.main(): 256 when the whole model (or DSpark) shares the chunk
        small = bool(stq_pack) and (swa_replay is False or spec)
        self.eng = SM70Engine(
            model_dir, devices.split(","), max_seq=max_seq, stq_pack=stq_pack, layer_split=_split(layer_split),
            swa_replay=bool(stq_pack) if swa_replay is None else swa_replay,
            prefill_chunk=prefill_chunk or (256 if small else 512), spec=spec,
            loop_dir=loop, loop_depth=loop_depth, loop_omega=loop_cd)
        self.max_context = max_seq
        self.eos_token_id = self.eng.tokenizer.eos_token_id
        self._stats: dict = {}

    @staticmethod
    def _sample(lg: torch.Tensor, temperature: float, top_p: float, gen: Optional[torch.Generator]) -> int:
        if temperature <= 0:
            return int(lg.argmax())
        probs = torch.softmax(lg.float() / temperature, -1)
        if top_p < 1.0:
            p, idx = probs.sort(descending=True)
            keep = p.cumsum(-1) - p < top_p  # the smallest prefix whose mass reaches top_p (always >= 1 token)
            p = p * keep
            return int(idx[torch.multinomial(p / p.sum(), 1, generator=gen)])
        return int(torch.multinomial(probs, 1, generator=gen))

    def generate(self, prompt_ids: List[int], *, max_tokens: int, temperature: float, top_p: float,
                 stop_token_ids: Set[int], seed: Optional[int], ignore_eos: bool = False, grammar=None,
                 **_ignored) -> Iterator[List[int]]:
        eng = self.eng
        stop = set() if ignore_eos else set(stop_token_ids)
        with torch.inference_mode():
            eng.decoder.use_graphs = True
            logits, t_prefill = eng.prefill(prompt_ids)
            n, t0 = 0, time.time()
            # a gate masks one row per step here; DSpark's verify block would need it per row: plain decoding then
            spec = eng.spec and (temperature <= 0 or SPEC_SAMPLE) and grammar is None
            acc: list = []
            gen = None
            if seed is not None:
                gen = torch.Generator(device=logits.device)
                gen.manual_seed(seed)
            try:
                if spec:
                    for burst in eng.spec_iter(prompt_ids, logits, max_tokens, stop, acc, temperature=temperature,
                                               top_p=top_p, gen=gen):
                        n += len(burst)
                        yield burst
                else:
                    while n < max_tokens:
                        # the first token comes from the prefill unmasked, as engine/v41_engine.py: the gate only
                        # engages on a marker several tokens long, but it must see every token
                        if grammar is not None and n > 0:
                            grammar.mask_rows(logits, None)  # in place, the decoder's static logits buffer
                        nxt = self._sample(logits[-1], temperature, top_p, gen)
                        n += 1
                        if grammar is not None:
                            grammar.observe([nxt])
                        yield [nxt]
                        if nxt in stop or n >= max_tokens:
                            break
                        logits = eng.decode_step(nxt)
            finally:
                # also on GeneratorExit (stop string, client gone): the next request's prefill resets the caches
                t_dec = time.time() - t0
                dec = eng.spec_decoder if spec else eng.decoder
                self._stats = {
                    "prompt_tokens": len(prompt_ids), "prefill_s": round(t_prefill, 3),
                    "prefill_tps": round(len(prompt_ids) / max(t_prefill, 1e-9), 1),
                    "decode_tokens": n, "decode_s": round(t_dec, 3), "decode_tps": round(n / max(t_dec, 1e-9), 2),
                    "spec": spec, "loop": getattr(eng.model, "loop", None) is not None,
                    **({"tokens_per_step": round(n / max(len(acc), 1), 2)} if spec else {}),
                    **{f"dec_{k}": v for k, v in dec.stats.items()},
                }

    def stats(self) -> dict:
        return self._stats

    def config(self) -> dict:
        loop = getattr(self.eng.model, "loop", None)
        return {"engine": "sm70", "max_seq": self.max_context, "spec": self.eng.spec,
                "swa_replay": self.eng.swa_replay, "prefill_chunk": self.eng.prefill_chunk,
                "loop": None if loop is None else {"core": list(loop.core), "depth": loop.depth, "omega": loop.omega}}
