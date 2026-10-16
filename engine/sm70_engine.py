"""sm70_engine.py -- DeepSeek-V4.1-Flash on several Volta GPUs plus host DDR4 (the 4x V100 box).

Layers are split evenly over the GPUs; each GPU holds its layers' dense weights, caches and the
hottest routed experts it has room for, and the rest of the experts run on the CPU tier
(`engine/tiered.py`). No DSpark, no CUDA graphs yet: this is the correctness and baseline driver.

    python3 engine/sm70_engine.py --prompt "The capital of France is" --max-tokens 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import v41_ref as R  # noqa: E402
from engine import experts as EX  # noqa: E402
from engine.engram import EngramTable  # noqa: E402
from engine.engram import make_hash_state  # noqa: E402
from engine.model import Caches  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.model import Weights  # noqa: E402
from engine.sm70_decode import SM70Decoder  # noqa: E402
from engine.tiered import TieredExperts  # noqa: E402
from engine.tiered import rank_hot  # noqa: E402

TRACE = os.path.join(HERE, "..", "results", "trace-union", "stats", "coverage.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class _ReadOnlyArena:
    """ExpertStore wants an arena; the tiered engine only uses its reader."""

    slots = 16


class SM70Engine:
    def __init__(
        self,
        model_dir: str,
        devices: list[str],
        max_seq: int = 8192,
        gpu_reserve_gb: float = 3.0,
        hot_per_layer: int | None = None,
        lazy_cold: bool = False,
        prefill_chunk: int = 512,
        hot_pack_dir: str | None = None,
        cold_pack: str | None = None,
    ):
        self.model_dir = model_dir
        self.prefill_chunk = prefill_chunk
        index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        self.args = a = R.Args.from_json(os.path.join(model_dir, "inference", "config.json"))
        n = a.n_layers
        self.layer_dev = [devices[L * len(devices) // n] for L in range(n)]
        log(f"compute {R.CDT}, residual {R.RDT}; layers over {devices}")
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

        t0 = time.time()
        self.W = Weights(
            model_dir, index, a, devices[0], log=log, load_mtp=False, layer_devices=self.layer_dev
        )
        self.caches = Caches(a, max_seq, devices[0], layer_devices=self.layer_dev)
        log(f"dense weights in {time.time() - t0:.0f}s")

        if hot_per_layer is None:
            per_layer = []
            for dev in devices:
                layers = [L for L in range(n) if self.layer_dev[L] == dev]
                free = torch.cuda.mem_get_info(dev)[0] - gpu_reserve_gb * 1e9
                per_layer += [max(0, min(384, int(free // EX.EXPERT_BYTES) // len(layers)))] * len(
                    layers
                )
        else:
            per_layer = [hot_per_layer] * n
        log(f"hot experts per layer: {sorted(set(per_layer))} ({sum(per_layer)} of {n * 384})")
        hot = rank_hot(TRACE, n, per_layer)
        store = EX.ExpertStore(model_dir, index, _ReadOnlyArena(), n, transient_slots=8)
        self.tier = TieredExperts(
            store,
            self.layer_dev,
            hot,
            lazy_cold=lazy_cold,
            log=log,
            max_tokens=prefill_chunk,
            hot_pack_dir=hot_pack_dir,
            cold_pack=cold_pack,
        )
        self.model = Model(self.W, store, self.caches, moe_fn=None)
        self.model.tier = self.tier
        self.model.hash_state = make_hash_state(model_dir, self.tokenizer, max_seq, devices[0])
        self.tables = {
            L: EngramTable(model_dir, index, L, self.layer_dev[L]) for L in a.engram_layer_ids
        }
        self.model.engram_rows = lambda L, h: self.tables[L].rows(h)
        self.decoder = SM70Decoder(self.model, self.tier)
        log("ready")

    def _engram_rows(self, tok: int, S_: int) -> dict:
        hashes = self.model.hash_state(torch.tensor([[tok]], device=self.layer_dev[0]), S_)[0]
        return {L: self.tables[L].rows(hashes[:, i, :]) for i, L in enumerate(self.args.engram_layer_ids)}

    def generate(self, ids: list[int], max_tokens: int, temperature: float = 0.0, stop_ids=(1,),
                 decode: str = "graphs", trace_logits: int = 0):
        """decode: "graphs" (SM70Decoder), "steps" (SM70Decoder without graphs) or "model" (Model.forward).
        trace_logits > 0 also returns the first N decode logits rows, for comparing the modes."""
        c, m = self.caches, self.model
        c.len = 0
        c._chunk_inputs.clear()
        for L in c.pending:
            c.pending[L] = None
        m.begin_prompt()
        for k in self.tier.stats:
            self.tier.stats[k] = 0
        for k in self.decoder.stats:
            self.decoder.stats[k] = 0
        self.decoder.use_graphs = decode == "graphs"
        prompt = torch.tensor(ids, device=self.layer_dev[0])
        t0 = time.time()
        logits = None
        for s in range(0, len(ids), self.prefill_chunk):
            chunk = prompt[s : s + self.prefill_chunk]
            last = s + chunk.numel() >= len(ids)
            logits, _ = m.forward(chunk, s, prefill=True, need_logits=last)
        torch.cuda.synchronize()
        t_prefill = time.time() - t0
        out, traced = [], []
        t0 = time.time()
        for _ in range(max_tokens):
            lg = logits[-1].float()
            if len(traced) < trace_logits:
                traced.append(lg.cpu())
            if temperature > 0:
                nxt = int(torch.multinomial(torch.softmax(lg / temperature, -1), 1))
            else:
                nxt = int(lg.argmax())
            out.append(nxt)
            if nxt in stop_ids:
                break
            if decode == "model":
                logits, _ = m.forward(
                    torch.tensor([nxt], device=self.layer_dev[0]), c.len, prefill=False
                )
            else:
                S_ = c.len
                logits = self.decoder.step(nxt, S_, self._engram_rows(nxt, S_))[None]
        torch.cuda.synchronize()
        t_decode = time.time() - t0
        return out, {
            "prompt_tokens": len(ids),
            "prefill_s": t_prefill,
            "prefill_tps": len(ids) / max(t_prefill, 1e-9),
            "decode_tokens": len(out),
            "decode_s": t_decode,
            "decode_tps": len(out) / max(t_decode, 1e-9),
            **{f"tier_{k}": v for k, v in self.tier.stats.items()},
            **{f"dec_{k}": v for k, v in self.decoder.stats.items()},
        }, traced


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        default=os.environ.get("MODEL_DIR", os.path.expanduser("~/models/DeepSeek-V4.1-Flash")),
    )
    ap.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--hot-per-layer", type=int)
    ap.add_argument(
        "--lazy-cold", action="store_true", help="load cold experts on first use (fast start)"
    )
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--decode", default="graphs", choices=("graphs", "steps", "model"))
    ap.add_argument("--compare", action="store_true",
                    help="run each prompt with every decode mode and compare tokens and logits")
    ap.add_argument(
        "--prompts-file", help="one prompt per line (\\n for newlines), run after --prompt"
    )
    ap.add_argument(
        "--hot-pack-dir", help="per-GPU hot-expert packs: read, or written after a shard load"
    )
    ap.add_argument(
        "--cold-pack", help="the RAM tier's pack file: read, or written after a shard load"
    )
    args = ap.parse_args()
    eng = SM70Engine(
        args.model_dir,
        args.devices.split(","),
        hot_per_layer=args.hot_per_layer,
        lazy_cold=args.lazy_cold,
        hot_pack_dir=args.hot_pack_dir,
        cold_pack=args.cold_pack,
    )
    tok = eng.tokenizer
    prompts = [args.prompt]
    if args.prompts_file:
        prompts += [
            ln.rstrip("\n").replace("\\n", "\n") for ln in open(args.prompts_file) if ln.strip()
        ]
    for prompt in prompts:
        if args.chat:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
            )
            ids = tok.encode(text, add_special_tokens=False)
        else:
            ids = tok.encode(prompt, add_special_tokens=True)
        modes = ("model", "steps", "graphs") if args.compare else (args.decode,)
        runs = {}
        for mode in modes:
            for r in range(args.repeat):
                out, st, traced = eng.generate(ids, args.max_tokens, decode=mode, trace_logits=8)
                stats = {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()}
                log(f"{mode} run {r}: {json.dumps(stats)}")
                print(repr(tok.decode(out)), flush=True)
                runs[mode] = (out, traced)
        if args.compare:
            ref_out, ref_lg = runs["model"]
            for mode in modes[1:]:
                o, lg = runs[mode]
                same = next((i for i, (x, y) in enumerate(zip(o, ref_out)) if x != y), min(len(o), len(ref_out)))
                rels = [float((x - y).norm() / y.norm()) for x, y in zip(lg, ref_lg)]
                log(f"compare {mode} vs model: first {same} tokens identical of {len(ref_out)}; "
                    f"logit rel diff per step {[round(v, 4) for v in rels]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
