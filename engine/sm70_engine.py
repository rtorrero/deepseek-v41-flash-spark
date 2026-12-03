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
from engine import moe_fallback as K  # noqa: E402
from engine.engram import EngramTable  # noqa: E402
from engine.engram import make_hash_state  # noqa: E402
from engine.model import Caches  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.model import Weights  # noqa: E402
from engine.sm70_decode import SM70Decoder  # noqa: E402
import cb3_sm70 as C3  # noqa: E402
from engine.tiered import TieredExperts  # noqa: E402
from engine.tiered import rank_hot  # noqa: E402

TRACE = os.path.join(HERE, "..", "results", "trace-union", "stats", "coverage.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _pack_per_layer(pack_dir, hot_format, dev, layers):
    """Experts per layer of the hot pack already written for `dev`, if it is uniform over `layers`."""
    if not pack_dir:
        return None
    prefix = "hot-cb3-" if hot_format == "cb3" else "hot-"
    try:
        keys = json.load(open(os.path.join(pack_dir, f"{prefix}{dev.replace(':', '')}.pack.json")))["keys"]
    except (OSError, ValueError, KeyError):
        return None
    counts = {L: 0 for L in layers}
    for L, _ in keys:
        counts[L] = counts.get(L, 0) + 1
    values = {counts[L] for L in layers}
    return values.pop() if len(values) == 1 and set(counts) == set(layers) else None


def memory_report(devices) -> str:
    """GPU memory in use per device and this process's resident / page-locked host memory."""
    gpus = []
    for d in dict.fromkeys(devices):
        free, total = torch.cuda.mem_get_info(d)
        gpus.append(f"{d} {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GiB")
    status = dict(ln.split(":", 1) for ln in open("/proc/self/status") if ":" in ln)
    rss, lck = (int(status[k].split()[0]) / 2**20 for k in ("VmRSS", "VmLck"))
    return f"GPU {', '.join(gpus)}; host RSS {rss:.1f} GiB, page-locked {lck:.1f} GiB"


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
        spec: bool = False,
        hot_format: str = "fp4",
        cold_format: str = "fp4",
        expert_cache: float = 0.0,
        stq_pack: str | None = None,
        layer_split: list[int] | None = None,
        swa_replay: bool = False,
        loop_dir: str | None = None,
        loop_depth: int = 2,
        loop_omega: float = 0.3,
        loop_zero: bool = False,
    ):
        """spec: load the DSpark drafter (its 3 x 128 experts on the last GPU, ~8 GB that the hot
        tier there gives up) so generate(decode="spec") can draft and verify blocks of 6.
        expert_cache: fraction of each layer's GPU expert slots used as a cache of the RAM tier
        (engine/expert_cache.py; CB3 in both tiers).
        stq_pack: the routed experts come from this STQ-1.75bpw pack, all on the GPUs (engine/stq_tier.py), and
        `model_dir` must be the checkpoint the pack was made from (Flash-1017): it supplies everything else.
        layer_split: layers per device, in order (default: even). The STQ experts need 11/10/10/9.
        swa_replay: prefill the prompt through the CED encoder only (layers 0..20, everything that writes global
        KV) and replay the decoder half once over the last `window_size` tokens (Decoder SWA Bounded Replay,
        tech report 3.2.2; NOTES.md S.2) -- engine/v41_engine.py's default. Exact for prompts of at most
        window_size tokens, an approximation by construction beyond (v41_engine.verify_replay measures it).
        loop_dir: a looped-depth adapter (jasontitus/dsv41-loop-eval, e.g. adapters/r4bp-000200): the core layers
        24..35 run `loop_depth` times per token with its entry, LoRA and LoopCD (`loop_omega`); engine/loop.py.
        Wraps the STQ trunk, so it needs stq_pack. loop_zero zeroes the adapter: the stock model, exactly."""
        self.model_dir = model_dir
        self.spec = spec
        self.prefill_chunk = prefill_chunk
        self.swa_replay = swa_replay
        index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        self.args = a = R.Args.from_json(os.path.join(model_dir, "inference", "config.json"))
        n = a.n_layers
        if layer_split:
            assert sum(layer_split) == n and len(layer_split) == len(devices), (layer_split, n, devices)
            self.layer_dev = [d for d, c in zip(devices, layer_split) for _ in range(c)]
        else:
            self.layer_dev = [devices[L * len(devices) // n] for L in range(n)]
        log(f"compute {R.CDT}, residual {R.RDT}; layers over {devices}")
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

        t0 = time.time()
        self.W = Weights(
            model_dir, index, a, devices[0], log=log, load_mtp=spec, layer_devices=self.layer_dev
        )
        self.caches = Caches(a, max_seq, devices[0], layer_devices=self.layer_dev)
        log(f"dense weights in {time.time() - t0:.0f}s")
        if stq_pack:  # the pack's STQ trunk and head in place of the release's FP8 / bf16 ones
            from engine.stq_tier import swap_trunk

            swap_trunk(self.W, stq_pack, self.layer_dev, log=log)
        store = EX.ExpertStore(model_dir, index, _ReadOnlyArena(), n, transient_slots=8)
        self.dspark_arena = None
        if spec and not stq_pack:  # with the pack, StqDrafter below holds the drafter's experts
            t0 = time.time()
            last = self.layer_dev[-1]
            self.dspark_arena = K.ExpertArena(3 * 128, last)
            with torch.cuda.device(last):
                for k in range(3):
                    for e in range(128):
                        v = store.read_expert(n + k, e, prefix=f"mtp.{k}.ffn.experts.{e}.")
                        self.dspark_arena.load_slot(
                            k * 128 + e, v[0].view(*EX.W13_SHAPE), v[1].view(*EX.S13_SHAPE),
                            v[2].view(*EX.W2_SHAPE), v[3].view(*EX.S2_SHAPE), v[4].view(*EX.W13_SHAPE),
                            v[5].view(*EX.S13_SHAPE))
            log(f"DSpark drafter resident on {last} in {time.time() - t0:.0f}s")

        if stq_pack:
            from engine.stq_tier import StqTier

            self.per_layer = [384] * n
            self.tier = StqTier(stq_pack, model_dir, index["weight_map"], self.layer_dev, log=log)
            if spec:
                from engine.stq_tier import StqDrafter

                # The last card first, then the encoder cards (cuda:1, cuda:0). Measured: cuda:2 (layers 21-30,
                # 31.2 GB of experts) cannot take any -- with 0.6 GiB, then with 1.0 GiB kept free it still ran out
                # in the decoder replay's attention once the decoders' graph pools were captured.
                last = self.layer_dev[-1]
                enc = list(dict.fromkeys(self.layer_dev[:a.candidate_source_layer + 1]))
                order = [last] + list(reversed(enc))
                reserve = {d: 0.9 if d == last else 1.2 for d in order}
                self.dspark_arena = StqDrafter(stq_pack, model_dir, index["weight_map"], self.W, order, reserve,
                                               log=log)
        else:
            expert_bytes = C3.CB3_BYTES if hot_format == "cb3" else EX.EXPERT_BYTES
            if hot_per_layer is None:
                per_layer = []
                for dev in devices:
                    layers = [L for L in range(n) if self.layer_dev[L] == dev]
                    free = torch.cuda.mem_get_info(dev)[0] - gpu_reserve_gb * 1e9
                    fit = max(0, min(384, int(free // expert_bytes) // len(layers)))
                    # an existing pack's placement is kept if it still fits, so a start with a few MB
                    # more or less free memory does not rebuild a 30 GB pack for one expert per layer
                    prev = _pack_per_layer(hot_pack_dir, hot_format, dev, layers)
                    per_layer += [prev if prev is not None and fit - 2 <= prev <= fit else fit] * len(layers)
            else:
                per_layer = [hot_per_layer] * n
            log(f"hot experts per layer: {sorted(set(per_layer))} ({sum(per_layer)} of {n * 384})")
            self.per_layer = per_layer
            hot = rank_hot(TRACE, n, per_layer)
            static = rank_hot(TRACE, n, [int(c * (1 - expert_cache)) for c in per_layer]) if expert_cache else None
            self.tier = TieredExperts(
                store,
                self.layer_dev,
                hot,
                lazy_cold=lazy_cold,
                log=log,
                max_tokens=prefill_chunk,
                hot_pack_dir=hot_pack_dir,
                cold_pack=cold_pack,
                hot_format=hot_format,
                cold_format=cold_format,
                static=static,
            )
        self.model = Model(self.W, store, self.caches, moe_fn=None)
        self.model.tier = self.tier
        if loop_dir:
            assert stq_pack, "the loop adapter wraps the STQ trunk banks: it needs --stq-pack"
            from engine.loop import LoopAdapter

            self.model.loop = LoopAdapter(loop_dir, self.W, self.caches, self.layer_dev, depth=loop_depth,
                                          omega=loop_omega, zero=loop_zero, log=log)
        self.model.hash_state = make_hash_state(model_dir, self.tokenizer, max_seq, devices[0])
        self.tables = {
            L: EngramTable(model_dir, index, L, self.layer_dev[L]) for L in a.engram_layer_ids
        }
        self.model.engram_rows = lambda L, h: self.tables[L].rows(h)
        self.decoder = SM70Decoder(self.model, self.tier)
        self.spec_decoder = (SM70Decoder(self.model, self.tier, T=a.dspark_block_size + 1,
                                         dspark_arena=self.dspark_arena) if spec else None)
        log("ready; " + memory_report(self.layer_dev))

    def _engram_rows(self, ids, S_: int) -> dict:
        if isinstance(ids, int):
            ids = torch.tensor([ids], device=self.layer_dev[0])
        hashes = self.model.hash_state(ids[None], S_)[0]
        return {L: self.tables[L].rows(hashes[:, i, :]) for i, L in enumerate(self.args.engram_layer_ids)}

    def generate(self, ids: list[int], max_tokens: int, temperature: float = 0.0, stop_ids=(1,),
                 decode: str = "graphs", trace_logits: int = 0):
        """decode: "graphs" (SM70Decoder), "steps" (SM70Decoder without graphs), "model"
        (Model.forward) or "spec" (DSpark draft + verify in graphs; greedy only).
        trace_logits > 0 also returns the first N decode logits rows, for comparing the modes."""
        c, m = self.caches, self.model
        self.decoder.use_graphs = decode == "graphs"
        assert decode != "spec" or (self.spec and temperature <= 0), "spec needs --spec and greedy decoding"
        logits, t_prefill = self.prefill(ids)
        if decode == "spec":
            out, acc, t_decode = self._spec_loop(ids, logits, max_tokens, stop_ids)
            dec = self.spec_decoder
            return out, {
                "prompt_tokens": len(ids), "prefill_s": t_prefill,
                "prefill_tps": len(ids) / max(t_prefill, 1e-9), "decode_tokens": len(out),
                "decode_s": t_decode, "decode_tps": len(out) / max(t_decode, 1e-9),
                "spec_steps": len(acc), "mean_accepted": sum(acc) / max(len(acc), 1),
                "tokens_per_step": len(out) / max(len(acc), 1),
                **{f"tier_{k}": v for k, v in self.tier.stats.items()},
                **{f"dec_{k}": v for k, v in dec.stats.items()},
            }, []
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
                logits = self.decode_step(nxt)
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

    def prefill(self, ids: list[int]):
        """Reset the caches and the counters and run the prompt; returns (logits of its last rows, seconds).
        The next decode_step() / spec_iter() continue from it."""
        c, m = self.caches, self.model
        c.len = 0
        c._chunk_inputs.clear()
        for L in c.pending:
            c.pending[L] = None
        m.begin_prompt()
        for k in self.tier.stats:
            self.tier.stats[k] = 0
        for dec in self._decoders():
            for k in dec.stats:
                dec.stats[k] = 0
        prompt = torch.tensor(ids, device=self.layer_dev[0])
        t0 = time.time()
        logits = None
        if self.swa_replay:
            # layers 0..20 over the whole prompt, layers 21..39 once over its last window_size tokens; the
            # drafter is seeded from the replay's main hiddens, as engine/v41_engine.py does
            for s in range(0, len(ids), self.prefill_chunk):
                m.forward(prompt[s : s + self.prefill_chunk], s, prefill=True, need_logits=False,
                          encoder_only=True)
            logits, mh, s_rep = m.decoder_replay(need_logits=True)
            if self.spec:
                m.dspark_seed(mh, s_rep)
        else:
            for s in range(0, len(ids), self.prefill_chunk):
                chunk = prompt[s : s + self.prefill_chunk]
                last = s + chunk.numel() >= len(ids)
                logits, mh = m.forward(chunk, s, prefill=True, need_logits=last)
                if self.spec:
                    m.dspark_seed(mh, s)
        torch.cuda.synchronize()
        return logits, time.time() - t0

    def decode_step(self, nxt: int):
        """Forward one sampled token through the decoder (graphs unless use_graphs is off); its logits."""
        S_ = self.caches.len
        logits = self.decoder.step(nxt, S_, self._engram_rows(nxt, S_))
        self.tier.end_step()
        return logits


    def _reset(self):
        c = self.caches
        c.len = 0
        c._chunk_inputs.clear()
        for L in c.pending:
            c.pending[L] = None
        self.model.begin_prompt()

    @torch.inference_mode()
    def teacher_forced(self, ids: list[int], n_prompt: int) -> torch.Tensor:
        """log-softmax rows [len(ids) - n_prompt, V] (fp32, host) predicting ids[n_prompt:]."""
        self._reset()
        t = torch.tensor(ids, device=self.layer_dev[0])
        rows = []
        for s in range(0, len(ids), self.prefill_chunk):
            lg, _ = self.model.forward(t[s : s + self.prefill_chunk], s, prefill=True, need_logits=True)
            rows.append(torch.log_softmax(lg.float(), -1).cpu())
        return torch.cat(rows)[n_prompt - 1 : len(ids) - 1]

    def _decoders(self):
        return [d for d in (self.decoder, self.spec_decoder) if d is not None]

    def _spec_loop(self, ids, logits, max_tokens, stop_ids):
        t0 = time.time()
        out, acc = [], []
        for burst in self.spec_iter(ids, logits, max_tokens, stop_ids, acc):
            out += burst
        torch.cuda.synchronize()
        return out, acc, time.time() - t0

    @staticmethod
    def probs(lg: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        """The sampling distribution of logits rows [R, V]: softmax(lg / temperature), cut to the smallest
        prefix of mass >= top_p (always at least one token) and renormalised."""
        p = torch.softmax(lg.float() / temperature, -1)
        if top_p < 1.0:
            ps, ix = p.sort(-1, descending=True)
            ps = ps * ((ps.cumsum(-1) - ps) < top_p)
            p = torch.zeros_like(p).scatter_(-1, ix, ps)
            p = p / p.sum(-1, keepdim=True)
        return p

    def spec_iter(self, ids, logits, max_tokens, stop_ids, acc: list, temperature: float = 0.0,
                  top_p: float = 1.0, gen: torch.Generator | None = None):
        """DSpark: draft T-1 tokens after `tok` (the drafter's greedy choices), verify [tok, drafts] in one block,
        keep the accepted drafts plus one token of the verifier's, roll the caches back to it.
        Greedy (temperature 0): a draft is accepted while it equals the verifier's argmax; every emitted token
        is the verifier's argmax given the tokens before it.
        Sampled: speculative sampling with a one-hot draft distribution -- draft i is accepted with probability
        p_i(draft_i) (p = `probs` of the verifier's row i), the first rejected one is replaced by a sample of p_i
        without the draft token, and if all are accepted a bonus token is sampled from the last row. Every
        emitted token is then distributed exactly as plain sampling from the verifier would give.
        Yields each block's tokens as it is verified (the server streams them); `acc` gets the
        accepted-draft count of every block."""
        dec, c = self.spec_decoder, self.caches
        d0 = self.layer_dev[0]
        tv = dec.T
        sample = temperature > 0
        if sample:
            tok = int(torch.multinomial(self.probs(logits[-1:], temperature, top_p), 1, generator=gen))
        else:
            tok = int(logits[-1].argmax())
        n_out = 1
        yield [tok]
        pos = len(ids)  # position of `tok`, not yet forwarded
        block = torch.zeros(tv, dtype=torch.long, device=d0)
        while n_out < max_tokens and tok not in stop_ids:
            drafts, _ = dec.draft(tok, pos - 1)
            block[0] = tok
            block[1:].copy_(drafts)
            lg = dec.step(block, pos, self._engram_rows(block, pos))
            self.tier.end_step()
            if sample:
                pr = self.probs(lg, temperature, top_p)  # [tv, V] on the last GPU
                dr = drafts.long()
                rows = torch.arange(tv - 1, device=pr.device)
                pd = pr[rows, dr]
                u = torch.rand(tv - 1, device=pr.device, generator=gen)
                n_acc = (u < pd).to(torch.int32).cumprod(0).sum()
                resid = pr.clone()
                resid[rows, dr] = 0.0  # the residual max(p - onehot, 0); the last row stays p (bonus token)
                resid = torch.where(resid.sum(-1, keepdim=True) > 0, resid, pr)  # p(draft) = 1: never used
                fix = torch.multinomial(resid, 1, generator=gen).squeeze(1)
                v = torch.cat([n_acc.view(1).long(), dr, fix]).tolist()
                a = v[0]
                emitted = v[1 : 1 + a] + [v[tv + a]]  # the accepted drafts, then the verifier's sample
            else:
                am = lg.argmax(-1)  # [tv] on the last GPU
                n_acc = am[: tv - 1].eq(drafts).to(torch.int32).cumprod(0).sum()
                v = torch.cat([n_acc.view(1).long(), am]).tolist()
                a, cand = v[0], v[1:]
                emitted = cand[: a + 1]  # the accepted drafts, then the verifier's token after them
            for j, t in enumerate(emitted):  # a stop token ends the block
                if t in stop_ids:
                    emitted = emitted[: j + 1]
                    break
            c.rollback(pos + a + 1)
            acc.append(a)
            pos += a + 1
            tok = emitted[-1]
            emitted = emitted[: max_tokens - n_out]
            n_out += len(emitted)
            yield emitted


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
    ap.add_argument("--codebook-quality", type=int, metavar="BITS",
                    help="FP4 vs a BITS-bit per-row codebook (3 = cb3) on the experts that would fit in "
                         "VRAM in that format: teacher-forced agreement, KL, and free generation")
    ap.add_argument("--codebook-all", action="store_true",
                    help="with --codebook-quality: re-quantize every routed expert (GPU and RAM tiers)")
    ap.add_argument("--interactive", action="store_true",
                    help="chat on stdin (multi-turn, /reset clears the history, Ctrl-D quits)")
    ap.add_argument("--decode", default="graphs", choices=("graphs", "steps", "model", "spec"))
    ap.add_argument("--spec", action="store_true", help="load the DSpark drafter (needed for --decode spec)")
    ap.add_argument("--hot-format", default="fp4", choices=("fp4", "cb3"),
                    help="GPU tier format: fp4 (the checkpoint's) or cb3 (3-bit, ~30%% more hot experts, lossy)")
    ap.add_argument("--cold-format", default="fp4", choices=("fp4", "cb3"),
                    help="RAM tier format: fp4, or cb3 (23%% less DDR4 traffic per cold expert, lossy)")
    ap.add_argument("--expert-cache", type=float, default=0.0,
                    help="fraction of the GPU expert slots that cache RAM-tier experts (needs cb3 hot and cold)")
    ap.add_argument("--route-trace", help="write each prompt's decode routing (layer, expert ids) to this .npz prefix")
    ap.add_argument("--compare", help="comma-separated decode modes to run on each prompt, compared against the first")
    ap.add_argument(
        "--prompts-file", help="one prompt per line (\\n for newlines), run after --prompt"
    )
    ap.add_argument(
        "--hot-pack-dir", help="per-GPU hot-expert packs: read, or written after a shard load"
    )
    ap.add_argument(
        "--cold-pack", help="the RAM tier's pack file: read, or written after a shard load"
    )
    ap.add_argument("--stq-pack", help="routed experts from this STQ-1.75bpw pack, all on the GPUs "
                    "(--model-dir must then be DeepSeek-V4.1-Flash-1017)")
    ap.add_argument("--layer-split", help="layers per device, e.g. 11,10,10,9 (default: even)")
    ap.add_argument("--swa-replay", action=argparse.BooleanOptionalAction, default=None,
                    help="CED encoder prefill + Decoder SWA Bounded Replay (default: on with --stq-pack)")
    ap.add_argument("--loop", help="looped-depth adapter directory (e.g. .../adapters/r4bp-000200); needs --stq-pack")
    ap.add_argument("--loop-depth", type=int, default=2, help="passes over the core layers 24..35 (default 2)")
    ap.add_argument("--loop-cd", type=float, default=0.3, help="LoopCD omega before layer 36 (default 0.3; 0 = off)")
    ap.add_argument("--loop-zero", action="store_true", help="zero the adapter: must reproduce the stock tokens")
    ap.add_argument("--prefill-chunk", type=int,
                    help="prompt tokens per prefill pass (default 512; 256 with --stq-pack --no-swa-replay: the "
                         "cards keep ~1-3 GiB free and a full 40-layer 512-token chunk of a 2k prompt ran out of memory "
                         "in the attention on cuda:2; with the replay only layers 0-20 see the chunk, and 1024 runs "
                         "out on cuda:0)")
    args = ap.parse_args()
    spec = args.spec or args.decode == "spec" or "spec" in (args.compare or "")
    # 256-token chunks with --stq-pack unless the replay keeps cuda:2/3 out of the chunk; with DSpark too,
    # whose experts take part of cuda:0/1 (a 2k prompt's second 512-token prefill ran out of memory on cuda:1)
    small = bool(args.stq_pack) and (args.swa_replay is False or spec)
    eng = SM70Engine(
        args.model_dir,
        args.devices.split(","),
        hot_per_layer=args.hot_per_layer,
        lazy_cold=args.lazy_cold,
        hot_pack_dir=args.hot_pack_dir,
        hot_format=args.hot_format,
        cold_format=args.cold_format,
        expert_cache=args.expert_cache,
        cold_pack=args.cold_pack,
        stq_pack=args.stq_pack,
        prefill_chunk=args.prefill_chunk or (256 if small else 512),
        swa_replay=bool(args.stq_pack) if args.swa_replay is None else args.swa_replay,
        loop_dir=args.loop,
        loop_depth=args.loop_depth,
        loop_omega=args.loop_cd,
        loop_zero=args.loop_zero,
        layer_split=[int(c) for c in args.layer_split.split(",")] if args.layer_split else None,
        spec=spec,
    )
    tok = eng.tokenizer
    if args.codebook_quality:
        return codebook_quality(eng, args)
    if args.interactive:
        return interactive(eng, args)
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
        modes = tuple(args.compare.split(",")) if args.compare else (args.decode,)
        runs = {}
        for mode in modes:
            for r in range(args.repeat):
                trace = [] if args.route_trace else None  # one list: the steps stay in order
                for dec in eng._decoders():
                    dec.route_trace = trace
                out, st, traced = eng.generate(ids, args.max_tokens, decode=mode, trace_logits=8)
                if trace:
                    _save_route_trace(f"{args.route_trace}-{prompts.index(prompt)}-{mode}.npz", trace)
                stats = {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()}
                log(f"{mode} run {r}: {json.dumps(stats)}")
                print(repr(tok.decode(out)), flush=True)
                runs[mode] = (out, traced)
        if args.compare:
            ref_out, ref_lg = runs[modes[0]]
            for mode in modes[1:]:
                o, lg = runs[mode]
                same = next((i for i, (x, y) in enumerate(zip(o, ref_out)) if x != y), min(len(o), len(ref_out)))
                rels = [float((x - y).norm() / y.norm()) for x, y in zip(lg, ref_lg)]
                log(f"compare {mode} vs {modes[0]}: first {same} tokens identical of {len(ref_out)}; "
                    f"logit rel diff per step {[round(v, 4) for v in rels]}")
    return 0


def interactive(eng: "SM70Engine", args) -> int:
    """A multi-turn chat on stdin; every turn prefills the whole conversation again."""
    tok = eng.tokenizer
    history: list[dict] = []
    print("ready: type a message (/reset clears the conversation, Ctrl-D quits)", flush=True)
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            return 0
        if not line:
            continue
        if line == "/reset":
            history.clear()
            print("(conversation cleared)")
            continue
        history.append({"role": "user", "content": line})
        text = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) + args.max_tokens > eng.caches.max_seq:
            history[:] = history[-1:]
            print("(context full: earlier turns dropped)")
            text = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
            ids = tok.encode(text, add_special_tokens=False)
        out, st, _ = eng.generate(ids, args.max_tokens, decode=args.decode)
        reply = tok.decode([t for t in out if t != tok.eos_token_id])
        thinking, _, answer = reply.rpartition("</think>")
        if thinking:
            print(f"\033[2m{thinking.strip()}\033[0m\n")
        print(answer.strip())
        print(f"\033[2m[{st['decode_tokens']} tokens, {st['decode_tps']:.1f} tok/s decode, "
              f"{st['prefill_tps']:.0f} tok/s prefill of {st['prompt_tokens']}]\033[0m", flush=True)
        history.append({"role": "assistant", "content": answer.strip()})


def _save_route_trace(path: str, rows: list) -> None:
    """Every decode step's router choices, in step order: layer [n], block size [n] and expert ids
    [n, max T*k] (-1 padded)."""
    import numpy as np

    width = max(e.size for _, e in rows)
    ex = np.full((len(rows), width), -1, dtype=np.int16)
    for i, (_, e) in enumerate(rows):
        ex[i, : e.size] = e.reshape(-1)
    np.savez_compressed(path, layer=np.array([L for L, _ in rows], dtype=np.int16),
                        tokens=np.array([e.shape[0] for _, e in rows], dtype=np.int16), experts=ex)


def codebook_quality(eng: "SM70Engine", args) -> int:
    tok = eng.tokenizer
    prompts = [ln.rstrip("\n").replace("\\n", "\n") for ln in open(args.prompts_file) if ln.strip()]

    def encode(p):
        text = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        return tok.encode(text, add_special_tokens=False)

    base = []
    for p in prompts:
        ids = encode(p)
        out, st, _ = eng.generate(ids, args.max_tokens, decode="graphs")
        lp = eng.teacher_forced(ids + out, len(ids))
        base.append((ids, out, lp))
        log(f"FP4 {st['decode_tps']:.2f} tok/s: {tok.decode(out)!r}")
    bits = args.codebook_quality
    cb_bytes = {3: 14_454_784}.get(bits, EX.EXPERT_BYTES * (bits + 0.25) / 4.25)
    per_layer = [384 if args.codebook_all else min(384, int(c * EX.EXPERT_BYTES / cb_bytes)) for c in eng.per_layer]
    targets = rank_hot(TRACE, eng.args.n_layers, per_layer)
    t0 = time.time()
    n = eng.tier.simulate_codebook(targets, bits)
    log(f"{bits}-bit codebook on {n} experts (the {sorted(set(per_layer))} per layer that would fit in VRAM "
        f"in that format, against {sorted(set(eng.per_layer))} at FP4) in {time.time() - t0:.0f}s")
    agree_all, kl_all = [], []
    for (ids, out, lp), p in zip(base, prompts):
        lq = eng.teacher_forced(ids + out, len(ids))
        tgt = torch.tensor(out)
        agree = float((lq.argmax(-1) == lp.argmax(-1)).float().mean())
        kl = float((lp.exp() * (lp - lq)).sum(-1).mean())
        nll_p = float(-lp.gather(1, tgt[:, None]).mean())
        nll_q = float(-lq.gather(1, tgt[:, None]).mean())
        agree_all.append(agree)
        kl_all.append(kl)
        out_q, st, _ = eng.generate(ids, args.max_tokens, decode="graphs")
        same = next((i for i, (x, y) in enumerate(zip(out_q, out)) if x != y), min(len(out_q), len(out)))
        log(f"{p[:50]!r}: top-1 agreement {agree:.4f}, KL(FP4||cb) {kl:.4f}, NLL of the FP4 text "
            f"{nll_p:.4f} -> {nll_q:.4f}; free generation identical for {same} of {len(out)} tokens, "
            f"{st['decode_tps']:.2f} tok/s")
        log(f"  cb: {tok.decode(out_q)!r}")
    log(f"MEAN top-1 agreement {sum(agree_all) / len(agree_all):.4f}, KL {sum(kl_all) / len(kl_all):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
