"""verify_probe.py -- where a DSpark block's time goes, and how many distinct experts its 7 tokens use.

    python3 tools/verify_probe.py --model-dir ... --stq-pack ... [--tokens 160]

1. Routing: greedy-decodes a few prompts eagerly and records every layer's bank slots per token; prints the
   mean number of distinct experts per window of 7 consecutive tokens (what one verify block would route).
2. The routed MoE of one layer per card on those real windows: per-pair GEMV at T = 7 (the verify path now),
   T = 1 (a plain step), and the pairs grouped by expert (moe_prefill_stq's kernels, items prebuilt).
3. One code prompt through DSpark with graphs: draft vs verify time per block, and a plain step for reference.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from engine.sm70_engine import SM70Engine  # noqa: E402
import stq_moe_sm70 as SM  # noqa: E402

PROMPTS = [
    "Write a Python class implementing an LRU cache with O(1) get and put, with type hints and three unit tests.",
    "Explica en tres párrafos cómo funciona la fotosíntesis y por qué es importante para la vida en la Tierra.",
    "A train leaves Madrid at 9:40 and travels 270 km at 90 km/h, then 150 km at 100 km/h. When does it arrive? "
    "Explain step by step.",
]


def cuda_ms(fn, reps=1):
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--stq-pack", required=True)
    ap.add_argument("--tokens", type=int, default=160)
    args = ap.parse_args()
    devs = "cuda:0,cuda:1,cuda:2,cuda:3".split(",")
    eng = SM70Engine(args.model_dir, devs, max_seq=8192, stq_pack=args.stq_pack, layer_split=[11, 10, 10, 9],
                     swa_replay=True, prefill_chunk=256, spec=True)
    tok = eng.tokenizer
    tier = eng.tier
    nL = len(eng.layer_dev)
    rec, on = [], [False]
    orig = tier._gpu_moe

    def spy(y, slots, weights, dev, limit):
        if on[0]:
            rec.append(slots.detach().reshape(-1).to(torch.int32).cpu().numpy().copy())
        return orig(y, slots, weights, dev, limit)

    tier._gpu_moe = spy
    ids_all = [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                  tokenize=False), add_special_tokens=False) for p in PROMPTS]

    # ---- 1. routing of generated tokens
    per_prompt = []
    with torch.inference_mode():
        eng.decoder.use_graphs = False
        for ids in ids_all:
            logits, _ = eng.prefill(ids)
            rec.clear()
            on[0] = True
            nxt = int(logits[-1].argmax())
            for _ in range(args.tokens):
                logits = eng.decode_step(nxt)
                nxt = int(logits[-1].argmax())
            on[0] = False
            assert len(rec) == args.tokens * nL, (len(rec), args.tokens, nL)
            per_prompt.append(np.stack(rec).reshape(args.tokens, nL, -1))  # [tokens, layers, k]
    tier._gpu_moe = orig
    names = ["code", "prose-es", "reasoning"]
    for nm, r in zip(names, per_prompt):
        u = [len(np.unique(r[i:i + 7, L])) for L in range(nL) for i in range(0, r.shape[0] - 7, 7)]
        print(f"[route] {nm}: distinct experts per 7-token window: mean {np.mean(u):.1f} of 42 "
              f"(min {min(u)}, max {max(u)})", flush=True)

    # ---- 2. the routed MoE of one layer per card on real windows
    a = eng.args
    D = a.dim
    with torch.inference_mode():
        for L in (5, 15, 25, 35):
            dev = eng.layer_dev[L]
            torch.cuda.set_device(dev)
            ex = tier.ex[dev]
            r = per_prompt[0]
            wins = [r[i:i + 7, L] for i in range(0, r.shape[0] - 7, 7)][:16]
            y7 = (torch.randn(7, D, device=dev) * 0.5).half()
            w7 = torch.full((7, 6), 1 / 6, device=dev)
            t7, t1, tg, ni = [], [], [], []
            for wv in wins:
                s7 = torch.from_numpy(wv.astype(np.int32)).to(dev)
                f7 = lambda: SM.moe_forward_stq(y7, s7, w7, ex, a.swiglu_limit, splits=tier.splits)
                f1 = lambda: SM.moe_forward_stq(y7[:1].contiguous(), s7[:1], w7[:1], ex, a.swiglu_limit,
                                                splits=tier.splits)
                f7(); f1()
                t7.append(cuda_ms(f7, 5))
                t1.append(cuda_ms(f1, 5))
                sl = s7.reshape(-1).contiguous()
                rows, islot, istart, inum = SM.prefill_items(sl.cpu().numpy(), SM.ROWS_PER_ITEM)
                islot, istart, inum, bounds = SM.bucket_items(islot, istart, inum)
                rows, islot, istart, inum = (torch.from_numpy(np.ascontiguousarray(x)).to(dev)
                                             for x in (rows, islot, istart, inum))
                P, I = 42, ex.gate.d_out
                xt = torch.empty((2, P, D), dtype=torch.float16, device=dev)
                xd = torch.empty((P, I), dtype=torch.float16, device=dev)
                part = torch.empty(2 * P * max(I, D), dtype=torch.float32, device=dev)
                parts = torch.empty((P, D), dtype=torch.float32, device=dev)
                wg = w7.reshape(-1).contiguous()
                fg = lambda: SM.ext().moe_prefill_stq(y7, sl, wg, islot, istart, inum, rows, bounds,
                                                      *ex.gate.args(), *ex.up.args(), *ex.down.args(),
                                                      xt, xd, part, parts, 6, float(a.swiglu_limit))
                fg()
                ref = SM.moe_forward_stq(y7, s7, w7, ex, a.swiglu_limit, splits=tier.splits, return_parts=True)
                err = (parts - ref).abs().max().item() / max(ref.abs().max().item(), 1e-9)
                tg.append(cuda_ms(fg, 5))
                ni.append(len(np.unique(wv)))
            print(f"[moe] layer {L} {dev}: T=1 {np.mean(t1):.3f} ms, T=7 per-pair {np.mean(t7):.3f} ms, "
                  f"T=7 grouped {np.mean(tg):.3f} ms ({np.mean(ni):.1f} experts; rel err {err:.1e})", flush=True)

    # ---- 3. DSpark blocks with graphs: draft vs verify
    with torch.inference_mode():
        eng.decoder.use_graphs = True
        dec = eng.spec_decoder
        ids = ids_all[0]
        logits, _ = eng.prefill(ids)
        nxt = int(logits[-1].argmax())
        steps = []
        for _ in range(40):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            logits = eng.decode_step(nxt)
            nxt = int(logits[-1].argmax())
            torch.cuda.synchronize(); steps.append(time.perf_counter() - t0)
        print(f"[step] plain decode step {np.median(steps[5:]) * 1e3:.1f} ms", flush=True)
        logits, _ = eng.prefill(ids)
        tok0 = int(logits[-1].argmax())
        pos = len(ids)
        tv = dec.T
        block = torch.zeros(tv, dtype=torch.long, device=eng.layer_dev[0])
        td, tvv, accs = [], [], []
        for _ in range(40):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            drafts, _ = dec.draft(tok0, pos - 1)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            block[0] = tok0
            block[1:].copy_(drafts)
            lg = dec.step(block, pos, eng._engram_rows(block, pos))
            tier.end_step()
            am = lg.argmax(-1)
            n_acc = int(am[: tv - 1].eq(drafts).to(torch.int32).cumprod(0).sum())
            torch.cuda.synchronize(); t2 = time.perf_counter()
            eng.caches.rollback(pos + n_acc + 1)
            pos += n_acc + 1
            tok0 = int(am[n_acc])
            td.append(t1 - t0); tvv.append(t2 - t1); accs.append(n_acc)
        print(f"[spec] draft {np.median(td[5:]) * 1e3:.1f} ms, verify {np.median(tvv[5:]) * 1e3:.1f} ms, "
              f"tokens/block {np.mean(accs[5:]) + 1:.2f}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
