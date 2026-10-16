"""test_sm70_layers.py -- the first NL layers on real weights, compute dtype vs an fp32 oracle.

Run once with DSV41_DTYPE=fp32 (every fp8/FP4 weight dequantised to fp32, fp32 GEMMs) to write
the oracle, then with the device's own dtype (fp16 on a V100) to compare. Covers an Engram layer
(1), a KV-source layer with the compressor and indexer (2), prefill and single-token decode.

    DSV41_DTYPE=fp32 python3 engine/test_sm70_layers.py --save /tmp/ref.pt
    python3 engine/test_sm70_layers.py --compare /tmp/ref.pt
"""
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
from engine.engram import EngramTable, make_hash_state  # noqa: E402
from engine.model import Caches, Model, Weights  # noqa: E402

PROMPT = ("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n"
          "    return fibonacci(n - 1) + fibonacci(n - 2)\n\n# The French Revolution began in 1789 and")


def moe_fn_for_dtype():
    if R.CDT == torch.float32:
        return K.moe_forward
    import fp4_moe_sm70 as S

    def moe(x, slots, weights, arena, limit):
        if slots.numel() <= S.CUDA_MAX_PAIRS:
            return S.moe_forward_sm70_cuda(x.to(torch.float16).contiguous(), slots, weights, arena, limit)
        return K.moe_forward(x, slots, weights, arena, limit)
    return moe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=4, help="single-token steps after the prompt")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args_ = ap.parse_args()
    md = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/DeepSeek-V4.1-Flash"))
    dev = "cuda"
    print(f"compute {R.CDT}, residual {R.RDT}, sm70 kernels {R.SM70}, layers 0..{args_.layers - 1}")
    index = json.load(open(f"{md}/model.safetensors.index.json"))
    a = R.Args.from_json(f"{md}/inference/config.json")
    t0 = time.time()
    W = Weights(md, index, a, dev, n_layers=args_.layers, load_mtp=False)
    arena = K.ExpertArena(400, dev)
    store = EX.ExpertStore(md, index, arena, args_.layers, transient_slots=384, io_threads=8)
    caches = Caches(a, 4096, dev)
    m = Model(W, store, caches, moe_fn_for_dtype())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(md)
    m.hash_state = make_hash_state(md, tok, 4096, dev)
    tables = {L: EngramTable(md, index, L, dev) for L in a.engram_layer_ids if L < args_.layers}
    m.engram_rows = lambda L, h: tables[L].rows(h)
    print(f"loaded in {time.time() - t0:.0f}s")

    ids = torch.tensor(tok.encode(PROMPT, add_special_tokens=False), device=dev)
    T = ids.numel()
    states = []
    t0 = time.time()
    m.forward(ids[: T - args_.decode], 0, prefill=True, need_logits=False)
    states.append(m.last_h.float().cpu())
    for i in range(T - args_.decode, T):
        m.forward(ids[i:i + 1], i, prefill=False, need_logits=False)
        states.append(m.last_h.float().cpu())
    print(f"prefill {T - args_.decode} tokens + {args_.decode} decode steps in {time.time() - t0:.1f}s")
    finite = all(bool(s.isfinite().all()) for s in states)
    amax = max(float(s.abs().max()) for s in states)
    print(f"residual finite: {finite}, max |h| {amax:.1f}")

    if args_.save:
        torch.save(states, args_.save)
        print(f"saved {args_.save}")
    if args_.compare:
        ref = torch.load(args_.compare)
        worst = 0.0
        for k, (got, want) in enumerate(zip(states, ref)):
            e = float((got - want).norm() / want.norm())
            cos = float(torch.nn.functional.cosine_similarity(got.flatten(1), want.flatten(1)).min())
            worst = max(worst, e)
            print(f"  {'prefill' if k == 0 else f'decode {k}':>9}: rel {e:.2e}  min row cosine {cos:.6f}")
        ok = finite and worst < 2e-2
        print(f"{'PASS' if ok else 'FAIL'}: worst rel {worst:.2e} (target < 2e-2)")
        return 0 if ok else 1
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
