"""spec_ab.py -- plain greedy decoding or greedy DSpark on fixed prompts: tok/s, tokens a block, and the tokens
(saved, so separate runs can be compared: one process cannot hold both graph sets and a prefill on cuda:3).

    python3 tools/spec_ab.py --mode plain --out /work/.ab-plain.json ...
    DSV41_VERIFY_GROUPED=0|1 python3 tools/spec_ab.py --mode spec --out /work/.ab-spec1.json ...
    python3 tools/spec_ab.py --compare /work/.ab-plain.json /work/.ab-spec1.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with O(1) get and put, with type hints and three unit tests.",
    "prose-es": "Explica en tres párrafos cómo funciona la fotosíntesis y por qué es importante para la vida en la Tierra.",
    "reasoning": "A train leaves Madrid at 9:40 and travels 270 km at 90 km/h, then 150 km at 100 km/h. When does it "
                 "arrive? Explain step by step.",
}


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for name in PROMPTS:
        x, y = A[name]["tokens"], B[name]["tokens"]
        n = min(len(x), len(y))
        same = next((i for i in range(n) if x[i] != y[i]), n)
        print(f"[{name}] {A[name]['tok_s']:.1f} -> {B[name]['tok_s']:.1f} tok/s"
              + (f", {B[name]['per_block']:.2f} tokens a block" if B[name].get("per_block") else "")
              + f" | same tokens for the first {same} of {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--stq-pack")
    ap.add_argument("--mode", choices=("plain", "spec"))
    ap.add_argument("--out")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    import torch
    from engine.sm70_engine import SM70Engine
    eng = SM70Engine(args.model_dir, "cuda:0,cuda:1,cuda:2,cuda:3".split(","), max_seq=4096, stq_pack=args.stq_pack,
                     layer_split=[11, 10, 10, 9], swa_replay=True, prefill_chunk=256, spec=args.mode == "spec")
    tok = eng.tokenizer
    stop = {tok.eos_token_id}
    res = {}
    with torch.inference_mode():
        eng.decoder.use_graphs = True
        for name, p in PROMPTS.items():
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                     tokenize=False), add_special_tokens=False)
            for rep in range(2):  # the first pass captures the graphs
                logits, _ = eng.prefill(ids)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                acc, out = [], []
                if args.mode == "spec":
                    for burst in eng.spec_iter(ids, logits, args.tokens, stop, acc):
                        out += burst
                else:
                    out = [int(logits[-1].argmax())]
                    while len(out) < args.tokens and out[-1] not in stop:
                        logits = eng.decode_step(out[-1])
                        out.append(int(logits[-1].argmax()))
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            res[name] = {"tokens": out, "tok_s": len(out) / dt, "per_block": len(out) / len(acc) if acc else None}
            print(f"[{name}] {args.mode} (DSV41_VERIFY_GROUPED={os.environ.get('DSV41_VERIFY_GROUPED', '1')}): "
                  f"{res[name]['tok_s']:.1f} tok/s" + (f", {res[name]['per_block']:.2f} tokens a block" if acc else ""),
                  flush=True)
    json.dump(res, open(args.out, "w"))
    os._exit(0)


if __name__ == "__main__":
    main()
