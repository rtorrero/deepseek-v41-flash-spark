"""glue_tf.py -- teacher-forced A/B of the fused decode kernels (engine/glue_sm70.py) in the real engine.

    python3 tools/glue_tf.py --stq-pack ... [--loop DIR]

For each prompt: a greedy continuation is generated once; then the same tokens are forced through the decoder
(eager, no graphs) with sm70_decode.GLUE off and on, and the two log-softmax rows of every position are
compared: KL(unfused || fused), the top-1 agreement, and the largest KL.
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from engine import sm70_decode as D  # noqa: E402
from engine.sm70_engine import SM70Engine  # noqa: E402

PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and tests.",
    "Explica con detalle cómo funciona la fotosíntesis y por qué es importante para la vida en la Tierra.",
    "A store sells pens at 3 for 2 EUR and notebooks at 4.50 EUR. Ana buys 12 pens and 3 notebooks and pays "
    "with a 50 EUR note. How much change does she get? Think step by step.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/mnt/12tb/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--stq-pack", default="/mnt/12tb/dsv41-loop/stq-1.75bpw")
    ap.add_argument("--loop", default=None)
    ap.add_argument("--tokens", type=int, default=192)
    a = ap.parse_args()
    eng = SM70Engine(a.model_dir, ["cuda:0", "cuda:1", "cuda:2", "cuda:3"], stq_pack=a.stq_pack,
                     layer_split=[11, 10, 10, 9], swa_replay=True, prefill_chunk=512, loop_dir=a.loop)
    tok = eng.tokenizer
    tot = {"kl": [], "agree": 0, "n": 0, "maxkl": 0.0}
    for p in PROMPTS:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                 tokenize=False), add_special_tokens=False)
        D.GLUE = True
        with torch.inference_mode():
            seq, _, _ = eng.generate(ids, a.tokens)
        rows = {}
        for flag in (False, True):
            D.GLUE = flag
            eng.decoder.use_graphs = False
            out = []
            with torch.inference_mode():
                logits, _ = eng.prefill(ids)
                for t in seq:
                    out.append(torch.log_softmax(logits[-1].float(), -1).cpu())
                    logits = eng.decode_step(t)
            rows[flag] = torch.stack(out)
        r0, r1 = rows[False], rows[True]
        kl = (r0.exp() * (r0 - r1)).sum(-1)
        agree = (r0.argmax(-1) == r1.argmax(-1)).float()
        tot["kl"] += kl.tolist()
        tot["agree"] += int(agree.sum())
        tot["n"] += len(seq)
        tot["maxkl"] = max(tot["maxkl"], float(kl.max()))
        print(json.dumps({"prompt": p[:40], "tokens": len(seq), "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                          "top1_agree": float(agree.mean())}), flush=True)
    k = torch.tensor(tot["kl"])
    print(json.dumps({"ALL": True, "positions": tot["n"], "kl_mean": float(k.mean()), "kl_median": float(k.median()),
                      "kl_max": tot["maxkl"], "top1_agree": tot["agree"] / tot["n"]}), flush=True)


if __name__ == "__main__":
    main()
