"""decode_profile.py -- where a plain decode step's GPU time goes, kernel by kernel (STQ pack, T = 1).

    python3 tools/decode_profile.py --model-dir ... --stq-pack ... [--steps 8]

1. The graphed step's wall time (median of 30 greedy steps), the number the server sees.
2. The same steps replayed under the profiler: CUPTI reports the kernels inside the graphs, so the sum of
   kernel time against the wall tells how much is gaps (graph node launch, device crossings, host).
3. Kernel time grouped by name, per step and per layer, most expensive first.
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from engine.sm70_engine import SM70Engine  # noqa: E402

PROMPT = "Write a Python class implementing an LRU cache with O(1) get and put, with type hints and three unit tests."


def short(name):
    name = name.replace("(anonymous namespace)::", "")
    if name.startswith("void "):
        name = name[5:]
    i = name.find("(")
    return (name[:i] if i > 0 else name)[:90]


def kernel_table(prof, steps, nL, label):
    tot = collections.defaultdict(float)
    cnt = collections.defaultdict(int)
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = short(e.name)
            tot[k] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            cnt[k] += 1
    s = sum(tot.values())
    n = sum(cnt.values())
    print(f"\n[{label}] kernels per step {n / steps:.0f} ({n / steps / nL:.1f} per layer), "
          f"kernel time per step {s / steps / 1e3:.2f} ms ({s / steps / nL:.0f} us per layer)", flush=True)
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:60]:
        print(f"  {v / steps:8.0f} us/step {v / steps / nL:6.1f} us/layer {cnt[k] / steps:5.0f} calls "
              f"{100 * v / s:5.1f}%  {k}", flush=True)
    return s / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--stq-pack", required=True)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()
    devs = "cuda:0,cuda:1,cuda:2,cuda:3".split(",")
    eng = SM70Engine(args.model_dir, devs, max_seq=8192, stq_pack=args.stq_pack, layer_split=[11, 10, 10, 9],
                     swa_replay=True, prefill_chunk=256, spec=False)
    tok = eng.tokenizer
    nL = len(eng.layer_dev)
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                             tokenize=False), add_special_tokens=False)
    with torch.inference_mode():
        eng.decoder.use_graphs = True
        logits, _ = eng.prefill(ids)
        nxt = int(logits[-1].argmax())
        wall = []
        for _ in range(40):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            logits = eng.decode_step(nxt)
            nxt = int(logits[-1].argmax())
            torch.cuda.synchronize(); wall.append(time.perf_counter() - t0)
        w = np.median(wall[10:]) * 1e3
        print(f"[wall] graphed step {w:.2f} ms = {1e3 / w:.1f} tok/s, {w * 1e3 / nL:.0f} us per layer", flush=True)

        acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with profile(activities=acts) as prof:
            for _ in range(args.steps):
                logits = eng.decode_step(nxt)
                nxt = int(logits[-1].argmax())
            torch.cuda.synchronize()
        kg = kernel_table(prof, args.steps, nL, "graphed")
        print(f"[gaps] graphed: wall {w:.2f} ms, kernels {kg / 1e3:.2f} ms -> {w - kg / 1e3:.2f} ms not in kernels",
              flush=True)

        eng.decoder.use_graphs = False
        for _ in range(3):
            logits = eng.decode_step(nxt)
            nxt = int(logits[-1].argmax())
        with profile(activities=acts) as prof:
            for _ in range(args.steps):
                logits = eng.decode_step(nxt)
                nxt = int(logits[-1].argmax())
            torch.cuda.synchronize()
        kernel_table(prof, args.steps, nL, "eager")
    os._exit(0)


if __name__ == "__main__":
    main()
