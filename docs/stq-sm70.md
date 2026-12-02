# The STQ-1.75bpw pack on 4x V100: every routed expert in VRAM

Branch `stq-pair1`. Why this path exists, what is built and measured, and what is left.

## Why

`sm70-v100-port` serves V4.1-Flash from its FP4 checkpoint with 39 % of the experts in VRAM and the rest
computed by the CPU out of DDR4. End to end that is 4-9 tok/s, and the step is CPU-bound: 66-113 ms per
token on the RAM tier against ~30 ms waiting for the GPUs (docs/sm70-port.md, "End to end"). The host
reads DDR4 at ~32 GB/s (4 of 8 channels populated), so no kernel work on the CPU side moves that much.

`beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` (revision `8963081`, pack 2.0) stores the routed
experts at 1.75 bits per weight. Measured from its headers:

| part | GB | format |
|---|---:|---|
| routed experts, 40 x 384 | 118.91 + 0.68 (suh/svh) | STQ PAIR1, rate groups n = 24/26/32/40, mean n = 28.00 = 1.750 bpw |
| trunk (attention, shared experts, router) | 3.76 | STQ SPEC1 (window 15), norms and router as released |
| globals (embedding, head, vision aligner) | 1.59 | embedding 4-bit affine, head STQ SPEC1 n=96 |
| DSpark (3 MTP stages) | 3.85 | experts PAIR1 n=32, trunk SPEC1 |
| Engram tables | 203.1 | FP8 as released, never on the GPU |

Without DSpark that is **125 GB against 137.4 GB of VRAM** (4 x 32 GiB): every routed expert fits on the
cards, the RAM tier disappears, and the DDR4 is free to hold the Engram tables. With DSpark it is 128.8 GB.

It is also the checkpoint the looped-depth adapter `R4-B'@200` was trained against
(github.com/jasontitus/dsv41-loop-eval), so the loop can later run on the same weights it saw.

Note: the pack is **Flash-1017**, not the V4.1-Flash this branch's FP4 path was built on. Same
`config.json`, different weights (all 48 shards differ), so the STQ trunk has to be used with the STQ
experts; the FP4 trunk cannot be mixed in.

## The format (tools/stq_pair1.py)

EXL3-style trellis banks (QTIP family), as sushi defines them (MIT, `src/exl3/expert_exl3.zig`):

* 16x16 tiles of 256 weights; a tile at rate n is n halfwords = n/2 u32 words, read MSB-first.
* Weight t's 16-bit codeword is the window ending at bit `((t+1) * n) >> 4`, tail-biting (one lap up,
  word index modulo n/2).
* PAIR1 decodes weights 2j and 2j+1 from the window of weight 2j+1: `p = cw * mult`; each weight is the
  fp16 sum of the two halves of `p & mask0` (resp. `rotl(p, rot) & mask1`), times 4096. One row of
  constants per rate.
* Decode order is the tensor-core fragment order (`TC_PERM`); the row-major tile's row is the input index.
* `pair_major` storage: `[E, OT/2, IT, 2, n]`, so an output tile pair's whole K range is contiguous.
* The bank lives in a rotated basis: `y = svh * H(W^T H(x * suh))`, H the 128-point Walsh-Hadamard.
* Rate groups: a layer's experts are split into contiguous groups with their own n, and the pack's
  router rows follow the group order. Slots are therefore the pack's expert indices.

## What is built

| file | what |
|---|---|
| `tools/stq_pair1.py` | the reference decode in numpy, plus layouts, the projection with sushi's fp16 roundings, the float64 oracle and a safetensors reader |
| `tools/test_stq_pair1.py` | CPU checks (28, plus 4 with `--pack`) |
| `tools/fixtures/exl3_pair1_tiles.safetensors` | sushi's fixture, written by sashimi's independent decoder (MIT) |
| `tools/stq_moe_sm70_cuda.cu` | the SM70 kernels: rotate-in, trellis GEMV, SwiGLU + rotate, finish |
| `tools/stq_moe_sm70.py` | `StqBank` / `StqExperts` (a layer's rate groups as one bank) and `moe_forward_stq`, with the contract of `fp4_moe_sm70.moe_forward_sm70_cuda` |
| `tools/test_stq_moe_sm70.py` | the GPU checks and the benchmark |

## Measured (V100-PCIE-32GB, 2026-12-02)

Correctness:

| check | result |
|---|---|
| reference vs sushi/sashimi fixture, every even n 24..64 | bit-exact |
| GPU pair decode, 21 rates x 65,536 codewords | bit-exact |
| GPU tiles through the GEMV's own tap/placement code, 21 rates x 64 tiles | bit-exact |
| one projection vs float64, 8 rates in one bank, both shapes, K split 1 and 3 | rel 2.2e-04 |
| routed MoE vs float64, synthetic, negative and duplicate slots | rel 5.9e-04 |
| routed MoE vs float64, **real layer-0 experts**, one per rate group | rel 5.1e-04 |

Layer 0's 384 experts are 2.59 GB on the card and load in ~1 s from a warm page cache.

Cost of one top-6 call on real layer 0, wall clock including Python launch overhead (K split S):

| T | S=1 | S=2 | S=4 | S=8 |
|---:|---:|---:|---:|---:|
| 1 | 0.55 ms | 0.37 ms | 0.37 ms | **0.34 ms** |
| 2 | 0.64 ms | 0.65 ms | 0.58 ms | 0.58 ms |
| 6 | 1.75 ms | 1.48 ms | 1.42 ms | 1.44 ms |

Profiled (T=1, S=8): the GEMV is 243 us of ~262 us of GPU time; the four small kernels are ~19 us.
Over 40 layers that is ~10.5 ms per token of routed experts on the GPUs, against 66-113 ms of CPU tier
today. Unmeasured as a whole: attention, the trunk, Engram and the hand-off between cards come on top.

### What bounds the GEMV

Nsight Compute, T=1, S=8: **instruction-bound**. 52.5 M instructions executed, IPC 2.9 of 4, issue slots
73 % busy, memory at 32 % of peak (154 GB/s), occupancy 37.5 % (registers). About 15 instructions per
weight pair: two shuffles, a funnel shift and a mask to cut the codeword, multiply/rotate/two masks/two
byte-permutes/one fp16x2 add to decode, two conversions and two FMAs.

Tried and measured slower, on the same slots:

| change | result |
|---|---|
| 4-6 shuffles per step instead of 16 (cut windows out of 2-3 adjacent words) | call 0.33 -> 0.44 ms |
| prefetch step it+1 while decoding step it | GEMV 243 -> 284 us |
| cap registers for 6 / 8 / 10 blocks per SM | 291 / 304 / 320 us |

## What is left

1. **The trunk: SPEC1** (attention projections, shared experts, the head at n=96). Single-codeword
   hash-mask decode with a per-rate `(mult, mask)` row from sushi's `spec1-w15` table, window 15. Same
   GEMV skeleton, different decode and tile order (the trunk banks are in pack order, not pair_major).
2. **Loading the pack into the engine**: per-layer `StqExperts` on the card that owns the layer, the
   router from the trunk files (group order), the embedding's 4-bit affine triple, Engram from NVMe/DDR4.
3. **Fewer instructions per weight in the GEMV.** For T > 1 (DSpark verification, prefill) decode once
   and apply to every pair on the same expert, as `fp4_moe_sm70_cuda.cu` does with `tw`; for T = 1 the
   candidates are Volta's `mma.m8n8k4` (fp16 in, fp32 accumulate) in place of the conversions and FMAs.
4. **The loop** (`R4-B'@200`): layers 24-35 twice with LoRA, the gated entry, LoopCD before layer 36 and a
   separate 128-token SWA ring per pass (vllm_loop/DESIGN.md in the eval kit has the exact math).

## How to run

```bash
# CPU reference (numpy only)
python3 tools/test_stq_pair1.py --pack /mnt/12tb/dsv41-loop/stq-1.75bpw

# GPU kernels and the benchmark (V100 host)
docker run --rm --gpus device=0 --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e TORCH_EXTENSIONS_DIR=/torch-ext -v /mnt/12tb/dsv41-sm70/scratch/torch_ext:/torch-ext \
  --entrypoint python3 -v ~/Workspace/dsv41-sm70:/work -w /work \
  -v /mnt/12tb/dsv41-loop/stq-1.75bpw:/pack:ro geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v4 \
  tools/test_stq_moe_sm70.py --pack /pack
```

`TORCH_EXTENSIONS_DIR` points outside the repo because `.torch_ext/` there is owned by root from earlier
runs as root.
