# Running DeepSeek-V4.1-Flash on 4x Tesla V100 32 GB (SM70) + 256 GB DDR4

Branch `sm70-v100-port`. This document is the map: what blocks the port, what this branch
already does about it, what is measured, and what still has to be run on the V100 host.

Everything here that could be checked without a GPU **was** checked, on an AMD Ryzen 5900X with
AVX2 and no CUDA driver at all. Everything that needs a GPU is labelled as such and comes with
the one command that tests it.

## Why this is worth doing

The routed experts are 15,360 slots of 18,800,640 B = **288.8 GB** at FP4. The single-box
reference implementation (`0xBakeer/deepseek-v41-flash-spark`, from which this tree comes) runs on
a 121 GiB DGX Spark, so it keeps a 74-87 GB hot set resident and **streams 0.92 GB of expert
weights off NVMe per generated token**, which is why it decodes at 2.6 tok/s with the SSD
responsible for over 92% of the step.

A 4x V100 host with 256 GB of DDR4 has 384 GB of memory in two tiers whose bandwidths differ by
roughly 30x:

| tier | capacity | bandwidth | what fits |
|---|---|---|---|
| 4x V100 32 GB HBM2 | 128 GB | ~900 GB/s per card | dense weights, KV, drafter, the hottest experts |
| DDR4 | 256 GB | measured 29 GB/s here (see below) | **the rest of the experts** |
| local NVMe | - | ~2.5-5.5 GB/s | the Engram tables (198 GB, gathered ~12 KB per token) |

288.8 + 18.1 + 7.2 = **314 GB** of weights and caches: it fits the hierarchy with room to spare,
**nothing has to be requantised, and no expert byte has to be streamed**. The measured single-box
recipe cannot do that on the Spark; this box can. What is missing is not capacity, it is the
software to compute the RAM-resident experts -- upstream sglang stages offloaded weights back to
the GPU before computing (`OffloaderV1.forward` does `v.to(device)`), which would put ~1 GB per
token over PCIe 3.0.

## The five blockers, with line references

### B1. The decode is a Blackwell instruction (`cvt.rn.f16x2.e2m1x2`)

`tools/fp4_moe.py:128-154` (and the same idea in `tools/fp4_linear.py`). The instruction is
sm_100a/sm_120a/sm_121a only; on SM70 it does not assemble, and there is no FP4 hardware path.
The whole decode has to be integer arithmetic.

**Done in this branch.** `tools/fp4_decode.py` is the specification -- fp16 exponent/mantissa
fields built with shifts and selects -- and `tools/test_fp4_decode.py` holds it bit-exact against
the reference and against `v41_ref.dequant_fp4_packed` for all 16 codes. `tools/fp4_decode_triton.py`
carries the same arithmetic into Triton and ships `python3 tools/fp4_decode_triton.py --check`,
which compares it on the GPU, code by code, before any of the real kernels are touched.

Two traps are pinned by tests because both produce a model that runs and is quietly wrong:

* the E2M1 grid is not linear in the code, and the mantissa bit is `mag & 1` **except for code 1**
  (0.5 is exactly `2**-1`, not `1.5 * 2**-1`): the naive form decodes it as 0.75;
* the block scale goes on the **accumulator**, not on the weight. `_chunk_dot` computes the fp32
  group partial and scales that; folding a scale of `2**14` into a weight of 6.0 leaves fp16's
  range. `dequant_fp4(scaled=False)` is the kernel-shaped variant.

### B2. bf16 (V100 has no bf16 hardware path)

12 files mention `bfloat16`/`bf16`, 239 occurrences together:

| file | sites | what changes |
|---|---:|---|
| `tools/v41_ref.py` | 46 | reference port; `DSV41_DTYPE` |
| `engine/model.py` | 26 | attention/CSA2/CED and the dense projections |
| `tools/fp8_linear.py` | 24 | dense FP8 linears |
| `tools/cb3_moe.py` | 21 | the 3-bit codebook MoE path |
| `engine/fastdecode.py` | 21 | the decode fast path |
| `tools/fp4_linear.py`, `tools/decode_attn.py` | 18 each | kernels |
| `tools/fp4_moe.py` | 12 | `assert x.dtype == torch.bfloat16`, `h.to(tl.bfloat16)`, the final cast |

This is the bulk of the remaining work and it is mechanical but not blind: fp16 has a smaller
exponent range than bf16, and the places that carry large magnitudes are exactly the ones that
need review. Precedent from this hardware family: 1Cat-vLLM runs V100 with `dtype="half"` and
needed a specific fix to "keep mHC finite under float16" (their PR #658), and sglang's V100 port
forces FP16 process-wide (`SGLANG_SM70_FORCE_FP16`). The relevant sites here are the mHC/HC
mixing and the Engram gate.

### B3. `tl.dot` and the launch configs

`tools/fp4_moe.py:405-407` carries GB10-tuned `(BN, num_warps, num_stages)` triples
(`_UP_CFG`/`_DOWN_CFG`) chosen against 48 SMs, 228 KB of shared memory per SM and ~273 GB/s of
LPDDR5X. A V100 SM has 64 KB of shared memory, 4 warp schedulers and 900 GB/s of HBM2, so those
numbers have to be re-swept rather than inherited. fp16 `tl.dot` on sm70 is expected to work
(the same stack runs Triton MoE/decode kernels on V100 elsewhere) but it is unverified here, which
is exactly why `fp4_decode_triton.py`'s check kernel uses `tl.sum` and not `tl.dot`: it isolates
the decode from that question.

### B4. The host stack is pinned to a GB10

`README.md:203` (`torch==2.13.0+cu130`), `README.md:195-196` (GB10 / sm_121a / CUDA 13 driver),
`README.md:239` (the image is arm64 only), `env.example:2,19`. The V100 host needs CUDA 12.x wheels
(the sglang V100 fork pins `torch==2.9.1+cu128`, 1Cat-vLLM validates 2.10.0+cu128) on x86_64.

### B5. The attention path is unverified on SM70

`engine/model.py` and `engine/fastdecode.py` implement CSA2/CED: the compressor, the C4 indexer,
the sinked softmax and the mHC mixing. Nothing in them is obviously Blackwell-only, but they are
Triton kernels written against a different SM, and no part of them has run on Volta. They are the
part of the port that most resembles a project rather than a sweep.

## What this branch already delivers

| artifact | state | validation |
|---|---|---|
| `tools/fp4_decode.py` | the portable decode, bit-exact (blocker B1) | `python3 tools/test_fp4_decode.py` -- 15 checks, **passing here** |
| `tools/fp4_cpu.c` + `build_fp4_cpu.sh` | fused decode+GEMV, AVX2/FMA, OpenMP | `tools/test_fp4_gemv_cpu.py` -- 21 checks, **passing here** |
| `tools/fp4_expert_cpu.py` | the RAM tier: arena, expert, routed MoE | same suite; agrees with `moe_forward_reference` |
| `engine/caps.py` | blocker B2's decision point: fp16 on sm_70, and the capability gates | `tools/test_caps.py` -- 28 checks, **passing here** |
| `tools/tier_plan.py` | the three-tier planner (VRAM/DDR4/NVMe) | `tools/test_tier_plan.py` -- 43 checks, **passing here** |
| `tools/bench_fp4_cpu.py` | the measured cost of the tier | numbers below |
| `tools/fp4_decode_triton.py` | the decode in Triton + a GPU check | **needs the V100**: `--check` |

107 checks across the four suites, all passing on a machine with no GPU.

Two findings from writing it that are worth more than the code:

* **PyTorch calls `omp_set_num_threads(1)` when it initialises** (its intra-op pool is its own, so
  it disables OpenMP parallelism to stop the two fighting). That is process-global: a tier using
  `#pragma omp parallel for` inherits **one thread** whenever torch has been imported, which in
  this engine is always. Measured: 6.5 ms per expert instead of 0.65 ms, a 10x loss that looks
  like nothing in a profiler. `fp4_cpu_set_threads` exists for that and `kernels()` calls it.
* **Duplicate top-k routes matter.** Top-k can hand the same expert two of a token's six slots;
  the T=1 fast path originally used the first routing weight only and silently dropped the other.
  `h` is linear in that weight, so folding the duplicates before the call is both correct and
  cheaper, and a test asserts the semantics rather than the implementation.

## Measured: the CPU expert tier

`bash tools/build_fp4_cpu.sh && python3 tools/bench_fp4_cpu.py`

Host: AMD Ryzen 9 5900X, 12 cores / 24 threads, AVX2+FMA (no AVX-512), 62 GB DDR4, torch 2.14 CPU.
Copy bandwidth (512 MiB, read+write): 43.7 GB/s.

| threads | ms per expert | GB/s | vs copy ceiling |
|---:|---:|---:|---:|
| 1 | 6.467 | 2.9 | 7% |
| 4 | 3.188 | 5.9 | 13% |
| 8 | 1.633 | 11.5 | 26% |
| **12** | **0.647** | **29.1** | **66%** |
| 24 | 0.846 | 22.2 | 51% |

Breakdown at 24 threads: w1 gate 0.253 ms, w3 up 0.250 ms, clamped SwiGLU 0.013 ms, w2 down
0.253 ms.

29.1 GB/s is 66% of what a `memcpy` achieves on this box, and the kernel is doing the decode on
the way past -- the fused form reads each stored byte once, where materialising to fp32 first
would touch roughly six times the bytes.

## The tier plan, from the planner

`python3 tools/tier_plan.py` builds this out of the repo's own memory terms (`tools/budget.py`),
the routing trace already in `results/`, and exactly one measured input: the CPU tier's rate. With
the Ryzen's 29.1 GB/s and a deliberately conservative 400 GB/s for the GPU expert path:

| tier | routed mass | GB/token | ms/token | tok/s alone |
|---|---:|---:|---:|---:|
| VRAM, 133 slots/layer | 0.758 | 3.42 | 8.5 | 117 |
| DDR4, 251 slots/layer | 0.242 | 1.09 | 37.5 | 26.6 |
| NVMe | 0.000 | 0.00 | 0.0 | - |
| **total** | 1.000 | 4.51 | 46.1 | **21.7** |

All 15,360 slots are resident, nothing is streamed, and the weakest layer covers 1.000 of its
routing. Serialised that is 21.7 tok/s; with the CPU expert work overlapped under the GPU's
attention, 26.6. If the host's CPU side reaches 60 GB/s -- a 16-core server board has more memory
channels than a desktop -- it becomes 37 serialised and 55 overlapped.

The planner's only calibration is the box this engine ships for. Run it with `--profile spark`
against the same trace and it predicts **2.05 tok/s with 1.18 GB of NVMe per generated token**,
where that box was measured at 2.64-2.71 tok/s and 0.92 GB; and **0.739 of the routed mass in the
arena**, where the repo reports a static coverage of 0.748 at 4,000 resident slots. Same regime,
same trace, nothing fitted. That is what makes the V100 numbers worth reading.

**Correction to an earlier estimate in this document.** A naive "35% of the routed work in VRAM,
65% on the CPU" split gives 10.7 tok/s. The trace says the hot set is far hotter than that: 133
slots per layer is 34.6% of the *experts* but **75.8% of the routing**. Ranking is what makes the
CPU tier cheap, which is also why `tools/budget.py`'s ranking rules matter here and not just on
the Spark.

Three levers, in the order they are worth pulling:

1. **The ranking that decides which experts sit in VRAM.** HBM2 at ~900 GB/s against DDR4 at
   29-60 GB/s is a 15-30x difference, and the trace machinery for it already exists
   (`engine/experts.py::rank_from_trace`, `tools/budget.py`). The 0.758 above is that lever
   already pulled with the repo's own trace.
2. **The `cb3` codebook layout for the RAM tier** (14.45 MB per slot instead of 18.80): measured
   here, it moves 0.834 of the routed mass into VRAM and takes the plan to 36.9 serialised / 50.4
   overlapped, at the quality cost the repo already documents.
3. **AVX-512 or AMX** if the host has it. The current kernel is AVX2 because that is what the
   machine that wrote it has; at one thread it is compute-bound (2.9 GB/s) and at twelve it is at
   66% of the copy ceiling, so the headroom is real but on the compute side.

## What to run on the V100 host, in order

Phases 1 to 3 need **no checkpoint and no build of the engine**, and each needs less than the last:
phase 1 wants torch with CUDA and triton (it JITs a kernel), phase 2 wants torch and a C compiler,
and phase 3 wants neither torch nor a GPU -- the planner is plain Python. The 510 GB checkpoint
appears only in phase 4, which is the port work that is not written yet. So these three phases are
how to find out whether the port is worth continuing *before* spending the disk and the GPU time.

```bash
# ---- 0. get the code onto the V100 host. Nothing to compile: the one C file is built in phase 2.
git clone -b sm70-v100-port https://github.com/rtorrero/deepseek-v41-flash-spark.git dsv41-sm70
cd dsv41-sm70
python3 -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"

# ---- 1. does the portable decode survive the GPU?  <- the make-or-break question (blocker B1)
#      It prints the device, compares the decode against the reference code by code, then runs one
#      GEMV over the same bytes against an fp64 oracle. A failure names a code or a K position.
python3 tools/fp4_decode_triton.py --check

# ---- 2. the CPU tier, measured on this host (needs gcc; the .so builds in a second)
bash tools/build_fp4_cpu.sh
python3 tools/test_fp4_gemv_cpu.py
python3 tools/bench_fp4_cpu.py --reps 9        # <- the tier planner's input: this host's GB/s

# ---- 3. the plan, with this host's real CPU rate and its real memory
python3 tools/test_caps.py
python3 tools/test_tier_plan.py
python3 tools/tier_plan.py --cpu-gbs <from phase 2>

# ---- 4. only now the checkpoint, and only once the MoE kernel has been ported:
#      MODEL_DIR=/path/to/DeepSeek-V4.1-Flash python3 tools/test_fp4_moe.py
#      that prints the effective GPU GB/s, which goes back into the planner:
#      python3 tools/tier_plan.py --cpu-gbs <phase 2> --gpu-gbs <phase 4>
```

If step 1 fails, the failure is a specific code or a specific K position, not a vague numerical
complaint, and it tells us whether the correction to make is in `_decode_codes` or in the
activation's stride-2 indexing.

## Where the port stands after the first GPU runs (2026-09-23)

Measured on the real host (4x V100-PCIE-32GB, one card at a time, ephemeral containers over the
sglang-v100 image, llama-swap's own instances left alone):

| step | result |
|---|---|
| decode on SM70, `tools/fp4_decode_triton.py --check` | **passes** -- all 16 codes bit-exact, GEMV against fp64 at rel 1.8e-07 |
| ported MoE kernels, `tools/test_fp4_moe_sm70.py` | **correct** -- rel 6.5e-04 against the fp16 reference, inside 1e-2 of an fp64 oracle, and fp16 `tl.dot` does work on Volta |
| ported MoE kernels, speed | **22 GB/s** at best across a 16-config sweep |
| Triton's own ceiling on that card | 784 GB/s read-only, 781 GB/s copy, 83 TFLOP/s fp16 matmul |

The number that matters turned out not to mean what it first looked like, so a second round of
experiments ran on the card. Same shapes, same container, four measurements:

| experiment | GB/s |
|---|---:|
| a trivial Triton read-only kernel | 784 |
| `torch.matmul` fp16, the same work through cuBLAS | **315** |
| the ported inner loop **with the decode removed** (fp16 weights loaded directly) | **6.5** |
| the ported inner loop with the decode | 9.9 (on packed bytes) |

Removing the decode does not help -- the version *with* the decode is faster -- and neither does
occupancy: a 48-point sweep over BM, BN, num_warps and num_stages stays between 0.8 and 6.5 GB/s,
and *more* programs per SM makes it worse. A dense fp16 GEMM of the same shape through cuBLAS is
**48x faster than the best Triton configuration of the same loop**.

So the conclusion is not "this kernel is mistuned". It is that **Triton's `tl.dot` is not usable on
SM70 at these shapes**: Triton reaches 87% of the card's HBM2 on a pure read and the card's tensor
cores do 83 TFLOP/s through cuBLAS, yet any kernel whose core is a `tl.dot` over these tiles lands
at single-digit GB/s whatever the knobs are. That is the backend, not the structure.

It is also what the rest of the V100 ecosystem does: the sglang-V100 fork this host actually runs
builds a **CUDA** extension for its NVFP4 MoE (`SGLANG_V100_NVFP4_MOE_BUILD_DIR`) and uses
**TileLang** for SM70 attention, and 1Cat-vLLM uses **TurboMind** CUDA kernels for its MXFP4 MoE.
Nobody runs Triton MoE on Volta in production.

What that means for the plan: the GPU tier needs ~40 GB/s to stop being the bottleneck and ~300 GB/s
to disappear behind the CPU tier, and cuBLAS demonstrates the second is reachable on this hardware.
The vehicle has to change -- TileLang (already a dependency of the fork, `tilelang==0.1.8`) or the
ecosystem's CUDA kernels. Tuning this Triton kernel further is not the path.

## The CUDA decode kernels (2026-10-16)

`tools/fp4_moe_sm70_cuda.cu`, behind `fp4_moe_sm70.MoeBackend.CUDA` and the default for calls of up
to 64 pairs. Decode is a GEMV, so these drop `tl.dot` entirely: one warp per weight row, each lane
loads 16 B = one UE8M0 group, decodes through a 16-entry table and accumulates in fp32 with the
scale on the group partial (no fold, no guard). A pair whose slot already appeared earlier in the
call exits, so an expert is read once per launch; a negative slot contributes nothing, which is
the hook for the RAM tier. No host sync: it captures in a CUDA graph.

| T | distinct experts | ms | GB/s |
|---:|---:|---:|---:|
| 1 | 6 | 0.30 | 377 |
| 2 | 11 | 0.49 | 420 |
| 4 | 15 | 0.91 | 310 |
| 6 | 21 | 1.35 | 292 |

V100-PCIE-32GB, `tools/test_fp4_moe_sm70.py` section [4], against 5.5 GB/s for the Triton path on
the same card. Serving more than one pair per pass over an expert (`tw` > 1) is slower at every T:
the inner loop is FMA-bound, so the next step for the GPU tier is half2 math, not wider passes.

## Kernel status on the V100 host (2026-10-16)

Every number is from the real card or the real host, synthetic weights at the checkpoint's shapes.

| piece | file | result |
|---|---|---|
| routed experts, GPU tier | `fp4_moe_sm70_cuda.cu` | 290-420 GB/s at T=1..6 (Triton: 5.5) |
| routed experts, RAM tier | `fp4_cpu.c` `fp4_gemv_q8` | 27 GB/s per expert call, 32 on large calls = the host's read ceiling (fp32 kernel: 13-16); arena interleaved over the 4 NUMA nodes |
| dense fp8 projections | `fp8_linear_sm70_cuda.cu` | 485-680 GB/s of fp8 at T=1, every e4m3 code exact; ahead of fp16 cuBLAS up to T=4 |
| decode attention | `decode_attn.py` `AttnBackend.BMM` | 51 us/layer at T=1, 90 at T=6 in a CUDA graph (Triton on Volta: 0.7-1.3 ms) |

The host's DDR4 reads at ~32 GB/s (4 of 8 channels populated, NPS4), not the 54-74 STREAM prints
for copy/triad, so the RAM tier is budgeted at 30 GB/s. Hot-set coverage across corpora
(`results/keepsets/{code,prose}`: rank on one, measure on the other) is 0.72 / 0.81 / 0.89 of the
routes at 35 / 47 / 59 % of the experts per layer; in-domain it is 0.78 / 0.87 / 0.93. Those three
fractions are what ~105 GB of VRAM holds at FP4 (18.8 MB), cb3 (14.45 MB) and a ~2.6-bit format
(11.6 MB). Per token the RAM tier then reads 1.26 / 0.66 / 0.31 GB cross-domain: 42 / 22 / 10 ms.

Reference point: llama.cpp (`vcruz305/llama.cpp@runtime/deepseek41`, sm_70) on the Q2_K GGUF with
21 of 40 expert layers on the GPUs decodes at 8.1 tok/s and prefills at 98.

What is left is integration, and it needs the checkpoint on disk (510 GB; the Engram shards belong
on NVMe): the bf16 -> fp16 sweep of `engine/model.py` and `engine/fastdecode.py` onto these kernels,
the hot/cold split of each layer's routes between `moe_forward_sm70_cuda` (negative slots for cold
experts) and `moe_forward_cpu` run concurrently, and TP or layer placement over the four cards.

## End to end on the V100 host (2026-10-16)

`engine/sm70_engine.py` serves the full model on 4x V100-32GB + 256 GB DDR4: layers 10 per GPU,
5,960 most-routed experts (39 %, 112 GB) in the GPU arenas and the other 9,400 (177 GB) in the
NUMA-interleaved RAM tier (`engine/tiered.py`), decode in per-layer CUDA graphs
(`engine/sm70_decode.py`). Start from packs: ~10 min (hot packs on the HDD, cold pack on NVMe).

| prompt (chat, thinking on) | decode tok/s | cold routes | CPU ms/token | wait for GPU ms/token |
|---|---:|---:|---:|---:|
| 17 x 23, short answer | 3.9 | 43 % | 82 | 32 |
| Python Fibonacci function | 8.8 | 34 % | 66 | 30 |
| two sentences in Spanish | 6.3 | 60 % | 113 | 30 |

Eager `Model.forward` decodes the same prompts at 2.0-2.5 tok/s; llama.cpp on the Q2_K GGUF at 8.1.
Prefill is ~4-5 tok/s and unoptimised (cold experts run as CPU GEMMs). The graphs give exactly the
ungraphed decoder's tokens and logits; against `Model.forward` the tokens agree and the logits
differ by 8-14 % relative (the decoder's fp16 cuBLAS attention against the model's fp32 softmax
attention), which has not changed a greedy token in the runs so far.

Per token the step is CPU-bound: per layer it is A (attention + router) on the GPU, then the RAM
tier and the GPU-resident experts side by side, then B2; the CPU part is ~0.8 ms per cold route at
~25 GB/s. What moves it: fewer cold routes (a hot set ranked on the actual workload, 3-bit hot
experts to fit more of them), DSpark verification (each cold expert read once for up to 6 tokens),
and the host's four empty DIMM slots (twice the RAM tier's bandwidth).

## Honest status

* The decode, the CPU tier, the capability/dtype layer and the planner are **validated**: 107
  checks across four suites, all passing on a machine with no GPU. The arithmetic is bit-exact
  against the reference and against fp64, and the planner reproduces the measured single-box
  regime without fitting anything.
* The Triton decode is **written and unrun**. No driver, no `nvcc`, and no 510 GB of disk on the
  box this was written on.
* The Triton MoE kernels are correct and slow (5.5 GB/s); decode-sized calls go to the CUDA
  kernels above (290-420 GB/s), and Triton stays for prefill.
* The bf16 -> fp16 sweep (B2) and the attention path (B5) are **not started**. `engine/caps.py`
  gives the sweep its single decision point (`DSV41_DTYPE`, resolving to fp16 on sm_70) and
  `tools/test_caps.py` guards the rule, but the 239 call sites still have to follow it, and the
  ones carrying large magnitudes need review rather than a find-and-replace.
* The tier plan is arithmetic from a measured CPU rate plus the repo's own memory constants. It is
  a plan, not a benchmark of the assembled system: the overlap between the CPU expert work and the
  GPU attention work is a scheduling property the runtime still has to deliver.
