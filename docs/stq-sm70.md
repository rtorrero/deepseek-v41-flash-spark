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
| `tools/stq_spec1.py`, `tools/test_stq_spec1.py` | the SPEC1 reference (trunk), the table digests, and the cross-check against the release checkpoint |
| `tools/stq_trunk_sm70_cuda.cu`, `tools/stq_trunk_sm70.py`, `tools/test_stq_trunk_sm70.py` | the trunk kernels, `StqLinear`, their GPU checks |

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

## The trunk: SPEC1 (tools/stq_spec1.py, tools/stq_trunk_sm70_cuda.cu)

Every dense linear of a layer -- `attn.wq_a`, `wq_b`, `wkv`, the 8-group `wo_a`, `wo_b`, and
`ffn.shared_experts.w1/w2/w3` -- is a SPEC1 bank at n=64 (K4); the head is SPEC1 at n=96 (K6). What differs
from PAIR1: every weight has its own codeword (even and odd windows, cut from one funnel whose high word holds
the even window's first bit), masked to 15 bits; one `(mult, mask)` row per rate from sushi's `spec1-w15`
table; banks in pack order `[IT, OT, n]` (`[G, IT, OT, n]` for `wo_a`). Norms, `attn_sink`, the `hc_*`
mixers and the router `ffn.gate.{weight,bias,bias_vl}` are stored as released.

`StqLinear` (tools/stq_trunk_sm70.py) runs one bank on rows [T, G*K], T <= 8, decoding each weight once for
all T rows (every token of a call shares the trunk, unlike the routed experts).

### Checked against the weights the pack was made from

sushi ships no SPEC1 tile fixture, so `tools/test_stq_spec1.py` holds the decode against the checkpoint the
pack was quantised from, `deepseek-ai/DeepSeek-V4.1-Flash-1017` (revision `08c8657`, on this host at
`/mnt/12tb/models/DeepSeek-V4.1-Flash-1017`; its Engram shards 47/48 are symlinks to the pack's, which are
byte-identical: same LFS sha256). What is left between the two is the quantisation alone; a wrong decode
agrees with nothing.

| check (layer 0), vs Flash-1017 | result |
|---|---|
| both tables re-derive sushi's pinned digests | spec1-w15 `37f72431`, pair1-w16-v1 `c089b4eb` |
| SPEC1 wq_a / wkv / wo_b / wq_b vs FP8 | cos 0.9967 / 0.9968 / 0.9962 / 0.9963, norm ratio 1.000-1.002 |
| same bytes decoded at window 16 (control) | cos ~0.19 |
| SPEC1 wo_a, 8 groups | cos 0.9964-0.9970 |
| router rows (bf16) | the release's rows, permuted: matched cos 1.000, a bijection |
| PAIR1 gate of the first expert of each rate group, via that permutation, vs FP4 | cos 0.9738 (n=40), 0.9503 (32), 0.9094 (26), 0.8915 (24); another expert ~0.000 |

Against the earlier V4.1-Flash release (the checkpoint the FP4 path uses) the same checks give trunk cos
~0.993 with a norm ratio of ~0.98 and experts 0.96 / 0.94 / 0.90 / 0.88: the difference is the fine-tune.

The router check gives the pack's expert order: pack expert e is release expert `perm[e]` (layer 0 starts
8, 28, 250, 4, 21, ...). The engine never needs it -- the pack's own router rows are already in that
order -- but it is what any comparison against the FP4 path has to apply. The expert agreement falls with
the rate as quantisation noise should: this is the per-weight cost of 1.5-2.5 bits, before the trellis
quantiser's Hessian weighting makes the expert's OUTPUT error smaller than its weight error.

### On the card (V100-PCIE, `tools/test_stq_trunk_sm70.py --pack`)

| check | result |
|---|---|
| every 15-bit codeword at n = 16 .. 128, GPU vs reference | bit-exact |
| whole tiles, all 57 rates | bit-exact |
| the 8 real layer-0 linears vs float64, T = 1 and 3 | rel 2.0-2.2e-04 |
| the head, first 1024 logits, T = 2 | rel 2.2e-04 |

Cost (CUDA events, launches from Python): the layer-0 trunk, 8 linears, 81 MB: 0.46 ms at T=1, 0.79 ms at
T=6. The head, 496 MB: 1.19 ms at T=1 (418 GB/s).

Per token that puts the STQ weights at roughly 40 x (0.46 trunk + 0.26 routed) + 1.2 head = ~30 ms on the
GPUs, before attention's own kernels, Engram and the hand-offs between cards; not yet measured as a whole.

## End to end: `engine/sm70_engine.py --stq-pack` (2026-12-02)

```bash
python3 engine/sm70_engine.py --model-dir /mnt/12tb/models/DeepSeek-V4.1-Flash-1017 \
  --stq-pack /mnt/12tb/dsv41-loop/stq-1.75bpw --layer-split 11,10,10,9 --chat --prompt "..."
```

(in the sglang-v100 container, with `--ulimit memlock=-1` and the 1017 checkpoint, the pack and the Engram
directory mounted at their host paths, since the Engram shards are symlinks.)

What it loads:

* everything that is not a trellis bank from the Flash-1017 checkpoint, the way the engine always does
  (norms, router, `hc_*`, compressor, indexer, Engram projections, embedding);
* `engine/stq_tier.py: swap_trunk` then replaces each layer's wq_a/wq_b/wkv/wo_a/wo_b and shared
  w1/w2/w3, and the head, by the pack's `StqLinear`s (tools/v41_ref.py's `dense`, `qlinear`, `mm`,
  `wo_a_proj` and `head_logits` dispatch on `is_stq`; STQ banks take activations unquantised);
* `StqTier`, a drop-in for `TieredExperts` with no RAM tier, holds all 15,360 routed experts, one bank per
  device; `lut[L]` folds in the release-to-pack expert permutation, read off the two routers by exact row
  bytes.

**Memory.** The first full load kept the release's FP8 trunk and the bf16 head: cuda:0 was left with
0.3 GiB and the decoder's graph capture ran out of memory. With the STQ trunk and head (6.5 GB of FP8 and
bf16 freed) the cards sit at 31.0 / 29.7 / 30.6 / 30.0 GiB of 31.7, layers 11/10/10/9. DSpark does not fit
next to it yet and is refused with `--stq-pack`.

**Load time.** 2.5 min from a warm page cache (95 s for the experts), ~10 min cold from the 12 TB HDD. The
Engram tables are on NVMe (`~/models/DeepSeek-V4.1-Flash-1017-engram`, sha256 checked against the Hub),
symlinked from both the checkpoint and the pack.

**Measured**, greedy, chat template, the prompts of the FP4 tiered run in docs/sm70-port.md, second run of
each (graphs already captured):

| prompt | decode tok/s, FP4 tiered (Oct) | decode tok/s, STQ all-GPU | prefill tok/s |
|---|---:|---:|---:|
| 17 x 23, short answer | 3.9 | **16.2** | 54 |
| Python Fibonacci function | 8.8 | **15.6** | 61 |
| two sentences in Spanish | 6.3 | **15.4** | 60 |

All three answers are right (391; an iterative `fibonacci` with F(0)=0; two correct Spanish sentences),
and both runs of each prompt give the same tokens.

A step is ~62 ms. The decoder's `dec_wait_s` is ~82 % of it: per layer the host still records an event,
waits for it and copies the router's output down for a RAM tier that no longer exists (graphs A, then B1
and B2, with a host round trip between). The kernels' own estimate is ~30 ms a token (40 x (0.46 trunk +
0.26 routed) + 1.2 head, plus attention). That suggested half of the step was that structure; it was not
(next section).

### Decode: one graph per layer, and where the step really goes (2026-12-02)

`StqTier.all_gpu` makes `SM70Decoder` capture A + B1 + B2 as one graph per layer (`fuse`): the host queues
the 40 layers, the device crossings and the mirror copies without waiting, and synchronizes once for the
logits. The split path stays for `TieredExperts` (and for `--route-trace`, which needs the router ids on
the host). Same prompts and command as the table above, second run of each:

| prompt | decode tok/s, split graphs | decode tok/s, one graph per layer | step, ms |
|---|---:|---:|---:|
| 17 x 23, short answer | 16.07 | 16.47 | 64.2 -> 62.5 |
| Python Fibonacci function | 15.54 | 15.56 | 62.6 -> 62.6 |
| two sentences in Spanish | 15.46 | 15.56 | 62.8 -> 62.4 |

Token for token the same answers. In one load, A/B over the three prompts: 63.0-63.9 ms a step split,
62.3-62.7 fused. So **about 1 %**: the host now spends ~5.4 ms a step queueing (while the GPUs run) and
~56 ms waiting at the end, instead of 52 ms inside the layers -- those waits were never on the critical
path, B1 ran on the GPU behind them.

Where the step goes, measured with CUDA events around every fused layer graph (no profiler):

* **The four cards run one after another.** With T = 1 every layer needs the previous one: cuda:0's 11
  layers take 16.7 ms, cuda:1 16.5, cuda:2 16.0, cuda:3 13.5, the head 1.1 -- 63.8 ms, the whole step. The
  layer graphs are back to back on each card (span = sum of the graphs within 0.1 ms).
* **A layer is ~1.5 ms of GPU work**, not the ~0.72 of the STQ kernels alone: 1.37-1.55 ms for most layers,
  1.6-2.2 ms for layers 1, 2, 8, 14, 20, 24, 28, 32 and 36 (the Engram layers 1 and 14 among them; the
  others not broken down yet).
* **~190 kernels a layer** (torch.profiler, 8 steps, ~7,600 kernels a step). The STQ kernels are about
  half the time: trunk GEMV ~0.41 ms a layer, routed GEMV ~0.33, their small rotate/finish kernels ~0.08.
  The other half is ~150 PyTorch/Triton kernels of 3-10 us each (on cuda:2, per layer: ~27 dtype copies and
  `.to()` ~130 us, the two HC mix projections `_skinny_kernel` 68 us -- tools/fp32_skinny.py is tuned for
  the GB10, 34 us for 1.5 MB on the V100 --, the rmsnorms' mean/rsqrt/pow ~80 us, the router's fp32 GEMV
  and top-k, the attention's gathers, cats and sorts).
* Host side, per token: ~1.8 ms outside the step, mostly the Engram rows (hash ids, NVMe, H2D) and the
  argmax. Reading the rows lazily, while the layers before their table run (fastdecode.py's form), was
  tried and measured: 0.3 ms a token, and not kept.

So the next decode gains are on the GPU: fewer, larger kernels in graph A (the attention, norm, HC and
router glue), and fewer instructions per weight in the two STQ GEMVs. A graph per device instead of per
layer would only save launch gaps that the events above do not show.

### Prefill (2026-12-02)

The first integration ran prefill through the decode kernels: every (token, expert) pair re-decoded its
expert, and the trunk re-decoded each linear for every 8 rows -- ~57 tok/s on a 2k prompt. Two changes:

* **Trunk:** for more than 8 rows `StqLinear.prefill` decodes the bank once into a dense fp16 copy (the true
  weights, O(1); at most 84 MB, transient) and runs one cuBLAS GEMM per group. Layer-0 trunk at T=512:
  4.8 ms against ~58 ms; rel 2.9e-4 against the GEMV. The head keeps the GEMV (its copy would be 1.3 GB, and
  prefill only asks it for the last rows).
* **Routed experts:** `moe_prefill_stq` groups the chunk's pairs by expert on the host and one warp serves up
  to 8 pairs of an expert per decode (`stq_gemv_rows`). Bit-identical to the per-pair path; layer 0 at T=512:
  49.8 ms against 104.
* **Memory:** the embedding moves to page-locked host memory (`HostEmbedding`, 1.3 GB of cuda:0 back) and the
  allocator runs with `expandable_segments`; with 512-token chunks a 2k prompt still ran out of memory in the
  attention on cuda:2 (31.2 GB of experts there), so `--stq-pack` defaults to `--prefill-chunk 256`.

A 2,048-token prompt now prefills at **147 tok/s** (13.9 s; ~57 before). Profiled, GPU time: the grouped
expert GEMV 68 %, the attention's copies and concatenations 15 %, cuBLAS (the trunk and the engine's own
fp32 GEMMs) 11 %, the other STQ kernels 5 %. Short prompts stay at ~60 tok/s: a 45-token chunk still decodes
most experts once. The control answers are token for token those of the first integration.

### Prefill on the tensor cores, and what they do not fix (2026-12-02)

`stq_mma_rows`: one CTA decodes a 32 x 64 block of an expert into shared memory per step (fp16 true weights)
and multiplies it with every row of the item via Volta WMMA (fp16 in, fp32 accumulate). Correct (rel 1-2e-4
against the per-pair path). What the measurements said, in order:

* **Alone, it lost.** With 128-row items it needed 168 registers a thread (occupancy 18.75 %) and Nsight
  counted 550 M shared-load bank conflicts; with uniform routing at T=256 it took 60 ms a layer against 35 for
  the FMA kernel. At 256-token chunks an expert gets ~4 pairs on average, so the multiply-adds are a small
  part of the work and the decode of the ~300 touched experts dominates; the tensor cores only won from
  T=1024 (79.5 against 82.2 ms), and 1024-token chunks do not fit in memory.
* **The FMA kernel wasted work on small items.** A fixed TT = 8 computed eight rows for experts with two or
  three. The items are now sorted into buckets and each runs `stq_gemv_rows<TT>` with TT = 1, 2, 4, 8 or 16:
  T=256 27.0 ms a layer (from 34.5), T=64 11.2 (from 21.9).
* **Real text routes unevenly.** On a 2k-token document the 16-row bucket took 62 % of the expert time: a
  few experts get most of the pairs, and for them the multiply-adds do dominate. So the two are combined:
  items of up to 16 pairs on the FMA buckets, experts with more on the tensor cores (64-row items, 4 row
  blocks: fewer registers). Synthetic concentrated routing (3/4 of the tokens on 24 experts), T=256: 25.8 ms
  a layer without the tensor cores, 17.4 with; uniform routing is unchanged.

In the engine, the same 2,048-token prompt: **175 tok/s** (11.7 s; 147 before these changes, ~57 at the
first integration). GPU time: routed experts 6.2 s (FMA buckets 4.6, tensor cores 1.7), the engine's
attention copies 1.8 s, cuBLAS 1.4 s (of which ~0.85 s the engine's own fp32 GEMMs), trunk dequant 0.33 s.
The control answers are right; the Fibonacci one now thinks in slightly different words (the tensor cores
round differently) and writes the same code.

### Decoder SWA Bounded Replay (2026-12-02)

`sm70_engine.generate` ran all 40 layers over the whole prompt. `engine/v41_engine.py` (the Spark engine) has
long defaulted to the CED split instead (NOTES.md S.2, tech report 3.2.2): `Model.forward(encoder_only=True)`
runs layers 0..20 -- everything that writes global KV -- over the prompt, and `Model.decoder_replay()` runs
layers 21..39 once over the last `window_size` (128) tokens. `--swa-replay` brings it here, on by default with
`--stq-pack`. It is exact for prompts of at most 128 tokens and an approximation by construction beyond (the
decoder layers' own window then starts inside the replay); measured against the full prefill on the same
prompt (last-token logits):

| prompt | full, 256-token chunks | replay, 256 | **replay, 512** | KL to full (replay 512) | top-1 |
|---:|---:|---:|---:|---:|---|
| 600 tokens | 169 tok/s | 270 | **306** | 2.4e-2 nats (2.6e-3 at chunk 256) | same |
| 2,048 tokens | 177-181 tok/s | 340 | **412-413** | 5.6e-4 nats | same |

(The KL also carries the chunk-size difference: the expert kernels group and round differently per chunk.)
With only layers 0..20 seeing the chunk, cuda:2 and cuda:3 no longer hold the attention of a full chunk, and
512-token chunks fit; 1024 and 2048 run out of memory on cuda:0. So `--stq-pack` now defaults to
`--swa-replay --prefill-chunk 512` (256 with `--no-swa-replay`). The three control answers stay right.

Prefill of a 2,048-token prompt: **~413 tok/s**, from ~57 at the first integration.

What would move prefill further, none of it measured: larger chunks for the routed experts (the decode of the
touched experts is a fixed cost per chunk; the attention's memory on cuda:0 is what holds chunks at 512 --
running the attention core in sub-chunks would need the indexer's per-query top-k and candidate pool kept per
sub-chunk), running the chunks through layers 0-20 as a pipeline over cuda:0 and cuda:1 (today one card works
while the other waits), and fewer instructions per decoded weight.

### DSpark with the pack (2026-12-02)

`--spec` / `--decode spec` now work with `--stq-pack`: `swap_trunk` also swaps the three drafter stages'
trunk (and `main_proj`) for the pack's SPEC1 banks, and `StqDrafter` holds the drafter's 3 x 128 routed
experts (PAIR1 n=32, 3.4 GB). No layer split leaves room for them on cuda:3 alone, so they fill cuda:3 first
and then the encoder cards: cuda:3 243, cuda:1 105, cuda:0 36 (cuda:2, with 31.2 GB of main experts, ran
out of memory in the decoder replay with even 22 of them). A stage spread over several cards runs its MoE on
each and sums, and the draft then runs eagerly (no single-device graph). The replay seeds the drafter
(`dspark_seed` on its main hiddens), as v41_engine does.

Measured, greedy, the control prompts, second run (tokens identical to the plain decode: lossless):

| prompt | plain decode | DSpark | accepted / step | tokens / step |
|---|---:|---:|---:|---:|
| Python Fibonacci function | 15.6 tok/s | **22.4** | 2.58 | 3.58 |
| two sentences in Spanish | 15.6 | 16.0 | 1.56 | 2.56 |
| 17 x 23 (15 tokens) | 16.6 | 11.7 | 0.88 | 1.88 |
| summarise a 2,184-token document (400 tokens) | -- | 14.9 | 1.75 | 2.76 |

So DSpark pays on code and not much elsewhere, for a reason that is structural here: a verify step of 6
tokens costs ~116 ms against ~62 for one token, because the routed-expert work is decode-bound and 6 tokens
touch ~5x as many distinct experts (top-6 each). Grouping a block's pairs by expert would only save the
duplicates. The draft itself is ~10 ms a step (eager, three cards).

Memory: with the drafter on cuda:0/1 a long prompt's second 512-token prefill ran out of memory on cuda:1,
so with DSpark the prefill chunk defaults to 256. DSpark stays off by default.

## The looped depth (2026-12-02)

`--loop <adapter dir>` (engine/loop.py) runs the article's stem loop: prelude 0..23, the core 24..35 `--loop-depth`
times (default 2), LoopCD before layer 36 (`--loop-cd`, default 0.3), coda 36..39. Each pass p >= 1 enters with
the adapter's WorkspaceEntry over the anchor (the state after layer 23) and the previous pass's output, and the
anchor's pre_mix; the core LoRA (rank 16, scale 2, on wq_a/wq_b/wkv/wo_a in 8 groups/wo_b and the shared
expert) is on from pass 1, the coda LoRA whenever depth > 1; each extra pass has its own 128-token window ring
per core layer (the only per-pass state: layers 21..39 only read layer 20's compressed KV). The math is the kit's
`vllm_loop/dsv41_loop/math_ops.py`, and the hook placement was checked line by line against its `plugin.py`
(`run_looped_layers`, the attention / shared-expert hooks). `LoraLinear` wraps the STQ banks and v41_ref
dispatches on `is_stq` as before, so the loop needs `--stq-pack`. One plan (`LoopAdapter.plan`) is walked by
`Model.forward`, `Model.decoder_replay` and the graph decoder, which captures each pass's layers separately
(the LoRA switch and the ring are read at capture) and the anchor / entry / save / LoopCD steps as graphs of
their own.

Measured with R4-B'@200 (trained on this STQ pack), greedy, 4x V100:

* **Gate 0** (`--loop-zero`: entry gates and LoRA zeroed) reproduces the stock tokens exactly on the three
  control prompts; 312 routed pairs a step = 52 layer passes x 6, as two core passes should.
* **Speed**: 11.3-11.7 tok/s decode against 15.4-16.5 stock (+30 % layer passes); prefill unchanged in
  practice (the loop only runs in the 128-token decoder replay).
* **Answers** (`.prompts-quality.txt` + the 17 x 23 prompt, up to 600 tokens):

| prompt | stock | loop, LoopCD 0.3 | loop, LoopCD 0 |
|---|---|---|---|
| Python Fibonacci | right | right (thinks in full sentences, 232 tokens vs 136) | right |
| minimal HTML button page | right | right | right |
| train 14:35 + 2 h 50 min | 17:25 | 17:25 | 17:25 |
| photosynthesis, two Spanish sentences | right | **thinking loops, no answer in 600 tokens** | **same** |
| 17 x 23 | 391 | 391 | -- |

  The repetition does not come from LoopCD (it happens at omega 0 too). The article evaluated LiveCodeBench
  only, at temperature 1.0; greedy decoding makes thinking loops more likely, and the adapter was trained
  with 300 SFT steps on a code-heavy mix. Not measured yet: sampling at temperature 1.0, and the 33-problem
  LiveCodeBench subset the article reports (57.6 % stock vs 75.8 % loop + LoopCD at 1.75 bits), which at
  ~11 tok/s and up to 32K tokens a problem is several hours per arm.

## Serving it: `server/app.py --engine sm70` (2026-12-02)

`engine/sm70_api.py` puts `SM70Engine` behind the OpenAI-compatible server (`server/engine_api.Engine`):
`SM70Engine.prefill()` / `decode_step()` / `spec_iter()` are the pieces of `generate()` it streams from, one
token per step with temperature / top-p sampling (seeded with the request's `seed`), or DSpark's verified
blocks for a greedy request when it was started with `spec`. `scripts/serve-stq-sm70.sh NAME PORT MODEL
[--loop DIR] [--spec]` runs it in the foreground in Docker, which is what llama-swap on vector does
(`deepseek-v4.1-flash-stq` and `deepseek-v4.1-flash-loop`, port 8095, `docker stop` to unload).

Measured on vector, 32K context (`--max-seq`, the default), thinking on by default:

| | load through llama-swap | first request (captures the graphs) | next requests |
| --- | --- | --- | --- |
| stock | 61 s with the pack in page cache | 13.3 tok/s, prefill 2.5 s | 15.4 tok/s, prefill 0.6 s (T 1.0) |
| loop R4-B' | ~60 s | 10.2 tok/s (T 1.0, seed 42) | 11.1 tok/s (greedy) |

The same request with the same `seed` gives the same text twice (168 identical tokens).

GPU memory after loading: 28.6-30.7 of 31.7 GiB per card. The server takes one request at a time; the rest
wait on its lock.

## Tensor parallel? First the glue (2026-12-03)

The layer split runs the four cards one after another, so a decode step uses one GPU at a time. Before
changing that, `tools/tp_layer_proto.py` built one real decoder layer (30) in tensor parallel over the four
cards -- heads, wo_a groups, wo_b's input, every expert's and the shared expert's intermediate dim in
128-blocks (5/5/4/4 of 18), two NCCL all-reduces -- and compared it with the whole layer on one card:

| layer 30, T = 1, CUDA graphs | one card | TP4 |
| --- | --- | --- |
| as the engine runs it | 1367 us | 1223 us |
| with the fused glue below | 871 us | 644 us |

TP4 matches one card (h rel 2.6e-5, same top-6). Only 10 % faster as it stood: `tools/glue_profile.py`
puts ~0.58 ms of the layer's 1.39 ms in ~150 small kernels (copies, reductions, HC mixes, router, RoPE and
norms, the KV gathers and the softmax) that TP replicates on every card, and the trellis GEMVs only halve
when split four ways. NCCL all-reduce between the cards (no NVLink): 19 us per token inside a graph with
`NCCL_P2P_LEVEL=SYS` (30 us through host memory, the image's default), exact over 1200 random reductions;
a kernel reading the peers' memory directly (vLLM's custom all-reduce) is unusable here (~70 MB/s).

`engine/glue_sm70.py` fuses those groups into ~10 Triton kernels with the reference's math and roundings
(`engine/test_glue_sm70.py`: bit-exact or a few ulps each; the attention 1.9e-4 because P @ V is one GEMM
over the window and compressed keys). In the engine (`DSV41_GLUE`, on by default):

| decode, greedy | before | fused |
| --- | --- | --- |
| stock, 5 prompts | 15.4 tok/s | 22.5 tok/s |
| loop R4-B' (server) | 11.5 tok/s | 15.1-15.8 tok/s |

Teacher-forced (`tools/glue_tf.py`, 3 prompts x 192 tokens): KL 7.3e-4 mean, 8.6e-6 median, 0.11 max,
top-1 99.5 % the same. Greedy texts stay identical for 3 of 6 prompts and part at a near-tie after 40-60 %
of the others. Next: TP4 on top (644 us a layer in the prototype, ~2x the fused single card).

## DSpark, sampled (2026-12-03)

`SM70Engine.spec_iter` also takes sampled requests now: speculative sampling with the drafter's greedy
tokens as a one-hot draft -- accept draft i with probability p_i(draft_i), replace the first rejected one by a
sample of p_i without it, a bonus sample when all pass -- which emits exactly plain sampling's distribution.
The server uses it whenever it was started with `spec` (`DSV41_SPEC_SAMPLE=0` to keep sampled requests off it).

With the fused glue DSpark no longer pays: the verify step of 7 tokens costs ~3 single steps, because the
routed GEMV decodes each expert once per (token, expert) pair (42 per layer) instead of once per expert.

| server, 700 tokens | plain | DSpark | tokens / step |
| --- | --- | --- | --- |
| code, greedy | 22.5 tok/s | 21.2 tok/s | 3.04 |
| code, T 1.0 | 21.2 tok/s | 17.6 tok/s | 2.6 |
| prose, T 1.0 | 21.2 tok/s | 13.8 tok/s | 2.07 |

The loop with DSpark runs out of memory on cuda:3 (drafter + LoRA + per-pass rings). So llama-swap serves
both models without it; `deepseek-v4.1-flash-stq-dspark` is there to try. What would make it pay: a verify
MoE that decodes each expert once for all its pairs, inside the graph. That is the next section; it was not
enough.

## DSpark verify: each expert once per block (2026-12-03)

`SM.moe_verify_stq` (engine/stq_tier.py routes every 2..8-token decode call to it; `DSV41_VERIFY_GROUPED=0` for
the per-pair GEMV). `stq_group_pairs` groups the block's pairs by expert on the device -- no host sync, so it stays
inside the decoder's CUDA graphs -- and `stq_gemv_class<1..4>` decodes each expert once for up to 4 of its pairs,
one launch per item size on four side streams forked from and joined back into the layer's stream.

How much there is to share, measured on generated text (`tools/verify_probe.py`): a 7-token window routes its 42
pairs to 24.1 distinct experts on code, 22.7 on Spanish prose, 22.6 on reasoning. Mostly one or two pairs an
expert, so at best ~45 % of the decode goes away.

The kernel shapes tried, real layer 0, a block of ~23 experts in a CUDA graph (`tools/test_stq_moe_sm70.py` [8]):

| verify MoE | ms a layer |
| --- | --- |
| per pair (what it was) | 1.52 |
| prefill's item kernels as they are (TT buckets, no K split) | 2.05-2.46 |
| one TT = 8 for every item (163 registers, 3 blocks an SM) | 2.4 |
| one launch, each block switching to its item size's body | 1.46 |
| one launch per item size, one after another | 1.27 |
| **one launch per item size on four streams** | **1.18-1.22** |

End to end, greedy, 200 tokens (`tools/spec_ab.py`, each arm its own process):

| prompt | plain | DSpark per pair | DSpark grouped | tokens a block |
| --- | --- | --- | --- | --- |
| code | 23.3 tok/s | 19.1 | 20.7 | 2.74 |
| prose (es) | 22.9 | 15.8 | 17.3 | 2.15 |
| reasoning | 22.5 | 7.4 | 8.4 | 1.01 |

+8-13 % for DSpark, still below plain decoding. Grouped and per-pair DSpark emit the same 200 tokens on all
three prompts; DSpark and plain agree on prose and reasoning, and on code for the first 108 tokens (a near-tie
the 7-token verify resolves differently, with or without the grouping).

Where a block's time goes (code prompt, `verify_probe.py`): draft 30 ms (eager: the drafter's experts span
three cards, so it is not one graph), verify 113 ms before the grouping, of which ~61 ms is the routed MoE and
~52 ms the rest (attention, trunk, glue on 7 rows; ~31 ms in a plain step). With ~2.2-2.7 tokens a block,
DSpark only pays if the draft is captured too and the non-MoE part of the verify gets cheaper; a rough ceiling
is ~27 tok/s on code and break-even on prose.

Open: on the reasoning prompt the drafter is almost never accepted (1.01 tokens a block), though its text is
ordinary terse thinking. Not looked into.

## Bench: STQ, STQ + loop, Qwen3.8-Flash-Next (2026-12-03)

Three models behind llama-swap on vector: `deepseek-v4.1-flash-stq` (this engine, fused glue, no DSpark),
`deepseek-v4.1-flash-loop` (the same plus the r4bp-000200 looped-depth adapter) and `Qwen3.8-Flash-Next-NVFP4`
(1Cat vLLM, TP4 with MTP, for reference). One sample per item, T 0.6 / top-p 0.95 for the agentic suite,
the eval kit defaults for LiveCodeBench. Results and scripts: `/mnt/12tb/dsv41-sm70/bench-20261203`,
`bench/agentic_bench.py`, `bench/run_lcb.py`, `bench/summarize.py`.

| | Qwen3.8-Flash-Next | STQ | STQ + loop |
|---|---|---|---|
| agentic, 13 tool-use tasks | 12/13, 56 s | 13/13, 332 s | 9/13, 219 s |
| agentic with the decoding gate | -- | 13/13, 297 s | 12/13, 286 s |
| LCB medium (8), 16K cap | 6/8 (2 caps), 11.6 min | 8/8, 18.4 min | 8/8, 16.3 min |
| LCB hard (6), 20K cap | 1/6 (5 caps), 27.4 min | 2/6 (4 caps), 85.3 min | 3/6 (2 caps), 89.0 min |
| decode on LCB | ~75 tok/s | ~20 tok/s | ~15 tok/s |
| tokens, LCB medium / hard | 54.4K / 118.9K | 22.0K / 103.3K | 14.5K / 80.4K |

- The loop makes the model terser and better at hard problems (fewer cap hits: 2 vs 4) at 0.75x the decode
  speed, so wall time ends up about the same. But it broke the DSML tool-call format in 4 of 13 agentic tasks
  until the server's decoding gate was enabled for this engine (`SM70ApiEngine.supports_grammar`).
- Qwen is ~4x faster per token, but uses 2.5x the tokens on medium problems and hits the cap on most hard ones;
  its one agentic miss is a wrong choice (an in-stock cable, but not the cheapest one in stock).
- Small samples: one run, 8 + 6 problems. A difference of one problem is noise.

## Decode kernels, second pass (2026-12-03)

`tools/decode_profile.py` profiles the graphed decode step kernel by kernel. CUPTI sees the kernels inside the
graphs, and their sum matches the wall time to 0.1 ms, so there are no launch gaps left: the step is kernel
time. Before this pass, at 45.0 ms a step (22.2 tok/s), a layer was 1140 us: trunk GEMV + finish 461, routed
GEMV 335, everything else ~340 (HC mixes, router, attention core, the MoE combine's copies, the indexer's
top-k and sort).

| change | where | measured |
|---|---|---|
| trunk K split: cap 8 -> power of two near 4096 warps, at least 4 K steps a warp | `StqLinear.splits` | wq_a 29 -> 17 us, wkv 28 -> 11 (they had 320 and 128 warps) |
| trunk GEMV at n = 64 (every layer bank): `tap()` is constants there, one shuffle per tile instead of eight | `trunk_gemv<TT, 64>` | wq_b / wo_a / wo_b 634-663 -> 725-782 G weights/s; layer trunk 346 -> 256 us (`tools/trunk_sweep.py`, layer 30, T = 1) |
| routed GEMV: a lane's four windows sit in 31 bits for n <= 42 (the pack has 24, 26, 32, 40), so two shuffles and a funnel shift per tile replace 8 shuffles (16 + 8 selects at n = 40) | `FastDec` in `stq_moe_sm70_cuda.cu`, in all four GEMV kernels | T = 1 in a graph: 316 / 302 / 322 -> 291 / 269 / 269 us (layers 0 / 20 / 39); verify block 1.18 -> 0.99 ms; prefill 10-25 % |
| MoE output: parts sum + fp16 rounding + shared expert add in one kernel | `glue_sm70.moe_combine` | ~25 us a layer of reduce / copies / add -> 5 us |
| indexer: sort the top-512 by rank counting (indices are distinct) | `glue_sm70.sorted_topk_` | 62 us -> 3.2 us a call (8 a step) |
| router 384 programs instead of 96; hc_pre_norm 16 warps | `glue_sm70.router`, `hc_pre_norm` | 19.5 -> 13.1 us; 6.0 -> 5.5 us (`tools/glue_tune.py`) |
| the 128-point Hadamard of every rotate / mid / finish: stages 1-16 by shuffles, 32 and 64 from one smem exchange (14 `__syncthreads` -> 2); the trunk finish's K-split sum unrolled | `fwht128` in both `.cu` | bit-identical to the previous kernels (`bitcmp`, trunk and routed, T = 1 and 7); trunk finish 36 -> 33 us a layer, rotate-in 25 -> 22 |

The FastDec idea is the one the table under "What bounds the GEMV" says lost (4-6 shuffles with per-lane
selects). The difference: pair t = 4l + j's window ends at l*n/2 + ((j+1)*n >> 3), so everything that depends on
the lane goes into one realignment per tile (word a0, a1 and a shift o, computed once per warp), and each pair is
the same shift and mask as before. Rates above 42 keep the old decoder (`TapDec`), chosen per warp.

Correctness: `tools/test_stq_moe_sm70.py` 30/30 (whole tiles now go through the GEMV's own decoder, both
decoders across all 21 rates, bit-exact), `tools/test_stq_trunk_sm70.py` 20/20 (rel 2.0-2.2e-4 against float64,
as before), `engine/test_glue_sm70.py` all ok (moe_combine within one fp16 ulp; the sort identical).
Teacher-forced fused vs torch path (`tools/glue_tf.py`, 576 positions): KL mean 7.6e-4, median 1.4e-5, max
0.045, top-1 99.5 % (before this pass: 7.3e-4 / 8.6e-6 / 0.107 / 99.5 %).

End to end (`tools/decode_profile.py`): 45.0 -> **35.0 ms a step, 22.2 -> 28.6 tok/s**, a layer 1140 -> 875 us
(35.9 ms / 27.9 tok/s before the Hadamard change).
`tools/spec_ab.py`, greedy, 200 tokens on short prompts: code / prose-es / reasoning 23.3 / 22.9 / 22.5 ->
**29.5 / 29.6 / 29.7 tok/s**; the tokens match the old build for the first 91 / 99 / 200 (then a near-tie
flips, as with any change of summation order). DSpark: 25.1 / 19.8 / 9.9 tok/s (was 20.7 / 17.3), still below
plain; the reasoning prompt still drafts ~1.01 tokens a block.

Where the 875 us a layer go now (kernel time 844): routed GEMV 259, trunk GEMV 234, trunk finish + rotate-in 55,
HC mixes and pre-norm / post ~57, router 31, attention core (gather, two cuBLAS GEMMs + split-K reduce, softmax)
~37, the indexer's torch top-k ~18, the head (n = 96, generic GEMV) 27, compressor / indexer torch ops ~30.

**Tried, not kept: the multiply-adds on the tensor cores.** Volta's `mma.m8n8k4` (fp16 in, fp32 accumulate) fits
the decode if lane l decodes virtual lane 4 * rl + q's pairs (q its quad pair, rl its row in it): a quad pair's
lanes then share one k set and the decoded fp16x2 pairs are A fragments as they are, no conversions, no FMAs.
`tools/mma_probe.py` measured the fragment layout and found fp16 subnormal inputs exact. Results:

| GEMV | FMA | tensor cores |
|---|---|---|
| decode, T = 1, layers 0 / 20 / 39 (B column 0 real) | 291 / 269 / 269 us | 285 / 285 / 286 us |
| verify block, items of <= 4 pairs (graph, S = 4) | 1.016 ms | 1.011 ms |

Both checks passed (rel vs float64 unchanged). With FastDec the GEMVs are bound by the decode itself and memory
latency, not by the FMAs, so taking the FMAs away buys nothing.

## What is left

1. **Fuse the glue of graph A.** Done: one graph per layer when nothing is cold (~1 %, see "Decode: one
   graph per layer"). What is left there is ~150 small kernels a layer, ~0.75 ms of the ~1.5 ms: dtype
   copies, rmsnorms, the HC mix projection (a V100 tuning of tools/fp32_skinny.py), router and attention
   glue. Any change to their math has to be checked against the token-identical outputs above.
2. **Fewer instructions per weight.** Done in part (see "Decode kernels, second pass"): one or two shuffles
   per tile. The tensor cores in place of the FMAs were tried and gain nothing (same section); what is left is
   the decode itself (multiply, masks, permutes, the fp16 add: ~9 instructions a pair).
3. **The loop, evaluated**: sampling (temperature 1.0, as the article) and the kit's 33-problem LiveCodeBench
   run (`bench_data/lcb_eval.py`), stock vs loop + LoopCD.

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
# (same container) tools/test_stq_trunk_sm70.py --pack /pack

# The cross-check against the checkpoint the pack came from (numpy, CPU; ~2 min)
python3 tools/test_stq_spec1.py --pack /mnt/12tb/dsv41-loop/stq-1.75bpw \
  --release /mnt/12tb/models/DeepSeek-V4.1-Flash-1017
```

`TORCH_EXTENSIONS_DIR` points outside the repo because `.torch_ext/` there is owned by root from earlier
runs as root.
