// stq_moe_sm70_cuda.cu -- decode-sized routed MoE on sushi's STQ/PAIR1 trellis banks, for SM70 (V100).
//
// The bytes are the DeepSeek-V4.1-Flash-1017 STQ-1.75bpw pack's (tools/stq_pair1.py is the format and
// the reference). Nothing in the format needs Apple hardware: a weight pair is one 32-bit multiply, a
// rotate, two masks and one fp16x2 add, all of which Volta has.
//
// A bank [in, out] is held in the rotated basis, y = svh * H(W^T H(x * suh)), so one expert is five
// steps, each its own kernel here:
//
//   stq_rotate_in   xt = fp16(H(fp16(x) * suh))          per (pair, projection), gate and up together
//   stq_gemv        inner partials = xt @ W              the trellis GEMV, split over K
//   stq_mid         g, u = svh * H(inner); h = SwiGLU    then xd = fp16(H(h * suh_down))
//   stq_gemv        down inner partials
//   stq_finish      parts = wgt * svh * H(inner)         fp32, the FP4 path's `parts` contract
//
// The GEMV. One warp owns one OUTPUT TILE PAIR (32 output columns) of one expert over a slice of K.
// That is exactly the unit `pair_major` stores contiguously: per K step of 16 rows, the two tiles'
// n halfwords each, so a step is n u32 words read as one coalesced load (n <= 64: two per lane at
// most) and redistributed with shuffles. Lane l decodes the 8 weights the tensor-core fragment order
// gives it in each tile -- rows (l%4)*2 + {0, 1, 8, 9}, columns l/4 and l/4 + 8 -- so it needs four
// activations per step and keeps four accumulators; the four lanes that share a column reduce at the
// end. The window positions inside a step depend only on (n, lane), so they are computed once.
//
// The rate n is read per expert at run time (`nhw[slot]`): a DeepSeek layer mixes rate groups (layer
// 0: n = 40, 32, 26 and 24), and a run-time n keeps one launch per projection and no host sync, so a
// call can be captured in a CUDA graph. The PAIR1 row is a constant-memory lookup on n.
//
// A negative slot is a pair this arena does not hold: it contributes nothing and its `parts` rows are
// zero, as in fp4_moe_sm70_cuda.cu, so the RAM tier can add its rows afterwards.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

namespace {

constexpr int WARPS = 4;
constexpr int HAD = 128;
constexpr float HAD_SCALE = 0.08838834764831845f;  // 1/sqrt(128)
constexpr float PAIR_SCALE = 4096.f;               // folded out of the decode, applied to each sum
constexpr unsigned FULL = 0xffffffffu;

struct Row {
  uint32_t mult, rot, mask0, mask1;
};

// sushi PAIR1_ROWS / sashimi PAIR1_CONSTANTS, n = 24, 26 ... 64. Must match tools/stq_pair1.py.
__constant__ Row kPair1[21] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},  {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},  {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},  {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu}, {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu}, {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u}, {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
};

// One projection of a layer's routed experts: every expert's `trellis_pm` bytes back to back, read as
// u32 words; `off[e]` is expert e's first word and `nhw[e]` its rate.
struct Bank {
  const uint32_t* words;
  const int64_t* off;
  const int* nhw;
  const half* suh;  // [E, in]
  const half* svh;  // [E, out]
};

// Where weight 2t+1's window sits inside a tile of `wc` words (sushi unpackTile, one lap up): the word
// of its first bit, the word of its last bit, and the right shift of that 64-bit pair.
__device__ __forceinline__ void tap(int n, int t, int& hi, int& lo, int& sh) {
  const int total = 16 * n, wc = n >> 1;
  const int bit2 = (((2 * t + 2) * n) >> 4) + total;
  const int lo_u = (bit2 - 1) >> 5;
  hi = ((bit2 - 16) >> 5) % wc;
  lo = lo_u % wc;
  sh = (lo_u + 1) * 32 - bit2;
}

// Both weights of a pair from its codeword, as the fp16 half sums WITHOUT the x4096 (folded out).
__device__ __forceinline__ float2 decode_pair(uint32_t cw, const Row& r) {
  const uint32_t p = cw * r.mult;
  const uint32_t a = p & r.mask0;
  const uint32_t b = __funnelshift_l(p, p, r.rot) & r.mask1;
  const uint32_t lo = __byte_perm(a, b, 0x5410);  // a.lo | b.lo << 16
  const uint32_t hi = __byte_perm(a, b, 0x7632);  // a.hi | b.hi << 16
  const half2 s = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
  return __half22float2(s);
}

// Word i of the current step, held one per lane in w0 (words 0..31) and w1 (32..63). `wide` is
// warp-uniform, so every lane takes the same shuffles.
__device__ __forceinline__ uint32_t fetch(uint32_t w0, uint32_t w1, int i, bool wide) {
  const uint32_t a = __shfl_sync(FULL, w0, i & 31);
  if (!wide) return a;
  const uint32_t b = __shfl_sync(FULL, w1, i & 31);
  return i < 32 ? a : b;
}

// Lane l's four windows in a tile, from two words. Pair t = 4l + j's window ends at stream bit
// l*n/2 + c_j (+ 16n, one lap up) with c_j = ((j+1)*n) >> 3: the lane's part is the same for all four, so they
// lie in the 16 + n/2 - c_0 bits from the first one's start, <= 32 for n <= 42 (the pack's rates are 24, 26, 32
// and 40). R = the top 32 bits of (word a0 : word a1) << o then holds all four, window j = (R >> rs[j]) & 0xFFFF.
// Per tile that is 2 shuffles and a funnel shift instead of tap()'s 8 shuffles (16 and 8 selects at n > 32).
// An earlier try (docs/stq-sm70.md) cut windows out of 2-3 words with per-lane selects and lost; here the
// lane-dependent part is all in a0/a1/o, computed once, and the per-pair work is a shift and a mask as before.
constexpr int FAST_MAX_N = 42;
struct Taps {
  int a0, a1, o, rs[4];
};
__device__ __forceinline__ Taps lane_taps(int n, int lane) {
  Taps tp;
  const int wc = n >> 1, c0 = n >> 3;
  const int s = lane * wc + 16 * n + c0 - 16;  // the first window's first stream bit
  tp.a0 = (s >> 5) % wc;
  tp.a1 = (tp.a0 + 1) % wc;
  tp.o = s & 31;
  #pragma unroll
  for (int j = 0; j < 4; ++j) tp.rs[j] = 32 - ((((j + 1) * n) >> 3) - c0 + 16);
  return tp;
}

// A lane's decoder for one expert. step(st, lane, use) loads step st's two tiles and hands each of the lane's 8
// pairs to use(m, w): m = tile * 4 + j, w the pair's two half sums without the x4096, in the tensor-core fragment
// order (j = 0, 2: rows r0, r0+1; j = 1, 3: rows r0+8, r0+9; j = 0, 1: column l/4; j = 2, 3: column l/4 + 8).
// Every kernel runs its loop once per decoder type under a warp-uniform branch on n (one expert per warp), so
// only one decoder's registers are live at a time.
struct FastDec {  // n <= FAST_MAX_N
  Taps tp;
  int wc;
  Row r;
  __device__ __forceinline__ FastDec(int n, int lane, const Row& row) : tp(lane_taps(n, lane)), wc(n >> 1), r(row) {}
  template <typename F>
  __device__ __forceinline__ void step(const uint32_t* __restrict__ st, int lane, F&& use) const {
    // tile h's wc words one per lane in wv[h]: a tile never needs the other register (no select at n = 40)
    const uint32_t wv[2] = {lane < wc ? __ldg(st + lane) : 0u, lane < wc ? __ldg(st + wc + lane) : 0u};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t A = __shfl_sync(FULL, wv[h], tp.a0), B = __shfl_sync(FULL, wv[h], tp.a1);
      const uint32_t R = __funnelshift_l(B, A, tp.o);
      #pragma unroll
      for (int j = 0; j < 4; ++j) use(h * 4 + j, decode_pair((R >> tp.rs[j]) & 0xFFFFu, r));
    }
  }
};
struct TapDec {  // any rate: two shuffles per pair (four and two selects when n > 32)
  int hi[8], lo[8], sh[8];
  int n;
  bool wide;
  Row r;
  __device__ __forceinline__ TapDec(int n_, int lane, const Row& row) : n(n_), wide(n_ > 32), r(row) {
    const int wc = n >> 1;
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        tap(n, 4 * lane + j, hi[h * 4 + j], lo[h * 4 + j], sh[h * 4 + j]);
        hi[h * 4 + j] += h * wc;
        lo[h * 4 + j] += h * wc;
      }
  }
  template <typename F>
  __device__ __forceinline__ void step(const uint32_t* __restrict__ st, int lane, F&& use) const {
    const uint32_t w0 = lane < n ? __ldg(st + lane) : 0u;
    const uint32_t w1 = (wide && lane + 32 < n) ? __ldg(st + 32 + lane) : 0u;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const uint32_t whi = fetch(w0, w1, hi[m], wide), wlo = fetch(w0, w1, lo[m], wide);
      use(m, decode_pair(__funnelshift_r(wlo, whi, sh[m]) & 0xFFFFu, r));
    }
  }
};

// Runs body(decoder) with the decoder for rate n.
template <typename B>
__device__ __forceinline__ void with_decoder(int n, int lane, B&& body) {
  const Row r = kPair1[(n - 24) >> 1];
  if (n <= FAST_MAX_N) body(FastDec(n, lane, r));
  else body(TapDec(n, lane, r));
}

// In-place natural-order Walsh-Hadamard over the block's 128 threads, scaled 1/sqrt(128).
__device__ __forceinline__ float fwht128(float v, float* s) {
  // Stages h = 1..16 pair lanes of one warp: shuffles. Stages 32 and 64 mix the four warps: every thread reads the
  // four values at its lane and does both stages itself -- the same additions in the same order as the stage loop
  // this replaces (14 __syncthreads, one smem round trip per stage), so the result is bit-identical; 2 here.
  const int i = threadIdx.x;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const float o = __shfl_xor_sync(FULL, v, h);
    v = (i & h) ? (o - v) : (v + o);
  }
  __syncthreads();  // a previous call's readers are done with s
  s[i] = v;
  __syncthreads();
  const int l = i & 31, w = i >> 5;
  const float a0 = s[l], a1 = s[l + 32], a2 = s[l + 64], a3 = s[l + 96];
  const float x = (w & 1) ? a0 - a1 : a0 + a1;  // stage 32
  const float y = (w & 1) ? a2 - a3 : a2 + a3;
  v = (w & 2) ? x - y : x + y;                  // stage 64
  return v * HAD_SCALE;
}

// ------------------------------------------------------------------------------------------ kernels
// xt[proj, p, k] = fp16(H(fp16(x[p / rdiv, k]) * suh_proj[slot, k])). Grid (K/128, P, nproj).
__global__ void __launch_bounds__(HAD) stq_rotate_in(
    const half* __restrict__ x, int ldx, int rdiv, const int* __restrict__ slots, int P,
    const half* __restrict__ suh0, const half* __restrict__ suh1, int K, half* __restrict__ xt) {
  __shared__ float s[HAD];
  const int p = blockIdx.y, proj = blockIdx.z, slot = slots[p];
  if (slot < 0) return;
  const int k = blockIdx.x * HAD + threadIdx.x;
  const half* suh = proj ? suh1 : suh0;
  const float v = __half2float(x[(size_t)(p / rdiv) * ldx + k]) * __half2float(suh[(size_t)slot * K + k]);
  const float r = fwht128(v, s);
  xt[((size_t)proj * P + p) * K + k] = __float2half(r);
}

// part[proj, s, p, n] = 4096 * sum over this split's K of xt[proj, p, k] * W_inner[k, n].
// Grid (ceil((N/32) / WARPS), P, nproj * S).
__global__ void __launch_bounds__(WARPS * 32) stq_gemv(
    const half* __restrict__ xt, const int* __restrict__ slots, int P, Bank b0, Bank b1, int K, int N, int S,
    float* __restrict__ part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int Q = N >> 5, IT = K >> 4;
  const int q = blockIdx.x * WARPS + warp, p = blockIdx.y;
  const int proj = blockIdx.z / S, s = blockIdx.z % S;
  const int slot = slots[p];
  if (q >= Q || slot < 0) return;
  const Bank& b = proj ? b1 : b0;
  const int n = b.nhw[slot];

  // What bounds this loop, measured with Nsight Compute on a V100-PCIE (layer 0 of the pack, T=1, S=8):
  // INSTRUCTIONS. 52.5 M executed, IPC 2.9 of 4, memory at 32 % of peak, 37.5 % occupancy (registers).
  // Three changes were tried against the TapDec version on the same slots, and each made it slower:
  //   * 4-6 shuffles per step instead of 16 (each lane cutting its windows out of 2-3 adjacent words):
  //     the per-lane selects cost more than the shuffles saved (call 0.33 -> 0.44 ms);
  //   * loading step it+1 while step it decodes: 243 -> 284 us of GEMV (more registers, no latency to hide);
  //   * capping registers for 6/8/10 blocks per SM: 291 / 304 / 320 us.
  // The way down is fewer instructions per weight, not more warps (see docs/stq-sm70.md). FastDec is that.
  const int it0 = (IT * s) / S, it1 = (IT * (s + 1)) / S;
  const uint32_t* base = b.words + b.off[slot] + (size_t)q * IT * n;
  const half* x = xt + ((size_t)proj * P + p) * K + (lane & 3) * 2;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  with_decoder(n, lane, [&](const auto& dec) {
    for (int it = it0; it < it1; ++it) {
      const float2 fa = __half22float2(__ldg(reinterpret_cast<const half2*>(x + it * 16)));
      const float2 fb = __half22float2(__ldg(reinterpret_cast<const half2*>(x + it * 16 + 8)));
      dec.step(base + (size_t)it * n, lane, [&](int m, float2 w) {
        const float2 xv = (m & 1) ? fb : fa;  // pairs 0,2: rows r0, r0+1; pairs 1,3: rows r0+8, r0+9
        float& a = acc[(m >> 2) * 2 + ((m >> 1) & 1)];  // tile m/4, column l/4 (pairs 0,1) or l/4+8 (2,3)
        a = fmaf(w.x, xv.x, fmaf(w.y, xv.y, a));
      });
    }
  });
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc[i] += __shfl_xor_sync(FULL, acc[i], 1);
    acc[i] += __shfl_xor_sync(FULL, acc[i], 2);
  }
  if ((lane & 3) == 0) {
    const int c0 = lane >> 2;
    float* out = part + (((size_t)proj * S + s) * P + p) * N + q * 32;
    out[c0] = acc[0] * PAIR_SCALE;
    out[c0 + 8] = acc[1] * PAIR_SCALE;
    out[16 + c0] = acc[2] * PAIR_SCALE;
    out[24 + c0] = acc[3] * PAIR_SCALE;
  }
}

// Prefill: the same GEMV, but one warp serves up to TT pairs of ONE expert (a work item: the expert's slot and
// a run of `rows`, the pair indices routed to it), so the expert is decoded once for all of them instead of
// once per pair. Whole K per warp (no split: a prefill chunk has hundreds of items to fill the card).
// The caller buckets the items by size and launches each bucket with its own TT (1, 2, 4, 8, 16), so a warp
// never does multiply-adds for rows it does not have: with 256-token chunks an expert gets ~4 pairs on average,
// and a fixed TT = 8 spent about half its FMAs on padding (measured: 34.5 ms a layer at T=256).
// part[proj, p, n] for every listed pair p, the layout stq_mid / stq_finish read with S = 1.
// Grid (ceil(Q/WARPS), n_items, nproj).
template <int TT>
__global__ void __launch_bounds__(WARPS * 32) stq_gemv_rows(
    const half* __restrict__ xt, int P, const int* __restrict__ item_slot, const int* __restrict__ item_start,
    const int* __restrict__ item_n, const int* __restrict__ rows, Bank b0, Bank b1, int K, int N,
    float* __restrict__ part, int item0) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int Q = N >> 5, IT = K >> 4;
  const int q = blockIdx.x * WARPS + warp, item = item0 + blockIdx.y, proj = blockIdx.z;
  if (q >= Q) return;
  const int slot = item_slot[item], r0 = item_start[item], cnt = item_n[item];
  const Bank& b = proj ? b1 : b0;
  const int n = b.nhw[slot];

  const uint32_t* base = b.words + b.off[slot] + (size_t)q * IT * n;
  const half* x[TT];
  int pr[TT];
  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    pr[t] = rows[r0 + (t < cnt ? t : 0)];
    x[t] = xt + ((size_t)proj * P + pr[t]) * K + (lane & 3) * 2;
  }
  float acc[4][TT];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
  with_decoder(n, lane, [&](const auto& dec) {
    for (int it = 0; it < IT; ++it) {
      float2 fa[TT], fb[TT];
      #pragma unroll
      for (int t = 0; t < TT; ++t) {
        fa[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x[t] + it * 16)));
        fb[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x[t] + it * 16 + 8)));
      }
      dec.step(base + (size_t)it * n, lane, [&](int m, float2 w) {
        float* a = acc[(m >> 2) * 2 + ((m >> 1) & 1)];
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
          const float2 xv = (m & 1) ? fb[t] : fa[t];
          a[t] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, a[t]));
        }
      });
    }
  });
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      acc[i][t] += __shfl_xor_sync(FULL, acc[i][t], 1);
      acc[i][t] += __shfl_xor_sync(FULL, acc[i][t], 2);
    }
  if ((lane & 3) == 0) {
    const int c0 = lane >> 2;
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      if (t >= cnt) break;
      float* out = part + ((size_t)proj * P + pr[t]) * N + q * 32;
      out[c0] = acc[0][t] * PAIR_SCALE;
      out[c0 + 8] = acc[1][t] * PAIR_SCALE;
      out[16 + c0] = acc[2][t] * PAIR_SCALE;
      out[24 + c0] = acc[3][t] * PAIR_SCALE;
    }
  }
}

// Prefill on the tensor cores. One CTA (4 warps) owns 64 output columns of ONE work item -- an expert and up
// to MMA_ROWS of its pairs -- over the whole K. Per step of 32 K rows the four warps decode the step's 8 tiles
// (two tile rows x two tile pairs, one unit each, with the GEMV's own tap/placement code) into shared memory as
// fp16 true weights (half sum x 4096: O(1), never subnormal), the item's rows of xt are staged beside them, and
// each warp multiplies its 16 columns for every 16-row block with Volta WMMA (fp16 in, fp32 accumulate). So an
// expert is decoded once per item whatever its row count, and the multiply-adds leave the FMA units.
// part[proj, p, n] for every listed pair p, as stq_gemv_rows. Grid (N/64, n_items, nproj), 128 threads.
// MMA_RB 8 (128 rows) needed 168 registers a thread: 18.75 % occupancy (Nsight, T=256); 4 row blocks halve the
// accumulators, and items past 64 rows simply split.
constexpr int MMA_COLS = 64, MMA_KC = 32, MMA_RB = 4, MMA_ROWS = MMA_RB * 16;
constexpr int WS_LD = MMA_COLS + 8, XS_LD = MMA_KC + 8;  // halves; WMMA wants a multiple of 8

__global__ void __launch_bounds__(128) stq_mma_rows(
    const half* __restrict__ xt, int P, const int* __restrict__ item_slot, const int* __restrict__ item_start,
    const int* __restrict__ item_n, const int* __restrict__ rows, Bank b0, Bank b1, int K, int N,
    float* __restrict__ part, int item0) {
  using namespace nvcuda;
  __shared__ __align__(32) half Ws[MMA_KC][WS_LD];
  __shared__ __align__(32) half Xs[MMA_ROWS][XS_LD];
  __shared__ __align__(32) float Cs[4][256];
  __shared__ int prow[MMA_ROWS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cb = blockIdx.x, item = item0 + blockIdx.y, proj = blockIdx.z;
  const int IT = K >> 4;
  const int slot = item_slot[item], r0 = item_start[item], cnt = item_n[item];
  const int nrb = (cnt + 15) >> 4;
  const Bank& b = proj ? b1 : b0;
  const int n = b.nhw[slot];

  // this warp's decode unit: tile row tr of the step, tile pair cb*2 + (warp & 1)
  const int tr = warp >> 1, q = cb * 2 + (warp & 1);
  const uint32_t* base = b.words + b.off[slot] + (size_t)q * IT * n;
  const int rr0 = (lane & 3) * 2, cc0 = (warp & 1) * 32 + (lane >> 2);

  for (int i = tid; i < MMA_ROWS; i += 128) prow[i] = i < cnt ? rows[r0 + i] : -1;
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MMA_RB];
  #pragma unroll
  for (int i = 0; i < MMA_RB; ++i) wmma::fill_fragment(acc[i], 0.f);

  const half2 zero2 = __float2half2_rn(0.f);
  // n is the block's item's, so the decoder branch is block-uniform and the __syncthreads inside are safe
  with_decoder(n, lane, [&](const auto& dec) {
    for (int k0 = 0; k0 < K; k0 += MMA_KC) {
      // decode tile row (k0/16 + tr) of tile pair q into Ws[tr*16 .. +16][(warp&1)*32 .. +32]
      dec.step(base + (size_t)((k0 >> 4) + tr) * n, lane, [&](int m, float2 w) {
        const int row = tr * 16 + rr0 + ((m & 1) ? 8 : 0);          // pairs 1,3: rows +8
        const int col = cc0 + (m >> 2) * 16 + (((m >> 1) & 1) ? 8 : 0);  // tile m/4; pairs 2,3: cols +8
        Ws[row][col] = __float2half(w.x * PAIR_SCALE);
        Ws[row + 1][col] = __float2half(w.y * PAIR_SCALE);
      });
      // the item's rows of xt for this K step, zero rows past cnt
      for (int i = tid; i < nrb * 16 * (MMA_KC / 2); i += 128) {
        const int rw = i / (MMA_KC / 2), c2 = i % (MMA_KC / 2);
        const int p = prow[rw];
        reinterpret_cast<half2*>(&Xs[rw][0])[c2] =
            p >= 0 ? __ldg(reinterpret_cast<const half2*>(xt + ((size_t)proj * P + p) * K + k0) + c2) : zero2;
      }
      __syncthreads();
      #pragma unroll
      for (int kk = 0; kk < MMA_KC; kk += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::load_matrix_sync(bf, &Ws[kk][warp * 16], WS_LD);
        #pragma unroll
        for (int rb = 0; rb < MMA_RB; ++rb) {
          if (rb < nrb) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &Xs[rb * 16][kk], XS_LD);
            wmma::mma_sync(acc[rb], af, bf, acc[rb]);
          }
        }
      }
      __syncthreads();
    }
  });
  #pragma unroll
  for (int rb = 0; rb < MMA_RB; ++rb) {
    if (rb < nrb) {
      wmma::store_matrix_sync(Cs[warp], acc[rb], 16, wmma::mem_row_major);
      __syncwarp();
      for (int e = lane; e < 256; e += 32) {
        const int row = rb * 16 + (e >> 4);
        if (row < cnt) part[((size_t)proj * P + prow[row]) * N + cb * MMA_COLS + warp * 16 + (e & 15)] = Cs[warp][e];
      }
      __syncwarp();
    }
  }
}

// Verify-sized calls (a DSpark block: T <= VT tokens, at most VMAX pairs): group the pairs by expert ON THE
// DEVICE, so the call needs no host sync and captures in a CUDA graph like the per-pair path. One thread per pair.
// An expert's pairs (in pair order) are cut into items of at most `per` pairs: pair p with rank j among its
// expert's pairs belongs to item piece j / per, whose first pair is the item's leader. Items are numbered in
// leader order and item i serves rows[i * per .. i * per + item_n[i]); blist / bcount list them by size (1..per
// pairs) for stq_gemv_class. Negative slots (pairs this arena does not hold) join no item.
// A block's 42 pairs land on ~23 experts on generated text (tools/verify_probe.py, 2026-12-03: 22.6-24.1 for
// code, prose and reasoning), mostly one or two pairs an expert; that overlap is all the grouping can save.
constexpr int VT = 8, VMAX = 64;
__global__ void __launch_bounds__(VMAX) stq_group_pairs(const int* __restrict__ slots, int P, int per,
                                                       int* __restrict__ item_slot, int* __restrict__ item_start,
                                                       int* __restrict__ item_n, int* __restrict__ rows,
                                                       int* __restrict__ blist, int* __restrict__ bcount) {
  __shared__ int s[VMAX], rank[VMAX], lead[VMAX], lb[VMAX];
  const int p = threadIdx.x;
  s[p] = p < P ? slots[p] : -1;
  __syncthreads();
  int j = 0, c = 0;  // this pair's rank among its expert's pairs, and the expert's pair count
  if (s[p] >= 0)
    for (int q = 0; q < P; ++q) {
      const int same = s[q] == s[p];
      if (q < p) j += same;
      c += same;
    }
  rank[p] = j;
  lead[p] = s[p] >= 0 && j % per == 0;
  if (p < P) {
    item_n[p] = 0;
    item_start[p] = p * per;
  }
  __syncthreads();  // ranks, leaders and the zeroed counts are visible to the whole block
  int ld = -1, it = 0;
  if (s[p] >= 0) {
    ld = p;  // this pair's item leader: the pair of its expert with rank per * (j / per)
    for (int q = 0; q < p; ++q)
      if (s[q] == s[p] && rank[q] == per * (j / per)) { ld = q; break; }
    for (int q = 0; q < ld; ++q) it += lead[q];
    rows[it * per + j % per] = p;
    if (ld == p) {
      item_slot[it] = s[p];
      item_n[it] = min(per, c - j);
    }
  }
  // the items by size, for one launch per size: blist[(n - 1) * P + k] is the k-th item of n pairs
  lb[p] = ld == p ? min(per, c - j) - 1 : -1;
  __syncthreads();
  if (ld == p) {
    int k = 0;
    for (int q = 0; q < p; ++q) k += lb[q] == lb[p];
    blist[lb[p] * P + k] = it;
  }
  if (p < per) {
    int k = 0;
    for (int q = 0; q < VMAX; ++q) k += lb[q] == p;
    bcount[p] = k;
  }
}

// The verify GEMV for one item of exactly TT pairs: stq_gemv_rows' loop, with no padding rows and a K split (S
// slices, written in the [proj, s, p, n] layout stq_mid / stq_finish sum).
template <int TT, typename D>
__device__ __forceinline__ void verify_body(const half* __restrict__ xt, int P, int proj, int s, int S,
                                            const int* __restrict__ prow, const uint32_t* __restrict__ base,
                                            int n, const D& dec, int K, int N, int q, float* __restrict__ part) {
  const int lane = threadIdx.x & 31, IT = K >> 4;
  const half* x[TT];
  int pr[TT];
  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    pr[t] = prow[t];
    x[t] = xt + ((size_t)proj * P + pr[t]) * K + (lane & 3) * 2;
  }
  float acc[4][TT];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
  const int it0 = (IT * s) / S, it1 = (IT * (s + 1)) / S;
  for (int it = it0; it < it1; ++it) {
    float2 fa[TT], fb[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      fa[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x[t] + it * 16)));
      fb[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x[t] + it * 16 + 8)));
    }
    dec.step(base + (size_t)it * n, lane, [&](int m, float2 w) {
      float* a = acc[(m >> 2) * 2 + ((m >> 1) & 1)];
      #pragma unroll
      for (int t = 0; t < TT; ++t) {
        const float2 xv = (m & 1) ? fb[t] : fa[t];
        a[t] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, a[t]));
      }
    });
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      acc[i][t] += __shfl_xor_sync(FULL, acc[i][t], 1);
      acc[i][t] += __shfl_xor_sync(FULL, acc[i][t], 2);
    }
  if ((lane & 3) == 0) {
    const int c0 = lane >> 2;
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      float* out = part + (((size_t)proj * S + s) * P + pr[t]) * N + q * 32;
      out[c0] = acc[0][t] * PAIR_SCALE;
      out[c0 + 8] = acc[1][t] * PAIR_SCALE;
      out[16 + c0] = acc[2][t] * PAIR_SCALE;
      out[24 + c0] = acc[3][t] * PAIR_SCALE;
    }
  }
}

// One size class of items (exactly TT pairs each), from stq_group_pairs' blist / bcount: block row y serves the
// y-th item of that size. Measured on real layer 0, a 7-token block of ~23 experts in a CUDA graph (the per-pair
// GEMV: 1.52 ms), the shapes tried before this one:
//   * one TT = 8 for every item: 163 registers a thread (3 blocks an SM), 2.4 ms;
//   * one launch per size class (TT 1, 2, 4, 8) on one stream: 0.40 + 0.37 + 0.32 + 0.13 ms one after another --
//     a class of a few items cannot fill the card and each warp runs a long dependent loop;
//   * one launch, each block switching to the body of its item's size: 1.46 ms (all blocks at the largest body's
//     registers).
// So the four classes run as four launches on four streams and overlap: 1.22 ms.
template <int TT>
__global__ void __launch_bounds__(WARPS * 32) stq_gemv_class(
    const half* __restrict__ xt, int P, const int* __restrict__ item_slot, const int* __restrict__ item_start,
    const int* __restrict__ rows, const int* __restrict__ blist, const int* __restrict__ bcount, Bank b0, Bank b1,
    int K, int N, float* __restrict__ part, int S) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int Q = N >> 5, IT = K >> 4;
  const int q = blockIdx.x * WARPS + warp, proj = blockIdx.z / S, s = blockIdx.z % S;
  if (q >= Q || (int)blockIdx.y >= *bcount) return;
  const int item = blist[blockIdx.y], slot = item_slot[item];
  const Bank& b = proj ? b1 : b0;
  const int n = b.nhw[slot];
  const uint32_t* base = b.words + b.off[slot] + (size_t)q * IT * n;
  with_decoder(n, lane, [&](const auto& dec) {
    verify_body<TT>(xt, P, proj, s, S, rows + item_start[item], base, n, dec, K, N, q, part);
  });
}

// g, u = fp16(svh * H(sum_s part)); h = fp16(silu(min(g, L)) * clamp(u, -L, L));
// xd[p] = fp16(H(h * suh_down)). Grid (I/128, P).
// The routing weight is NOT applied here (unlike fp4_moe_sm70_cuda.cu's h): xd = H(h * suh) already sits
// near 0.02-0.05 rms on real layer-0 experts (suh ~0.02), and a further x(1/6) pushes more of it into
// fp16's subnormal range. The down projection is linear, so stq_finish applies the weight instead.
__global__ void __launch_bounds__(HAD) stq_mid(
    const float* __restrict__ part, int S, const int* __restrict__ slots, int P,
    const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, int I,
    float limit, half* __restrict__ xd) {
  __shared__ float s[HAD];
  const int p = blockIdx.y, slot = slots[p];
  if (slot < 0) return;
  const int c = blockIdx.x * HAD + threadIdx.x;
  float g = 0.f, u = 0.f;
  for (int i = 0; i < S; ++i) {
    g += part[((size_t)i * P + p) * I + c];
    u += part[(((size_t)S + i) * P + p) * I + c];
  }
  g = __half2float(__float2half(fwht128(g, s) * __half2float(svh_g[(size_t)slot * I + c])));
  u = __half2float(__float2half(fwht128(u, s) * __half2float(svh_u[(size_t)slot * I + c])));
  if (limit > 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  const float h = __half2float(__float2half(g / (1.f + __expf(-g)) * u));
  const float v = h * __half2float(suh_d[(size_t)slot * I + c]);
  xd[(size_t)p * I + c] = __float2half(fwht128(v, s));
}

// parts[(p % topk) * ntok + p / topk, c] = wgt[p] * svh * H(sum_s part), fp32 (wgt null: 1). Grid (D/128, P).
__global__ void __launch_bounds__(HAD) stq_finish(
    const float* __restrict__ part, int S, const int* __restrict__ slots, const float* __restrict__ wgt, int P,
    int topk, int ntok, const half* __restrict__ svh_d, int D, float* __restrict__ parts) {
  __shared__ float s[HAD];
  const int p = blockIdx.y, slot = slots[p];
  const int c = blockIdx.x * HAD + threadIdx.x;
  float* out = parts + ((size_t)(p % topk) * ntok + p / topk) * D + c;
  if (slot < 0) {
    *out = 0.f;
    return;
  }
  float y = 0.f;
  for (int i = 0; i < S; ++i) y += part[((size_t)i * P + p) * D + c];
  *out = fwht128(y, s) * __half2float(svh_d[(size_t)slot * D + c]) * (wgt ? wgt[p] : 1.f);
}

// Debug/test: decode whole tiles to row-major fp16 [tiles, 256] through the GEMV's own decoder (FastDec or
// TapDec, as the GEMV picks it for n), two tiles a block as a GEMV step, so the check covers the window
// positions and the fragment placement the GEMV relies on.
__global__ void stq_decode_tiles(const uint32_t* __restrict__ words, int n, half* __restrict__ out) {
  const int lane = threadIdx.x;
  const int r0 = (lane & 3) * 2, c0 = lane >> 2;
  half* o = out + (size_t)blockIdx.x * 512;
  with_decoder(n, lane, [&](const auto& dec) {
    dec.step(words + (size_t)blockIdx.x * n, lane, [&](int m, float2 w) {
      const int row = r0 + ((m & 1) ? 8 : 0), col = c0 + ((m & 2) ? 8 : 0);
      half* ot = o + (m >> 2) * 256;
      ot[row * 16 + col] = __float2half(w.x * PAIR_SCALE);
      ot[(row + 1) * 16 + col] = __float2half(w.y * PAIR_SCALE);
    });
  });
}

// Debug/test: every codeword's pair at rate n, packed (w0 bits | w1 bits << 16), as stq_pair1.decode_all_codewords.
__global__ void stq_decode_codewords(int n, uint32_t* __restrict__ out) {
  const uint32_t cw = blockIdx.x * blockDim.x + threadIdx.x;
  if (cw >= 65536u) return;
  const float2 w = decode_pair(cw, kPair1[(n - 24) >> 1]);
  const half a = __float2half(w.x * PAIR_SCALE), b = __float2half(w.y * PAIR_SCALE);
  out[cw] = (uint32_t)__half_as_ushort(a) | ((uint32_t)__half_as_ushort(b) << 16);
}

Bank bank(const torch::Tensor& words, const torch::Tensor& off, const torch::Tensor& nhw, const torch::Tensor& suh,
          const torch::Tensor& svh) {
  TORCH_CHECK(words.scalar_type() == torch::kUInt16 || words.scalar_type() == torch::kInt16, "words must be 16-bit");
  TORCH_CHECK(off.scalar_type() == torch::kInt64 && nhw.scalar_type() == torch::kInt32, "off int64, nhw int32");
  TORCH_CHECK(suh.scalar_type() == torch::kHalf && svh.scalar_type() == torch::kHalf, "suh/svh must be fp16");
  return Bank{reinterpret_cast<const uint32_t*>(words.data_ptr()), off.data_ptr<int64_t>(), nhw.data_ptr<int>(),
              reinterpret_cast<const half*>(suh.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(svh.data_ptr<at::Half>())};
}

const half* hp(const torch::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr<at::Half>()); }
half* hpm(torch::Tensor& t) { return reinterpret_cast<half*>(t.data_ptr<at::Half>()); }

}  // namespace

// The routed experts of one layer on fp16 x [ntok, D]: parts [topk * ntok, D] fp32, row (k * ntok + t)
// = expert slots[t, k]'s output times wgt[t, k]. `xt` [2, P, D], `xd` [P, I] fp16 and `part`
// [2 * S * P * max(I, D)] fp32 are caller-owned scratch (so a CUDA graph can capture the call).
void moe_decode_stq(torch::Tensor x, torch::Tensor slots, torch::Tensor wgt,
                    torch::Tensor gw, torch::Tensor goff, torch::Tensor gn, torch::Tensor gsuh, torch::Tensor gsvh,
                    torch::Tensor uw, torch::Tensor uoff, torch::Tensor un, torch::Tensor usuh, torch::Tensor usvh,
                    torch::Tensor dw, torch::Tensor doff, torch::Tensor dn, torch::Tensor dsuh, torch::Tensor dsvh,
                    torch::Tensor xt, torch::Tensor xd, torch::Tensor part, torch::Tensor parts,
                    int64_t topk, double limit, int64_t S) {
  const int P = slots.numel(), ntok = x.size(0), D = x.size(1), I = gsvh.size(1);
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous(), "x must be contiguous fp16");
  TORCH_CHECK(slots.scalar_type() == torch::kInt32 && wgt.scalar_type() == torch::kFloat, "slots int32, wgt fp32");
  TORCH_CHECK(D % 128 == 0 && I % 128 == 0, "dims must be multiples of 128");
  TORCH_CHECK(part.numel() >= 2 * S * P * std::max(I, D), "part scratch too small");
  const Bank g = bank(gw, goff, gn, gsuh, gsvh), u = bank(uw, uoff, un, usuh, usvh), d = bank(dw, doff, dn, dsuh, dsvh);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int* sl = slots.data_ptr<int>();
  float* pt = part.data_ptr<float>();
  stq_rotate_in<<<dim3(D / HAD, P, 2), HAD, 0, stream>>>(hp(x), D, (int)topk, sl, P, g.suh, u.suh, D, hpm(xt));
  stq_gemv<<<dim3((I / 32 + WARPS - 1) / WARPS, P, 2 * S), WARPS * 32, 0, stream>>>(hp(xt), sl, P, g, u, D, I, S, pt);
  stq_mid<<<dim3(I / HAD, P), HAD, 0, stream>>>(pt, S, sl, P, g.svh, u.svh, d.suh, I, (float)limit, hpm(xd));
  stq_gemv<<<dim3((D / 32 + WARPS - 1) / WARPS, P, S), WARPS * 32, 0, stream>>>(hp(xd), sl, P, d, d, I, D, S, pt);
  stq_finish<<<dim3(D / HAD, P), HAD, 0, stream>>>(pt, S, sl, wgt.data_ptr<float>(), P, (int)topk, ntok, d.svh, D,
                                                   parts.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The largest FMA item (stq_gemv_rows<16>); items above it go to the tensor cores.
constexpr int ROWS_PER_ITEM = 16;

// Launch stq_gemv_rows over items [bounds[i], bounds[i+1]) with TT = 1, 2, 4, 8, 16 for i = 0..4, and the
// tensor-core kernel over items [bounds[5], bounds[6]) (the experts with more than 16 pairs).
static void launch_rows(const std::vector<int64_t>& bounds, const half* x, int P, const int* is, const int* i0,
                        const int* in, const int* rw, const Bank& b0, const Bank& b1, int K, int N, int nproj,
                        float* pt, cudaStream_t stream) {
  const int nm = (int)(bounds[6] - bounds[5]);
  if (nm > 0)
    stq_mma_rows<<<dim3(N / MMA_COLS, nm, nproj), 128, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt,
                                                                     (int)bounds[5]);
  for (int i = 0; i < 5; ++i) {
    const int a = (int)bounds[i], n = (int)bounds[i + 1] - a;
    if (n <= 0) continue;
    const dim3 grid((N / 32 + WARPS - 1) / WARPS, n, nproj);
    switch (i) {
      case 0: stq_gemv_rows<1><<<grid, WARPS * 32, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt, a); break;
      case 1: stq_gemv_rows<2><<<grid, WARPS * 32, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt, a); break;
      case 2: stq_gemv_rows<4><<<grid, WARPS * 32, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt, a); break;
      case 3: stq_gemv_rows<8><<<grid, WARPS * 32, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt, a); break;
      default: stq_gemv_rows<16><<<grid, WARPS * 32, 0, stream>>>(x, P, is, i0, in, rw, b0, b1, K, N, pt, a); break;
    }
  }
}

// Prefill-sized moe_decode_stq: the pairs are grouped by expert into work items (item_slot / item_start /
// item_n over `rows`, built by the caller from the routing), so each expert is decoded once per item instead
// of once per pair. Items are sorted into seven ranges `bounds` delimits: five FMA buckets (stq_gemv_rows, TT
// 1/2/4/8/16) and the tensor-core kernel for items of 17..MMA_ROWS pairs. With real text the routing is
// concentrated: on a 2k-token document most of the FMA time went to experts with 16+ pairs, where the
// multiply-adds, not the decode, dominate (docs/stq-sm70.md).
// Same outputs and the same `parts` contract. `part` [2 * P * max(I, D)] fp32 scratch.
void moe_prefill_stq(torch::Tensor x, torch::Tensor slots, torch::Tensor wgt,
                     torch::Tensor item_slot, torch::Tensor item_start, torch::Tensor item_n, torch::Tensor rows,
                     std::vector<int64_t> bounds,
                     torch::Tensor gw, torch::Tensor goff, torch::Tensor gn, torch::Tensor gsuh, torch::Tensor gsvh,
                     torch::Tensor uw, torch::Tensor uoff, torch::Tensor un, torch::Tensor usuh, torch::Tensor usvh,
                     torch::Tensor dw, torch::Tensor doff, torch::Tensor dn, torch::Tensor dsuh, torch::Tensor dsvh,
                     torch::Tensor xt, torch::Tensor xd, torch::Tensor part, torch::Tensor parts,
                     int64_t topk, double limit) {
  const int P = slots.numel(), ntok = x.size(0), D = x.size(1), I = gsvh.size(1), NI = item_slot.numel();
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous(), "x must be contiguous fp16");
  TORCH_CHECK(part.numel() >= 2 * (int64_t)P * std::max(I, D), "part scratch too small");
  TORCH_CHECK(bounds.size() == 7 && bounds[6] == NI, "bounds: 7 item offsets (TT 1, 2, 4, 8, 16, tensor cores)");
  const Bank g = bank(gw, goff, gn, gsuh, gsvh), u = bank(uw, uoff, un, usuh, usvh), d = bank(dw, doff, dn, dsuh, dsvh);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int* sl = slots.data_ptr<int>();
  float* pt = part.data_ptr<float>();
  const int *is = item_slot.data_ptr<int>(), *i0 = item_start.data_ptr<int>(), *in = item_n.data_ptr<int>();
  const int* rw = rows.data_ptr<int>();
  stq_rotate_in<<<dim3(D / HAD, P, 2), HAD, 0, stream>>>(hp(x), D, (int)topk, sl, P, g.suh, u.suh, D, hpm(xt));
  TORCH_CHECK(I % MMA_COLS == 0 && D % MMA_COLS == 0 && D % MMA_KC == 0 && I % MMA_KC == 0, "mma shapes");
  if (NI > 0) launch_rows(bounds, hp(xt), P, is, i0, in, rw, g, u, D, I, 2, pt, stream);
  stq_mid<<<dim3(I / HAD, P), HAD, 0, stream>>>(pt, 1, sl, P, g.svh, u.svh, d.suh, I, (float)limit, hpm(xd));
  if (NI > 0) launch_rows(bounds, hp(xd), P, is, i0, in, rw, d, d, I, D, 1, pt, stream);
  stq_finish<<<dim3(D / HAD, P), HAD, 0, stream>>>(pt, 1, sl, wgt.data_ptr<float>(), P, (int)topk, ntok, d.svh, D,
                                                   parts.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Verify-sized moe_decode_stq (a DSpark block of T <= VT tokens): stq_group_pairs groups the pairs by expert on
// the device into items of at most `per` (<= 4) pairs, then stq_gemv_class decodes each item's expert once for its
// pairs, one launch per item size on side streams (forked from and joined back into the caller's stream, so a
// CUDA graph captures them as parallel branches). Same outputs and `parts` contract as moe_decode_stq; no host
// sync. Each class's grid has room for the most items of its size there can be; the empty rows return at once.
// `part` [2 * S * P * max(I, D)] fp32, the item arrays (3 x int32 [P], rows [P * per]) and the size classes
// (blist [per * P], bcount [per]) are caller-owned scratch.
void moe_verify_stq(torch::Tensor x, torch::Tensor slots, torch::Tensor wgt,
                    torch::Tensor gw, torch::Tensor goff, torch::Tensor gn, torch::Tensor gsuh, torch::Tensor gsvh,
                    torch::Tensor uw, torch::Tensor uoff, torch::Tensor un, torch::Tensor usuh, torch::Tensor usvh,
                    torch::Tensor dw, torch::Tensor doff, torch::Tensor dn, torch::Tensor dsuh, torch::Tensor dsvh,
                    torch::Tensor xt, torch::Tensor xd, torch::Tensor part, torch::Tensor parts,
                    torch::Tensor item_slot, torch::Tensor item_start, torch::Tensor item_n, torch::Tensor rows,
                    torch::Tensor blist, torch::Tensor bcount, int64_t topk, double limit, int64_t S, int64_t per) {
  const int P = slots.numel(), ntok = x.size(0), D = x.size(1), I = gsvh.size(1);
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous(), "x must be contiguous fp16");
  TORCH_CHECK(ntok <= VT && P <= VMAX, "verify calls: at most ", VT, " tokens and ", VMAX, " pairs");
  TORCH_CHECK(per >= 1 && per <= 4, "items of 1 to 4 pairs");
  TORCH_CHECK(part.numel() >= 2 * S * (int64_t)P * std::max(I, D), "part scratch too small");
  TORCH_CHECK(item_slot.numel() >= P && item_start.numel() >= P && item_n.numel() >= P && rows.numel() >= P * per,
              "item scratch too small");
  TORCH_CHECK(blist.numel() >= per * P && bcount.numel() >= per, "size-class scratch too small");
  const Bank g = bank(gw, goff, gn, gsuh, gsvh), u = bank(uw, uoff, un, usuh, usvh), d = bank(dw, doff, dn, dsuh, dsvh);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int* sl = slots.data_ptr<int>();
  float* pt = part.data_ptr<float>();
  int *is = item_slot.data_ptr<int>(), *i0 = item_start.data_ptr<int>(), *in = item_n.data_ptr<int>();
  int* rw = rows.data_ptr<int>();
  const int s = (int)S;
  int *bl = blist.data_ptr<int>(), *bc = bcount.data_ptr<int>();
  stq_group_pairs<<<1, VMAX, 0, stream>>>(sl, P, (int)per, is, i0, in, rw, bl, bc);
  stq_rotate_in<<<dim3(D / HAD, P, 2), HAD, 0, stream>>>(hp(x), D, (int)topk, sl, P, g.suh, u.suh, D, hpm(xt));
  // side streams and fork/join events, one set per device, made once (a CUDA graph captures the fork and join)
  static std::vector<at::cuda::CUDAStream> side[16];
  static cudaEvent_t ev[16][5];
  const int dev = x.get_device();
  if (side[dev].empty()) {
    for (int i = 0; i < 4; ++i) side[dev].push_back(at::cuda::getStreamFromPool(true, dev));
    for (int i = 0; i < 5; ++i) cudaEventCreateWithFlags(&ev[dev][i], cudaEventDisableTiming);
  }
  auto gemv = [&](const half* xx, const Bank& b0, const Bank& b1, int K, int N, int nproj) {
    const int gx = (N / 32 + WARPS - 1) / WARPS;
    cudaEventRecord(ev[dev][4], stream);
    for (int c = 0; c < per; ++c) {
      cudaStream_t st = side[dev][c].stream();
      cudaStreamWaitEvent(st, ev[dev][4], 0);
      const dim3 grid(gx, std::max(1, P / (c + 1)), nproj * s);  // at most P / (c + 1) items of c + 1 pairs
      const int *l = bl + c * P, *k = bc + c;
      switch (c) {
        case 0: stq_gemv_class<1><<<grid, WARPS * 32, 0, st>>>(xx, P, is, i0, rw, l, k, b0, b1, K, N, pt, s); break;
        case 1: stq_gemv_class<2><<<grid, WARPS * 32, 0, st>>>(xx, P, is, i0, rw, l, k, b0, b1, K, N, pt, s); break;
        case 2: stq_gemv_class<3><<<grid, WARPS * 32, 0, st>>>(xx, P, is, i0, rw, l, k, b0, b1, K, N, pt, s); break;
        default: stq_gemv_class<4><<<grid, WARPS * 32, 0, st>>>(xx, P, is, i0, rw, l, k, b0, b1, K, N, pt, s); break;
      }
      cudaEventRecord(ev[dev][c], st);
      cudaStreamWaitEvent(stream, ev[dev][c], 0);
    }
  };
  gemv(hp(xt), g, u, D, I, 2);
  stq_mid<<<dim3(I / HAD, P), HAD, 0, stream>>>(pt, s, sl, P, g.svh, u.svh, d.suh, I, (float)limit, hpm(xd));
  gemv(hp(xd), d, d, I, D, 1);
  stq_finish<<<dim3(D / HAD, P), HAD, 0, stream>>>(pt, s, sl, wgt.data_ptr<float>(), P, (int)topk, ntok, d.svh, D,
                                                   parts.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One projection on rows x [R, in] for pairs (slots [P], row p / rdiv): out [P, out] fp32 =
// svh * H(H(x * suh) @ W). For tests and for the dense trunk later.
void project_stq(torch::Tensor x, int64_t rdiv, torch::Tensor slots, torch::Tensor w, torch::Tensor off,
                 torch::Tensor nhw, torch::Tensor suh, torch::Tensor svh, torch::Tensor xt, torch::Tensor part,
                 torch::Tensor out, int64_t S) {
  const int P = slots.numel(), K = x.size(1), N = svh.size(1);
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous(), "x must be contiguous fp16");
  TORCH_CHECK(part.numel() >= S * P * N, "part scratch too small");
  const Bank b = bank(w, off, nhw, suh, svh);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int* sl = slots.data_ptr<int>();
  float* pt = part.data_ptr<float>();
  stq_rotate_in<<<dim3(K / HAD, P, 1), HAD, 0, stream>>>(hp(x), K, (int)rdiv, sl, P, b.suh, b.suh, K, hpm(xt));
  stq_gemv<<<dim3((N / 32 + WARPS - 1) / WARPS, P, S), WARPS * 32, 0, stream>>>(hp(xt), sl, P, b, b, K, N, S, pt);
  stq_finish<<<dim3(N / HAD, P), HAD, 0, stream>>>(pt, S, sl, nullptr, P, 1, P, b.svh, N, out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_tiles(torch::Tensor words, int64_t n, torch::Tensor out) {
  TORCH_CHECK(n >= 24 && n <= 64 && n % 2 == 0, "PAIR1 rates are even n in 24..64");
  const int tiles = words.numel() / n;
  TORCH_CHECK(tiles % 2 == 0, "decode_tiles works in GEMV steps of two tiles");
  stq_decode_tiles<<<tiles / 2, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(words.data_ptr()), (int)n, hpm(out));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_codewords(int64_t n, torch::Tensor out) {
  TORCH_CHECK(n >= 24 && n <= 64 && n % 2 == 0, "PAIR1 rates are even n in 24..64");
  stq_decode_codewords<<<256, 256, 0, at::cuda::getCurrentCUDAStream()>>>((int)n,
                                                                           reinterpret_cast<uint32_t*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_decode_stq", &moe_decode_stq);
  m.def("moe_prefill_stq", &moe_prefill_stq);
  m.def("moe_verify_stq", &moe_verify_stq);
  m.def("project_stq", &project_stq);
  m.def("decode_tiles", &decode_tiles);
  m.def("decode_codewords", &decode_codewords);
}
