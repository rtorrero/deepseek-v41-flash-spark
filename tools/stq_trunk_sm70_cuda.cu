// stq_trunk_sm70_cuda.cu -- the STQ-1.75bpw pack's TRUNK linears (SPEC1 trellis banks) on SM70 (V100).
//
// tools/stq_spec1.py is the format and the reference. The trunk is every dense linear of a layer -- wq_a,
// wq_b, wkv, wo_a (8 groups), wo_b and the shared expert's w1/w2/w3 -- at n = 64 (K4), and the head at
// n = 96 (K6). Unlike the routed experts, every token of a call goes through the same weights, so each
// weight is decoded ONCE per call and applied to all T rows (T <= 8: decode, or a DSpark verify block).
//
// Same skeleton as stq_moe_sm70_cuda.cu: rotate in (xt = fp16(H(fp16(x) * suh))), a GEMV where one warp owns
// one output tile pair over a slice of K, and a finish (svh * H(sum of the slices)). What SPEC1 changes:
//
//  * each weight has its own codeword; a lane cuts the even and the odd one of a pair out of ONE funnel, as
//    sushi's unpackTile does (high word = the one holding the even window's first bit), masked to the
//    pack's window (15 bits);
//  * the decode is one (mult, mask) row per rate from the spec1-w15 table, the two weights' half sums done
//    together in one fp16x2 add;
//  * banks are in PACK order [IT, OT, n]: a step's two tiles are still n contiguous words, but consecutive
//    steps are OT * n/2 words apart. Each tile's n/2 words sit one per lane (two registers per tile when
//    n > 64), so a window costs one shuffle per word at n <= 64.
//
// A grouped bank (wo_a) is [G, IT, OT, n] with suh [G, K] and svh [G, N]: group g reads x columns
// [g*K, (g+1)*K) and writes y columns [g*N, (g+1)*N).

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int WARPS = 4;
constexpr int HAD = 128;
constexpr float HAD_SCALE = 0.08838834764831845f;
constexpr float SCALE = 4096.f;
constexpr unsigned FULL = 0xffffffffu;
constexpr int MAX_T = 8;

struct Row {
  uint32_t mult, mask;
};

// sushi spec1-w15 (digest 37f72431), n = 16, 18 ... 128. Must match tools/stq_spec1.py.
__constant__ Row kSpec1W15[57] = {
    {0x84d1cf89u, 0x8fe08947u}, {0x84c1cf49u, 0x8fe48a47u}, {0x84d1cfe9u, 0x8fe08a47u}, {0x84d1cfc9u, 0x8ff08b67u},
    {0x84c1cf49u, 0x8fe08b47u}, {0x84c1cf99u, 0x8fa08b66u}, {0x862c1d37u, 0x8ff28c50u}, {0x84641fb7u, 0x8fa08c40u},
    {0x846c1fa7u, 0x8fe08c80u}, {0x844c1fd7u, 0x8ffe8c98u}, {0x846c1fa7u, 0x8ffe8d10u}, {0x845c1f77u, 0x8ffa8e10u},
    {0x843c1fa7u, 0x8ffe8e40u}, {0x843c1fa7u, 0x8ffe8e40u}, {0x842c1fc7u, 0x8fff8f00u}, {0x843c1fb7u, 0x8ffe8f10u},
    {0x84181fb5u, 0x8fe08f80u}, {0x84081f75u, 0x8ffa8f72u}, {0x84081f75u, 0x8fd68fd0u}, {0x84241f27u, 0x8ffc8fc0u},
    {0x84081f73u, 0x8fe08f80u}, {0x84081f75u, 0x8fbe8ff0u}, {0x3fed4cefu, 0x8fe08fe0u}, {0x3fed4cefu, 0x8fc18ff2u},
    {0x3fed4cefu, 0x8ff08ff0u}, {0x3fed4cefu, 0x8fe28ff0u}, {0x3fed4cefu, 0x8fe08fe0u}, {0x80081b7bu, 0x8ff08fc8u},
    {0x80081b7bu, 0x8ff48fc0u}, {0x400036cbu, 0x8f448fffu}, {0x400036cbu, 0x8fe48fffu}, {0x400036cbu, 0x8f448ff9u},
    {0x8000387bu, 0x8fe08ff7u}, {0x8000387bu, 0x8fc08feeu}, {0x80003779u, 0x8fe88ffeu}, {0x80003779u, 0x8fc88ffcu},
    {0x80003779u, 0x8fca8ffcu}, {0x80003779u, 0x8fcc8ffeu}, {0x80003879u, 0x8ffc8fefu}, {0x50003851u, 0x8ff98fffu},
    {0xd0003751u, 0x8ff98fffu}, {0x50003851u, 0x8ff98ff6u}, {0xd0003931u, 0x8ff98fffu}, {0xd0003931u, 0x8ff98ffau},
    {0xd0003931u, 0x8ff48ffau}, {0x300031b1u, 0x8ffb8ffcu}, {0x300031b1u, 0x8ffa8ffeu}, {0x300031b1u, 0x8ffb8ffcu},
    {0xc00031f1u, 0x8ffe8ffau}, {0x400031f1u, 0x8ffe8ffeu}, {0x400031f1u, 0x8ffe8ffeu}, {0x40003931u, 0x8ffc8ffcu},
    {0x40003931u, 0x8ffc8ffcu}, {0x40003931u, 0x8ff88ffeu}, {0x40003931u, 0x8ff88ffcu}, {0x80003811u, 0x8ffc8ffcu},
    {0x80003811u, 0x8ffc8ffcu},
};

// sushi unpackTile for pair t of a tile of wc = n/2 words: the word of the even window's first bit, the word of
// the odd window's last bit, the funnel's right shift, and the even window's offset inside the funnel.
__device__ __forceinline__ void tap(int n, int t, int& hi, int& lo, int& sh, int& fresh) {
  const int total = 16 * n, wc = n >> 1;
  const int e0 = ((2 * t + 1) * n) >> 4, e1 = ((2 * t + 2) * n) >> 4;
  const int bit2 = e1 + total;
  const int lo_u = (bit2 - 1) >> 5;
  hi = ((e0 + total - 16) >> 5) % wc;
  lo = lo_u % wc;
  sh = (lo_u + 1) * 32 - bit2;
  fresh = e1 - e0;
}

// Both weights of a pair from their two codewords, without the x4096 (folded out).
__device__ __forceinline__ float2 decode2(uint32_t ce, uint32_t co, const Row& r) {
  const uint32_t a = (ce * r.mult) & r.mask, b = (co * r.mult) & r.mask;
  const uint32_t lo = __byte_perm(a, b, 0x5410), hi = __byte_perm(a, b, 0x7632);
  const half2 s = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
  return __half22float2(s);
}

// Word i of a tile whose words sit one per lane in ra (0..31) and rb (32..63); `two` is warp-uniform.
__device__ __forceinline__ uint32_t fetch(uint32_t ra, uint32_t rb, int i, bool two) {
  const uint32_t a = __shfl_sync(FULL, ra, i & 31);
  if (!two) return a;
  const uint32_t b = __shfl_sync(FULL, rb, i & 31);
  return i < 32 ? a : b;
}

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

// xt[g, t, k] = fp16(H(fp16(x[t, g*K + k]) * suh[g, k])). Grid (K/128, T, G).
__global__ void __launch_bounds__(HAD) trunk_rotate_in(const half* __restrict__ x, int ldx, const half* __restrict__ suh,
                                                        int K, int T, half* __restrict__ xt) {
  __shared__ float s[HAD];
  const int t = blockIdx.y, g = blockIdx.z, k = blockIdx.x * HAD + threadIdx.x;
  const float v = __half2float(x[(size_t)t * ldx + (size_t)g * K + k]) * __half2float(suh[(size_t)g * K + k]);
  xt[((size_t)g * T + t) * K + k] = __float2half(fwht128(v, s));
}

// part[s, g, t, n] = 4096 * sum over this split's K of xt[g, t, k] * W_inner[g][k, n]. Grid (ceil(Q/WARPS), G, S).
//
// NC = 64: every layer bank of the pack is n = 64 (only the head is 96), and at n = 64 tap() collapses to
// constants. A tile is 32 words, one per lane, and lane l's four pairs t = 4l + j need only word l (lo, and
// hi for j = 2, 3) and word l - 1 (hi for j = 0, 1), at shifts 24 - 8j, the odd window 4 bits on: one
// shuffle per tile instead of eight. NC = 0 is the generic path (the head, and any other rate).
template <int TT, int NC>
__global__ void __launch_bounds__(WARPS * 32) trunk_gemv(const half* __restrict__ xt, const uint32_t* __restrict__ words,
                                                         int n, uint32_t wmask, int K, int N, int T, int S,
                                                         float* __restrict__ part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int Q = N >> 5, IT = K >> 4, OT = N >> 4, wc = n >> 1;
  const int q = blockIdx.x * WARPS + warp, g = blockIdx.y, s = blockIdx.z;
  if (q >= Q) return;
  const Row r = kSpec1W15[(n - 16) >> 1];
  const bool two = wc > 32;

  int hi[4], lo[4], sh[4], fr[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) tap(n, 4 * lane + j, hi[j], lo[j], sh[j], fr[j]);

  const int it0 = (IT * s) / S, it1 = (IT * (s + 1)) / S;
  const size_t bank = (size_t)g * IT * OT * wc;          // words per group bank
  const uint32_t* base = words + bank + (size_t)(2 * q) * wc;
  const size_t step = (size_t)OT * wc;
  const half* x = xt + (size_t)g * T * K + (lane & 3) * 2;
  float acc[4][TT];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;

  for (int it = it0; it < it1; ++it) {
    const uint32_t* st = base + (size_t)it * step;
    uint32_t ra[2], rb[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      ra[h] = lane < wc ? __ldg(st + h * wc + lane) : 0u;
      rb[h] = (two && lane + 32 < wc) ? __ldg(st + h * wc + 32 + lane) : 0u;
    }
    float2 fa[TT], fb[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      if (t < T) {
        fa[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x + (size_t)t * K + it * 16)));
        fb[t] = __half22float2(__ldg(reinterpret_cast<const half2*>(x + (size_t)t * K + it * 16 + 8)));
      } else {
        fa[t] = fb[t] = make_float2(0.f, 0.f);
      }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t prev = 0u;
      if constexpr (NC == 64) prev = __shfl_sync(FULL, ra[h], (lane + 31) & 31);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t f, fo;
        if constexpr (NC == 64) {
          f = __funnelshift_r(ra[h], j < 2 ? prev : ra[h], 24 - 8 * j);
          fo = f >> 4;
        } else {
          const uint32_t whi = fetch(ra[h], rb[h], hi[j], two), wlo = fetch(ra[h], rb[h], lo[j], two);
          f = __funnelshift_r(wlo, whi, sh[j]);
          fo = f >> fr[j];
        }
        const float2 w = decode2(fo & wmask, f & wmask, r);
        float* a = acc[h * 2 + (j >> 1)];
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
          const float2 xv = (j & 1) ? fb[t] : fa[t];
          a[t] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, a[t]));
        }
      }
    }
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
      if (t >= T) break;
      float* out = part + (((size_t)s * gridDim.y + g) * T + t) * N + q * 32;
      out[c0] = acc[0][t] * SCALE;
      out[c0 + 8] = acc[1][t] * SCALE;
      out[16 + c0] = acc[2][t] * SCALE;
      out[24 + c0] = acc[3][t] * SCALE;
    }
  }
}

// y[t, g*N + c] = svh[g, c] * H(sum_s part[s, g, t, :])[c]; fp16 or fp32 out. Grid (N/128, T, G).
template <typename OutT>
__global__ void __launch_bounds__(HAD) trunk_finish(const float* __restrict__ part, int S, int G, int T, int N,
                                                     const half* __restrict__ svh, OutT* __restrict__ y, int ldy) {
  __shared__ float s[HAD];
  const int t = blockIdx.y, g = blockIdx.z, c = blockIdx.x * HAD + threadIdx.x;
  float v = 0.f;
  #pragma unroll 8  // S is up to 64 (StqLinear.splits): keep the loads in flight; the adds stay in order
  for (int i = 0; i < S; ++i) v += part[(((size_t)i * G + g) * T + t) * N + c];
  const float r = fwht128(v, s) * __half2float(svh[(size_t)g * N + c]);
  if constexpr (std::is_same<OutT, float>::value) y[(size_t)t * ldy + (size_t)g * N + c] = r;
  else y[(size_t)t * ldy + (size_t)g * N + c] = __float2half(r);
}

// Prefill: the bank's inner weights as a dense row-major fp16 [G, K, N] -- the true weights, half sum x 4096,
// O(1), so the tensor cores never see the subnormal half sums -- for one cuBLAS GEMM over all the chunk's rows
// instead of the GEMV once per 8 rows. One warp per tile, the tile's own tap/placement code. Grid G*IT*OT tiles.
__global__ void trunk_dequant(const uint32_t* __restrict__ words, int n, uint32_t wmask, int IT, int OT,
                              half* __restrict__ out) {
  const int lane = threadIdx.x, wc = n >> 1;
  const int tile = blockIdx.x;                     // (g * IT + tk) * OT + tn, the pack order
  const int tn = tile % OT, tk = (tile / OT) % IT, g = tile / (OT * IT);
  const uint32_t* tw = words + (size_t)tile * wc;
  const uint32_t ra = lane < wc ? tw[lane] : 0u, rb = lane + 32 < wc ? tw[32 + lane] : 0u;
  const Row r = kSpec1W15[(n - 16) >> 1];
  const int r0 = (lane & 3) * 2, c0 = lane >> 2, N = OT * 16;
  half* o = out + ((size_t)g * IT * 16 + tk * 16) * N + tn * 16;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int hi, lo, sh, fr;
    tap(n, 4 * lane + j, hi, lo, sh, fr);
    const uint32_t f = __funnelshift_r(fetch(ra, rb, lo, wc > 32), fetch(ra, rb, hi, wc > 32), sh);
    const float2 w = decode2((f >> fr) & wmask, f & wmask, r);
    const int row = r0 + ((j & 1) ? 8 : 0), col = c0 + ((j & 2) ? 8 : 0);
    o[(size_t)row * N + col] = __float2half(w.x * SCALE);
    o[(size_t)(row + 1) * N + col] = __float2half(w.y * SCALE);
  }
}

__global__ void spec1_decode_tiles(const uint32_t* __restrict__ words, int n, uint32_t wmask, half* __restrict__ out) {
  const int lane = threadIdx.x, wc = n >> 1;
  const uint32_t* tw = words + (size_t)blockIdx.x * wc;
  const uint32_t ra = lane < wc ? tw[lane] : 0u, rb = lane + 32 < wc ? tw[32 + lane] : 0u;
  const Row r = kSpec1W15[(n - 16) >> 1];
  const int r0 = (lane & 3) * 2, c0 = lane >> 2;
  half* o = out + (size_t)blockIdx.x * 256;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int hi, lo, sh, fr;
    tap(n, 4 * lane + j, hi, lo, sh, fr);
    const uint32_t f = __funnelshift_r(fetch(ra, rb, lo, wc > 32), fetch(ra, rb, hi, wc > 32), sh);
    const float2 w = decode2((f >> fr) & wmask, f & wmask, r);
    const int row = r0 + ((j & 1) ? 8 : 0), col = c0 + ((j & 2) ? 8 : 0);
    o[row * 16 + col] = __float2half(w.x * SCALE);
    o[(row + 1) * 16 + col] = __float2half(w.y * SCALE);
  }
}

__global__ void spec1_decode_codewords(int n, half* __restrict__ out) {
  const uint32_t cw = blockIdx.x * blockDim.x + threadIdx.x;
  if (cw >= 32768u) return;
  out[cw] = __float2half(decode2(cw, cw, kSpec1W15[(n - 16) >> 1]).x * SCALE);
}

void check_rate(int64_t n) { TORCH_CHECK(n >= 16 && n <= 128 && n % 2 == 0, "spec1-w15 rates are even n in 16..128"); }

}  // namespace

// y [T, G*N] = the bank on x [T, G*K] (fp16). `trellis` [G, IT, OT, n] (or [IT, OT, n]) 16-bit; `part`
// [S * G * T * N] fp32 and `xt` [G, T, K] fp16 are caller-owned scratch. y is fp16 or fp32.
void linear_stq(torch::Tensor x, torch::Tensor trellis, torch::Tensor suh, torch::Tensor svh, int64_t window,
                torch::Tensor xt, torch::Tensor part, torch::Tensor y, int64_t S) {
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous() && x.dim() == 2, "x must be contiguous fp16 [T, G*K]");
  const int n = trellis.size(-1);
  check_rate(n);
  const int G = trellis.dim() == 4 ? trellis.size(0) : 1;
  const int K = trellis.size(-3) * 16, N = trellis.size(-2) * 16, T = x.size(0);
  TORCH_CHECK(T >= 1 && T <= MAX_T, "1..", MAX_T, " rows per call");
  TORCH_CHECK(x.size(1) == G * K && y.size(0) == T && y.size(1) == G * N, "shapes");
  TORCH_CHECK(K % HAD == 0 && N % HAD == 0, "dims must be multiples of 128");
  TORCH_CHECK(part.numel() >= S * G * T * N && xt.numel() >= G * T * K, "scratch too small");
  const uint32_t wmask = (1u << window) - 1u;
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  half* xtp = reinterpret_cast<half*>(xt.data_ptr<at::Half>());
  const half* su = reinterpret_cast<const half*>(suh.data_ptr<at::Half>());
  const half* sv = reinterpret_cast<const half*>(svh.data_ptr<at::Half>());
  const uint32_t* w = reinterpret_cast<const uint32_t*>(trellis.data_ptr());
  float* pt = part.data_ptr<float>();
  trunk_rotate_in<<<dim3(K / HAD, T, G), HAD, 0, stream>>>(xp, G * K, su, K, T, xtp);
  const dim3 grid((N / 32 + WARPS - 1) / WARPS, G, S);
#define TRUNK_GEMV(TT)                                                                         \
  (n == 64 ? trunk_gemv<TT, 64><<<grid, WARPS * 32, 0, stream>>>(xtp, w, n, wmask, K, N, T, S, pt) \
           : trunk_gemv<TT, 0><<<grid, WARPS * 32, 0, stream>>>(xtp, w, n, wmask, K, N, T, S, pt))
  if (T == 1) TRUNK_GEMV(1);
  else if (T == 2) TRUNK_GEMV(2);
  else if (T <= 4) TRUNK_GEMV(4);
  else TRUNK_GEMV(8);
#undef TRUNK_GEMV
  if (y.scalar_type() == torch::kFloat)
    trunk_finish<float><<<dim3(N / HAD, T, G), HAD, 0, stream>>>(pt, S, G, T, N, sv, y.data_ptr<float>(), G * N);
  else
    trunk_finish<half><<<dim3(N / HAD, T, G), HAD, 0, stream>>>(pt, S, G, T, N, sv,
                                                                reinterpret_cast<half*>(y.data_ptr<at::Half>()), G * N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The three pieces of the prefill path, for tools/stq_trunk_sm70.py to put a cuBLAS GEMM between:
// xt [G, T, K] = rotate(x [T, G*K]); wd [G, K, N] = the dense inner weights x 4096; y = finish(part [G, T, N]).
void rotate_stq(torch::Tensor x, torch::Tensor suh, torch::Tensor xt) {
  const int T = x.size(0), G = suh.size(0), K = suh.size(1);
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous() && x.size(1) == G * K, "x [T, G*K] fp16");
  trunk_rotate_in<<<dim3(K / HAD, T, G), HAD, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()), G * K,
      reinterpret_cast<const half*>(suh.data_ptr<at::Half>()), K, T, reinterpret_cast<half*>(xt.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dequant_stq(torch::Tensor trellis, int64_t window, torch::Tensor wd) {
  const int n = trellis.size(-1);
  check_rate(n);
  const int G = trellis.dim() == 4 ? trellis.size(0) : 1, IT = trellis.size(-3), OT = trellis.size(-2);
  TORCH_CHECK(wd.scalar_type() == torch::kHalf && wd.numel() == (int64_t)G * IT * 16 * OT * 16, "wd [G, K, N] fp16");
  trunk_dequant<<<G * IT * OT, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(trellis.data_ptr()), n, (1u << window) - 1u, IT, OT,
      reinterpret_cast<half*>(wd.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void finish_stq(torch::Tensor part, torch::Tensor svh, torch::Tensor y) {
  // part [G, T, N] fp32 (one split), y [T, G*N] fp16 or fp32
  const int G = part.size(0), T = part.size(1), N = part.size(2);
  TORCH_CHECK(part.scalar_type() == torch::kFloat && part.is_contiguous(), "part fp32 [G, T, N]");
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* sv = reinterpret_cast<const half*>(svh.data_ptr<at::Half>());
  if (y.scalar_type() == torch::kFloat)
    trunk_finish<float><<<dim3(N / HAD, T, G), HAD, 0, stream>>>(part.data_ptr<float>(), 1, G, T, N, sv,
                                                               y.data_ptr<float>(), G * N);
  else
    trunk_finish<half><<<dim3(N / HAD, T, G), HAD, 0, stream>>>(part.data_ptr<float>(), 1, G, T, N, sv,
                                                              reinterpret_cast<half*>(y.data_ptr<at::Half>()), G * N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_tiles(torch::Tensor words, int64_t n, int64_t window, torch::Tensor out) {
  check_rate(n);
  spec1_decode_tiles<<<words.numel() / n, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(words.data_ptr()), (int)n, (1u << window) - 1u,
      reinterpret_cast<half*>(out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_codewords(int64_t n, torch::Tensor out) {
  check_rate(n);
  spec1_decode_codewords<<<128, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (int)n, reinterpret_cast<half*>(out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear_stq", &linear_stq);
  m.def("rotate_stq", &rotate_stq);
  m.def("dequant_stq", &dequant_stq);
  m.def("finish_stq", &finish_stq);
  m.def("decode_tiles", &decode_tiles);
  m.def("decode_codewords", &decode_codewords);
}
