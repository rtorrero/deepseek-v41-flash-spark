// fp4_moe_sm70_cuda.cu -- decode-sized grouped MoE for SM70: FP4 E2M1 + UE8M0 GEMV, no tensor cores.
//
// At decode an expert sees one to a few (token, k) pairs, so the work is a GEMV and the only thing
// that matters is streaming the expert's bytes once at HBM2 speed. Each lane loads 16 B = 32 FP4
// values = exactly one UE8M0 group, decodes through a 16-entry table and accumulates in fp32; the
// scale goes on the group partial, as in `_chunk_dot`, so no fold guard is needed.
//
// Grid: (row block, pair). The block of a pair whose slot already appeared at a lower index exits;
// the first one serves every pair on that slot, TW pairs per pass, so an expert is read once per
// launch whatever the multiplicity. Activations live in shared memory as fp16, token-interleaved
// per 32-wide K group with a pad that keeps the 32 lanes (one group each) on distinct banks.
//
// A negative slot means "not resident here": the pair contributes nothing on this side and its
// `parts` rows are zero, so a caller can add the CPU tier's rows afterwards.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int WARPS = 8;
constexpr int MAX_PAIRS = 256;

__constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

template <int TW> struct XPad { static constexpr int halves = TW > 2 ? TW : 2; };
template <int TW> constexpr int group_stride() { return 32 * TW + XPad<TW>::halves; }

template <int TW> __device__ __forceinline__ void load_x(const half* p, float* out);
template <> __device__ __forceinline__ void load_x<1>(const half* p, float* out) { out[0] = __half2float(*p); }
template <> __device__ __forceinline__ void load_x<2>(const half* p, float* out) {
  float2 f = __half22float2(*reinterpret_cast<const half2*>(p));
  out[0] = f.x; out[1] = f.y;
}
template <> __device__ __forceinline__ void load_x<4>(const half* p, float* out) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  float2 a = __half22float2(*reinterpret_cast<half2*>(&v.x)), b = __half22float2(*reinterpret_cast<half2*>(&v.y));
  out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}
template <> __device__ __forceinline__ void load_x<8>(const half* p, float* out) {
  uint4 v = *reinterpret_cast<const uint4*>(p);
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __half22float2(*reinterpret_cast<half2*>(&w[i]));
    out[2 * i] = f.x; out[2 * i + 1] = f.y;
  }
}

// Thread 0 decides whether this block serves blockIdx.y's slot and lists the pairs on it.
__device__ int collect_pairs(const int* slots, int P, int* lst, int* slot_out) {
  __shared__ int n_shared, slot_shared;
  if (threadIdx.x == 0) {
    const int p = blockIdx.y, s = slots[p];
    int n = 0;
    bool first = s >= 0;
    for (int q = 0; q < p && first; ++q) first = slots[q] != s;
    if (first)
      for (int q = p; q < P; ++q)
        if (slots[q] == s) lst[n++] = q;
    n_shared = n;
    slot_shared = s;
  }
  __syncthreads();
  *slot_out = slot_shared;
  return n_shared;
}

// xs[g * GS + (k % 32) * TW + t] = X[rows[t], k] for the chunk's pairs, zero for unused lanes.
template <int TW>
__device__ void stage_x(half* xs, const half* X, int ldx, int K, const int* rows, int n) {
  constexpr int GS = group_stride<TW>();
  for (int i = threadIdx.x; i < TW * K; i += blockDim.x) {
    const int t = i / K, k = i % K;
    xs[(k >> 5) * GS + (k & 31) * TW + t] = t < n ? X[(size_t)rows[t] * ldx + k] : __float2half(0.f);
  }
}

// One warp, one weight row, TW activation columns: acc[t] = sum_k W[k] * x[t, k].
template <int TW>
__device__ __forceinline__ void row_dot(const uint4* __restrict__ w, const uint8_t* __restrict__ s,
                                        const half* xs, const float* lut, int G, int lane, float* acc) {
  constexpr int GS = group_stride<TW>();
  #pragma unroll
  for (int t = 0; t < TW; ++t) acc[t] = 0.f;
  for (int g = lane; g < G; g += 32) {
    const uint4 q = __ldg(w + g);
    const float sc = __uint_as_float(((uint32_t)__ldg(s + g)) << 23);
    const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
    const half* xg = xs + g * GS;
    float part[TW];
    #pragma unroll
    for (int t = 0; t < TW; ++t) part[t] = 0.f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float wv = lut[(w4[b] >> (4 * j)) & 0xF];
        float xv[TW];
        load_x<TW>(xg + (b * 8 + j) * TW, xv);
        #pragma unroll
        for (int t = 0; t < TW; ++t) part[t] = fmaf(wv, xv[t], part[t]);
      }
    }
    #pragma unroll
    for (int t = 0; t < TW; ++t) acc[t] = fmaf(part[t], sc, acc[t]);
  }
  #pragma unroll
  for (int t = 0; t < TW; ++t)
    for (int o = 16; o; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffff, acc[t], o);
}

// h[p, n] = silu(min(gate, L)) * clamp(up, -L, L) * wgt[p], gate/up from w1/w3, x row = p / topk.
template <int TW>
__global__ void __launch_bounds__(WARPS * 32) moe_up(
    const half* __restrict__ x, int ldx, const int* __restrict__ slots, const float* __restrict__ wgt,
    int P, int topk, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, half* __restrict__ h,
    int N, int K, float limit) {
  extern __shared__ __align__(16) half xs[];
  __shared__ int lst[MAX_PAIRS];
  __shared__ int rows[TW];
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1[threadIdx.x];
  int slot;
  const int n_pairs = collect_pairs(slots, P, lst, &slot);
  if (n_pairs == 0) return;
  const int G = K / 32, lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + (threadIdx.x >> 5);
  const size_t wrow = ((size_t)slot * N + n) * G;
  for (int c = 0; c < n_pairs; c += TW) {
    const int cnt = min(TW, n_pairs - c);
    if (threadIdx.x < TW) rows[threadIdx.x] = threadIdx.x < cnt ? lst[c + threadIdx.x] / topk : 0;
    __syncthreads();
    stage_x<TW>(xs, x, ldx, K, rows, cnt);
    __syncthreads();
    if (n < N) {
      float g[TW], u[TW];
      row_dot<TW>(reinterpret_cast<const uint4*>(w1) + wrow, s1 + wrow, xs, lut, G, lane, g);
      row_dot<TW>(reinterpret_cast<const uint4*>(w3) + wrow, s3 + wrow, xs, lut, G, lane, u);
      if (lane < cnt) {
        float gv = g[0], uv = u[0];
        #pragma unroll
        for (int t = 1; t < TW; ++t) if (lane == t) { gv = g[t]; uv = u[t]; }
        if (limit > 0.f) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
        const int p = lst[c + lane];
        h[(size_t)p * N + n] = __float2half(gv / (1.f + __expf(-gv)) * uv * wgt[p]);
      }
    }
    __syncthreads();
  }
}

// parts[(p % topk) * ntok + p / topk, n] = sum_k w2[n, k] * h[p, k], fp32.
template <int TW>
__global__ void __launch_bounds__(WARPS * 32) moe_down(
    const half* __restrict__ h, const int* __restrict__ slots, int P, int topk, int ntok,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, float* __restrict__ parts, int N, int K) {
  extern __shared__ __align__(16) half xs[];
  __shared__ int lst[MAX_PAIRS];
  __shared__ int rows[TW];
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1[threadIdx.x];
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (slots[blockIdx.y] < 0) {
    const int p = blockIdx.y;
    if (n < N && lane == 0) parts[((size_t)(p % topk) * ntok + p / topk) * N + n] = 0.f;
    return;
  }
  int slot;
  const int n_pairs = collect_pairs(slots, P, lst, &slot);
  if (n_pairs == 0) return;
  const int G = K / 32;
  const size_t wrow = ((size_t)slot * N + n) * G;
  for (int c = 0; c < n_pairs; c += TW) {
    const int cnt = min(TW, n_pairs - c);
    if (threadIdx.x < TW) rows[threadIdx.x] = threadIdx.x < cnt ? lst[c + threadIdx.x] : 0;
    __syncthreads();
    stage_x<TW>(xs, h, K, K, rows, cnt);
    __syncthreads();
    if (n < N) {
      float y[TW];
      row_dot<TW>(reinterpret_cast<const uint4*>(w2) + wrow, s2 + wrow, xs, lut, G, lane, y);
      if (lane < cnt) {
        float yv = y[0];
        #pragma unroll
        for (int t = 1; t < TW; ++t) if (lane == t) yv = y[t];
        const int p = lst[c + lane];
        parts[((size_t)(p % topk) * ntok + p / topk) * N + n] = yv;
      }
    }
    __syncthreads();
  }
}

template <int TW>
void launch(const torch::Tensor& x, const torch::Tensor& slots, const torch::Tensor& wgt,
            const torch::Tensor& w1, const torch::Tensor& s1, const torch::Tensor& w3, const torch::Tensor& s3,
            const torch::Tensor& w2, const torch::Tensor& s2, torch::Tensor& h, torch::Tensor& parts,
            int topk, float limit) {
  const int P = slots.numel(), ntok = x.size(0);
  const int N1 = w1.size(1), K1 = x.size(1), N2 = w2.size(1), K2 = h.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  const size_t sh1 = (size_t)(K1 / 32) * group_stride<TW>() * sizeof(half);
  const size_t sh2 = (size_t)(K2 / 32) * group_stride<TW>() * sizeof(half);
  cudaFuncSetAttribute(moe_up<TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh1);
  cudaFuncSetAttribute(moe_down<TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh2);
  const int* sl = slots.data_ptr<int>();
  moe_up<TW><<<dim3((N1 + WARPS - 1) / WARPS, P), WARPS * 32, sh1, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()), x.stride(0), sl, wgt.data_ptr<float>(), P, topk,
      w1.data_ptr<uint8_t>(), s1.data_ptr<uint8_t>(), w3.data_ptr<uint8_t>(), s3.data_ptr<uint8_t>(),
      reinterpret_cast<half*>(h.data_ptr<at::Half>()), N1, K1, limit);
  moe_down<TW><<<dim3((N2 + WARPS - 1) / WARPS, P), WARPS * 32, sh2, stream>>>(
      reinterpret_cast<const half*>(h.data_ptr<at::Half>()), sl, P, topk, ntok,
      w2.data_ptr<uint8_t>(), s2.data_ptr<uint8_t>(), parts.data_ptr<float>(), N2, K2);
}

}  // namespace

void moe_decode(torch::Tensor x, torch::Tensor slots, torch::Tensor wgt,
                torch::Tensor w1, torch::Tensor s1, torch::Tensor w3, torch::Tensor s3,
                torch::Tensor w2, torch::Tensor s2, torch::Tensor h, torch::Tensor parts,
                int64_t topk, double limit, int64_t tw) {
  TORCH_CHECK(slots.numel() <= MAX_PAIRS, "at most ", MAX_PAIRS, " pairs per call");
  TORCH_CHECK(x.size(1) % 32 == 0 && h.size(1) % 32 == 0, "K must be a multiple of 32");
  switch (tw) {
    case 1: launch<1>(x, slots, wgt, w1, s1, w3, s3, w2, s2, h, parts, topk, limit); break;
    case 2: launch<2>(x, slots, wgt, w1, s1, w3, s3, w2, s2, h, parts, topk, limit); break;
    case 4: launch<4>(x, slots, wgt, w1, s1, w3, s3, w2, s2, h, parts, topk, limit); break;
    case 8: launch<8>(x, slots, wgt, w1, s1, w3, s3, w2, s2, h, parts, topk, limit); break;
    default: TORCH_CHECK(false, "tw must be 1, 2, 4 or 8");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_decode", &moe_decode); }
