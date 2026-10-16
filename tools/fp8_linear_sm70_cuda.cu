// fp8_linear_sm70_cuda.cu -- decode-sized y = x @ W^T for the dense projections on SM70.
//
// W is the checkpoint's stored format: fp8 e4m3 [N, K] with one UE8M0 scale per 32x32 block.
// Volta has no fp8 anywhere, so the decode is bit arithmetic: an e4m3 byte b moved to
// ((b & 0x7F) << 7) | ((b & 0x80) << 8) is an fp16 whose value is exactly b's value / 256, normals
// and subnormals alike (the exponent biases differ by 8). The 256 goes into the block scale.
//
// One warp per output row, each lane 32 consecutive K (one scale block), TW tokens per pass so the
// weights are read once for up to 8 tokens. Rows are addressed in groups of R: row n reads
// x[t, n / R, :], which makes the grouped `wo_a` projection the same kernel with R = rank and a
// plain linear R = N.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int WARPS = 8;

// Two e4m3 bytes (lo, hi selected by `sel`) -> half2 holding value / 256.
__device__ __forceinline__ half2 e4m3x2_div256(uint32_t w, uint32_t sel) {
  const uint32_t u = __byte_perm(w, 0u, sel);  // each byte b lands as b << 8 in its 16-bit half
  const uint32_t r = ((u >> 1) & 0x3F803F80u) | (u & 0x80008000u);
  return *reinterpret_cast<const half2*>(&r);
}

template <int TW>
__global__ void __launch_bounds__(WARPS * 32) fp8_gemv(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int s_stride,
    const half* __restrict__ X, long sxt, long sxg, half* __restrict__ Y, long syt, long syg,
    int N, int K, int R, int T) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (n >= N) return;
  const int g = n / R, r = n % R, t0 = blockIdx.y * TW;
  const int KB = K / 32;
  const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)n * K);
  const uint8_t* srow = S + (size_t)(n / 32) * s_stride;
  const half* xbase = X + (size_t)g * sxg;
  float acc[TW];
  #pragma unroll
  for (int t = 0; t < TW; ++t) acc[t] = 0.f;
  for (int kb = lane; kb < KB; kb += 32) {
    const uint4 a = __ldg(wrow + 2 * kb), b = __ldg(wrow + 2 * kb + 1);
    const uint32_t w8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float2 wf[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      wf[2 * i] = __half22float2(e4m3x2_div256(w8[i], 0x1404));
      wf[2 * i + 1] = __half22float2(e4m3x2_div256(w8[i], 0x3424));
    }
    const float sc = __uint_as_float(((uint32_t)__ldg(srow + kb)) << 23) * 256.f;
    #pragma unroll
    for (int t = 0; t < TW; ++t) {
      if (t0 + t >= T) break;
      const uint4* xp = reinterpret_cast<const uint4*>(xbase + (size_t)(t0 + t) * sxt + kb * 32);
      float part = 0.f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xv = __ldg(xp + q);
        const uint32_t x4[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&x4[j]));
          const float2 ww = wf[q * 4 + j];
          part = fmaf(ww.x, xf.x, fmaf(ww.y, xf.y, part));
        }
      }
      acc[t] = fmaf(part, sc, acc[t]);
    }
  }
  #pragma unroll
  for (int t = 0; t < TW; ++t) {
    float v = acc[t];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0 && t0 + t < T) Y[(size_t)(t0 + t) * syt + (size_t)g * syg + r] = __float2half(v);
  }
}

}  // namespace

// x fp16, rows addressed as x[t * sxt + (n / R) * sxg + k]; y fp16 at y[t * syt + (n / R) * syg + n % R].
void fp8_linear(torch::Tensor x, int64_t sxt, int64_t sxg, torch::Tensor w, torch::Tensor s,
                torch::Tensor y, int64_t syt, int64_t syg, int64_t R, int64_t T) {
  const int N = w.size(0), K = w.size(1);
  TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32");
  TORCH_CHECK(R % WARPS == 0, "R must be a multiple of ", WARPS);
  const int TW = T >= 8 ? 8 : T >= 4 ? 4 : T >= 2 ? 2 : 1;
  dim3 grid((N + WARPS - 1) / WARPS, (T + TW - 1) / TW);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  auto yp = reinterpret_cast<half*>(y.data_ptr<at::Half>());
  const uint8_t* wp = w.data_ptr<uint8_t>();
  const uint8_t* sp = s.data_ptr<uint8_t>();
  const int ss = s.size(1);
#define L(TT) fp8_gemv<TT><<<grid, WARPS * 32, 0, stream>>>(wp, sp, ss, xp, sxt, sxg, yp, syt, syg, N, K, (int)R, (int)T)
  switch (TW) { case 1: L(1); break; case 2: L(2); break; case 4: L(4); break; default: L(8); }
#undef L
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fp8_linear", &fp8_linear); }
