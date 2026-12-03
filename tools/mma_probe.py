"""mma_probe.py -- Volta mma.m8n8k4 (row.col, f16 in, f32 accumulate): the fragment layout and subnormal inputs.

1. Layout: A[qp] = distinct ids, B = one-hot -> which (row, col) each of a thread's 8 accumulators is.
2. Subnormals: A = fp16 subnormals and normals mixed, B random fp16; D vs float64.
"""
import os

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <stdint.h>

// a: [32 lanes, 4] half (each thread's A fragment), b: [32, 4] half, d: [32, 8] float
__global__ void probe(const half* a, const half* b, float* d) {
  const int l = threadIdx.x;
  uint32_t A0, A1, B0, B1;
  A0 = *reinterpret_cast<const uint32_t*>(a + l * 4);
  A1 = *reinterpret_cast<const uint32_t*>(a + l * 4 + 2);
  B0 = *reinterpret_cast<const uint32_t*>(b + l * 4);
  B1 = *reinterpret_cast<const uint32_t*>(b + l * 4 + 2);
  float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1));
  for (int i = 0; i < 8; ++i) d[l * 8 + i] = c[i];
}

void run(torch::Tensor a, torch::Tensor b, torch::Tensor d) {
  probe<<<1, 32>>>(reinterpret_cast<const half*>(a.data_ptr<at::Half>()),
                   reinterpret_cast<const half*>(b.data_ptr<at::Half>()), d.data_ptr<float>());
}
"""

ext = load_inline("mma_probe", cpp_sources="void run(torch::Tensor a, torch::Tensor b, torch::Tensor d);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-gencode=arch=compute_70,code=sm_70"])


def qp_of(l):
    return (l >> 2) & 3


def row_of(l):  # the documented A row / B column of lane l inside its quad pair
    return (l & 3) + 4 * ((l >> 4) & 1)


dev = "cuda"
# 1. layout: B one-hot in column j, k = 0 (B[k][col] held by thread with row_of == col, element k);
#    A[row][k] = 100 * qp + row + 1 at k = 0, else 0. Then D[row][col] = A[row][0] * B[0][col].
print("== layout")
for col in range(8):
    a = torch.zeros(32, 4, dtype=torch.float16)
    b = torch.zeros(32, 4, dtype=torch.float16)
    for l in range(32):
        a[l, 0] = 100 * qp_of(l) + row_of(l) + 1
        if row_of(l) == col:
            b[l, 0] = 1.0
    d = torch.zeros(32, 8)
    ext.run(a.to(dev), b.to(dev), (dd := d.to(dev)))
    d = dd.cpu()
    hits = []
    for l in range(32):
        for i in range(8):
            v = int(d[l, i])
            if v:
                q, r = divmod(v - 1, 100)
                hits.append(f"l{l}.c{i}=qp{q}r{r}")
    print(f"col {col}: " + " ".join(hits))

# 2. subnormals
print("== subnormal inputs")
g = torch.Generator().manual_seed(1)
worst = 0.0
for trial in range(20):
    a = (torch.randn(32, 4, generator=g) * 2.0 ** -15).to(torch.float16)  # mostly subnormal (< 2^-14)
    b = (torch.randn(32, 4, generator=g) * 3).to(torch.float16)
    d = torch.zeros(32, 8, device=dev)
    ext.run(a.to(dev), b.to(dev), d)
    # reference: per quad pair, A [8 rows x 4], B [4 x 8 cols]
    A = torch.zeros(4, 8, 4, dtype=torch.float64)
    B = torch.zeros(4, 4, 8, dtype=torch.float64)
    for l in range(32):
        A[qp_of(l), row_of(l)] = a[l].double()
        B[qp_of(l), :, row_of(l)] = b[l].double()
    ref = A @ B  # [qp, row, col]
    flat = ref.abs().max().item()
    got = d.cpu().double()
    # match each thread's values against the reference set of its quad pair (layout-free check)
    for l in range(32):
        vals = ref[qp_of(l)].flatten()
        for i in range(8):
            err = (vals - got[l, i]).abs().min().item() / flat
            worst = max(worst, err)
print(f"worst relative error over 20 trials of subnormal A: {worst:.2e} (fraction of A subnormal "
      f"{float((a.float().abs() < 2 ** -14).float().mean()):.2f})")
import sys; sys.stdout.flush(); os._exit(0)
