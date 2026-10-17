/* fp4_cpu.c -- fused FP4 E2M1 + UE8M0 GEMV for the CPU expert tier.
 *
 * Why a C kernel and not torch
 * ----------------------------
 * The bytes of one expert are 18.8 MB. Any scheme that materialises the weights into fp32 or
 * fp16 before the multiply touches far more than that: 118 MB for fp32, plus a second read by
 * the GEMM. On a box whose whole point is to hold 190 GB of experts in DDR4, that extra traffic
 * is the difference between "the RAM tier is free capacity" and "the RAM tier halves
 * throughput". So the decode happens in the multiply, once per stored byte:
 *
 *     y[n] = sum over K groups of  scale[n,g] * sum_{k in g} x[k] * value(code(w[n,k]))
 *
 * The scale goes on the group partial, not on the weight -- the checkpoint's scale byte is a
 * free exponent and 6.0 * 2**14 does not fit in fp16. That is also what the Triton kernels do
 * (`_chunk_dot` returns `p * _ue8m0(scale)`), so the two paths agree by construction.
 *
 * How the decode is done without a table load
 * -------------------------------------------
 * AVX2 `vpermps` is an 8-entry float lookup in one instruction, and the E2M1 magnitude grid has
 * exactly 8 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}: the sign is a separate bit that XORs into
 * the float's sign bit. So per 8 packed bytes:
 *
 *     bytes  = cvtepu8_epi32(loadl(8 bytes))        ; 8 bytes -> 8 int32 lanes
 *     codes  = {bytes & 15, bytes >> 4 & 15}        ; even and odd K elements
 *     mag    = vpermps(MAG8, codes & 7)             ; one instruction for 8 values
 *     sign   = (codes & 8) << 28                    ; 0x80000000 where negative
 *     value  = xor_ps(mag, sign)                    ; negate by flipping one bit
 *
 * and the activation is deinterleaved to match (even K in one register, odd in the other) rather
 * than the weights being interleaved. `tools/test_fp4_gemv_cpu.py` holds this to the torch
 * reference, and `tools/fp4_decode.py` holds the reference to the checkpoint's own layout.
 *
 * Layout, exactly as stored in the HF safetensors:
 *   w [N, K/2] uint8   two E2M1 codes per byte along K, LOW nibble = even K element
 *   s [N, K/32] uint8  UE8M0, value 2**(b-127)
 */

#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

#define FP4_GROUP 32

/* ------------------------------------------------------------------ thread control
 *
 * This exists because of a trap that would otherwise cost 8x silently: PyTorch calls
 * `omp_set_num_threads(1)` during its own initialisation (it runs its intra-op parallelism on a
 * pool of its own, and sets the OpenMP count to 1 to stop the two from fighting). That setting is
 * process-global, so a library that just uses `#pragma omp parallel for` inherits one thread
 * whenever torch has been imported -- which, in an engine whose model, tokenizer and attention
 * are all torch, is always.
 *
 * Measured on a 12-core Ryzen 5900X, one expert forward: 6.0 ms with one thread, 0.75 ms with
 * all of them. Nobody would look for that in a profiler labelled "OpenMP" after writing a
 * parallel loop, so the thread count is set explicitly by the caller instead of being left to
 * whatever the process happened to inherit.
 */
#ifdef _OPENMP
#include <omp.h>
void fp4_cpu_set_threads(int n) { if (n > 0) omp_set_num_threads(n); }
int fp4_cpu_max_threads(void) { return omp_get_max_threads(); }
int fp4_cpu_thread_limit(void) { return omp_get_thread_limit(); }
#else
void fp4_cpu_set_threads(int n) { (void)n; }
int fp4_cpu_max_threads(void) { return 1; }
int fp4_cpu_thread_limit(void) { return 1; }
#endif

/* ------------------------------------------------------------------ thread pinning
 * The node-major arena (fp4_cpu_bind_rows) only pays if OpenMP thread t runs on a core of the node
 * its rows live on. OMP_PROC_BIND would do that, but it also pins the process's main thread to one
 * core before Python starts, so os.sched_getaffinity sees one CPU. Instead the caller hands over a
 * CPU set per thread (fp4_cpu_set_pinning) and each kernel thread pins itself on its first call. */
#define PIN_MAX_THREADS 256
#define PIN_MAX_CPUS 8
static int pin_cpus[PIN_MAX_THREADS][PIN_MAX_CPUS];
static int pin_n = 0, pin_gen = 0;

void fp4_cpu_set_pinning(const int *cpus, int threads, int per_thread) {
    pin_n = 0;
    if (threads > PIN_MAX_THREADS || per_thread > PIN_MAX_CPUS) return;
    for (int t = 0; t < threads; ++t)
        for (int c = 0; c < PIN_MAX_CPUS; ++c) pin_cpus[t][c] = c < per_thread ? cpus[t * per_thread + c] : -1;
    pin_n = threads;
    ++pin_gen;
}

static void pin_self(int t) {
#if defined(__linux__) && defined(_OPENMP)
    static __thread int pinned_gen = 0, pinned_as = -1;
    if (pin_n == 0 || t >= pin_n || (pinned_gen == pin_gen && pinned_as == t)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < PIN_MAX_CPUS && pin_cpus[t][c] >= 0; ++c) CPU_SET(pin_cpus[t][c], &set);
    sched_setaffinity(0, sizeof(set), &set);
    pinned_gen = pin_gen;
    pinned_as = t;
#else
    (void)t;
#endif
}

/* ------------------------------------------------------------------ NUMA placement
 * On a host whose NUMA nodes each own one memory channel (EPYC in NPS4 with half the slots
 * filled, as on the V100 box), memory first-touched by one thread lands on one channel and a
 * GEMV over it runs at a quarter of the box's bandwidth. Interleaving the arena's pages over all
 * nodes before anything is written spreads every expert over every channel. Returns 0 or errno. */
int fp4_cpu_interleave(void *p, long len, unsigned long nodemask) {
#if defined(__linux__) && defined(SYS_mbind)
    const long page = sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t)p + (uintptr_t)page - 1) & ~((uintptr_t)page - 1);
    const uintptr_t e = ((uintptr_t)p + (uintptr_t)len) & ~((uintptr_t)page - 1);
    if (e <= a) return 0;
    /* MPOL_INTERLEAVE == 3 */
    if (syscall(SYS_mbind, (void *)a, (unsigned long)(e - a), 3, &nodemask, sizeof(nodemask) * 8, 0) != 0)
        return errno;
    return 0;
#else
    (void)p; (void)len; (void)nodemask;
    return ENOSYS;
#endif
}

/* Row-split placement for the fused MoE below: with its OpenMP threads pinned to cores in node order
 * (fp4_cpu_set_pinning; 4 cores per node here) and its static row split, thread t
 * reads gate/up row part t and down rows [t*D/T, ...). Putting row part k of
 * every slot of a [slots, N, row_bytes] tensor on node node0+k (of `parts`) makes every thread read
 * its own node's memory channel; moe_cpu orders the gate/up rows so that part q of the split is
 * quarter q of both w1 and w3.
 * Returns 0 or errno. */
int fp4_cpu_bind_rows(void *p, long slots, long N, long row_bytes, int node0, int parts) {
#if defined(__linux__) && defined(SYS_mbind)
    const long page = sysconf(_SC_PAGESIZE);
    for (long s = 0; s < slots; ++s)
        for (int k = 0; k < parts; ++k) {
            const uintptr_t base = (uintptr_t)p + (uintptr_t)(s * N * row_bytes);
            uintptr_t a = base + (uintptr_t)(k * N / parts * row_bytes);
            uintptr_t e = base + (uintptr_t)((k + 1) * N / parts * row_bytes);
            a = (a + (uintptr_t)page - 1) & ~((uintptr_t)page - 1);
            e = (e + (uintptr_t)page - 1) & ~((uintptr_t)page - 1);
            if (e <= a) continue;
            unsigned long mask = 1UL << (node0 + k);
            /* MPOL_PREFERRED == 1: the node's pages, falling back elsewhere rather than failing */
            if (syscall(SYS_mbind, (void *)a, (unsigned long)(e - a), 1, &mask, sizeof(mask) * 8, 0) != 0)
                return errno;
        }
    return 0;
#else
    (void)p; (void)slots; (void)N; (void)row_bytes; (void)node0; (void)parts;
    return ENOSYS;
#endif
}

/* ------------------------------------------------------------------ scalar reference */
/* Kept in the library on purpose: the tests compare the vector path against it, so a broken
 * intrinsic shows up as a mismatch between two functions in the same file rather than as a
 * slightly-wrong model. */
void fp4_gemv_ref(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    static const float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const long NG = K / FP4_GROUP;
    for (long n = 0; n < N; ++n) {
        const uint8_t *wp = w + n * (K / 2);
        const uint8_t *sp = s + n * NG;
        float acc = 0.0f;
        for (long g = 0; g < NG; ++g) {
            float gsum = 0.0f;
            for (long j = 0; j < FP4_GROUP; ++j) {
                const uint8_t byte = wp[(g * FP4_GROUP + j) >> 1];
                const uint8_t code = (j & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0F);
                const float mag = MAG[code & 7];
                gsum += x[g * FP4_GROUP + j] * ((code & 8) ? -mag : mag);
            }
            /* 2**(b-127) built from the bit pattern: the same uint32 shift as tools/fp4_decode.py
             * ::ue8m0_bits and as the kernel's _ue8m0. b=0 gives 0.0 here, not 2**-127; that is
             * the documented corner, and it is the behaviour the two other paths share. */
            const uint32_t sb = ((uint32_t)sp[g]) << 23;
            float scale;
            memcpy(&scale, &sb, sizeof(scale));
            acc += gsum * scale;
        }
        y[n] = acc;
    }
}

/* ------------------------------------------------------------------ int8 path
 * The fp32 kernel spends its time on decode and per-group horizontal sums, not on DDR4: 13-16 GB/s
 * on a 16-core Zen 2 that streams 54 GB/s. This one quantises x once per call to int8 per 32-group
 * (scale amax/127, the activation side of llama.cpp's Q8_0), permuted so a group's 16 even
 * elements come first and its 16 odd ones second -- the order the low and high nibbles of the
 * group's 16 bytes give. The weights decode to 2*E2M1 as int8 {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12} with
 * one pshufb, maddubs+madd sum the products exactly in int32, and a group costs one fma. The only
 * new rounding is the activation's, ~0.4% per element, averaged over K. */
static const int8_t FP4_I8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void fp4_quant_x(const float *x, long K, int8_t *xq, float *xd) {
    for (long g = 0; g < K / FP4_GROUP; ++g) {
        const float *xg = x + g * FP4_GROUP;
        float amax = 0.0f;
        for (int j = 0; j < FP4_GROUP; ++j) amax = fmaxf(amax, fabsf(xg[j]));
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        xd[g] = d * 0.5f; /* folds the weights' factor of two */
        for (int i = 0; i < 16; ++i) {
            xq[g * FP4_GROUP + i] = (int8_t)lrintf(xg[2 * i] * id);
            xq[g * FP4_GROUP + 16 + i] = (int8_t)lrintf(xg[2 * i + 1] * id);
        }
    }
}

static inline float ue8m0(uint8_t b) {
    const uint32_t sb = ((uint32_t)b) << 23;
    float f;
    memcpy(&f, &sb, sizeof(f));
    return f;
}

void fp4_gemv_q8_ref(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    const long NG = K / FP4_GROUP;
    int8_t xq[K];
    float xd[NG];
    fp4_quant_x(x, K, xq, xd);
    for (long n = 0; n < N; ++n) {
        const uint8_t *wp = w + n * (K / 2);
        float acc = 0.0f;
        for (long g = 0; g < NG; ++g) {
            int32_t isum = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = wp[g * 16 + i];
                isum += FP4_I8[byte & 15] * xq[g * FP4_GROUP + i] + FP4_I8[byte >> 4] * xq[g * FP4_GROUP + 16 + i];
            }
            acc += (float)isum * (ue8m0(s[n * NG + g]) * xd[g]);
        }
        y[n] = acc;
    }
}

/* y[m, n] = sum_k W[n, k] x[m, k] for M activation rows, each quantised as in fp4_gemv_q8. The
 * prefill shape of the RAM tier: an expert's bytes are read once for all of its rows. */
void fp4_gemm_q8_ref(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K, long M) {
    for (long m = 0; m < M; ++m) {
        float *row = (float *)malloc(sizeof(float) * N);
        fp4_gemv_q8_ref(w, s, x + m * K, row, N, K);
        memcpy(y + m * N, row, sizeof(float) * N);
        free(row);
    }
}

/* ------------------------------------------------------------------ AVX2 */
#ifdef __AVX2__

/* Even/odd deinterleave of two 8-lane float registers holding 16 consecutive K elements.
 * shufps takes lanes (0,2) of each 128-bit half; the permute then concatenates the two halves
 * in order, so the result is x[0],x[2],...,x[14] (or x[1],x[3],...,x[15]). */
static inline __m256 deint_even(__m256 a, __m256 b) {
    const __m256i idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)), idx);
}
static inline __m256 deint_odd(__m256 a, __m256 b) {
    const __m256i idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)), idx);
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

void fp4_gemv_q8(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    const long NG = K / FP4_GROUP;
    int8_t xq[K];
    float xd[NG];
    fp4_quant_x(x, K, xq, xd);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)FP4_I8));
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long n = 0; n < N; ++n) {
        const uint8_t *wp = w + n * (K / 2);
        const uint8_t *sp = s + n * NG;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        long g = 0;
        for (; g + 1 < NG; g += 2) {
            const __m128i b0 = _mm_loadu_si128((const __m128i *)(wp + g * 16));
            const __m128i b1 = _mm_loadu_si128((const __m128i *)(wp + g * 16 + 16));
            const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(b0, 4), m15), _mm_and_si128(b0, m15)));
            const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(b1, 4), m15), _mm_and_si128(b1, m15)));
            const __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + g * FP4_GROUP));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + g * FP4_GROUP + FP4_GROUP));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0)), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x1, w1)), ones);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ue8m0(sp[g]) * xd[g]), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(ue8m0(sp[g + 1]) * xd[g + 1]), acc1);
        }
        for (; g < NG; ++g) {
            const __m128i b0 = _mm_loadu_si128((const __m128i *)(wp + g * 16));
            const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(b0, 4), m15), _mm_and_si128(b0, m15)));
            const __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + g * FP4_GROUP));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0)), ones);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ue8m0(sp[g]) * xd[g]), acc0);
        }
        y[n] = hsum256(_mm256_add_ps(acc0, acc1));
    }
}

#define Q8_MB 8 /* activation rows per pass over a weight row: 8 accumulators stay in registers */

void fp4_gemm_q8(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K, long M) {
    const long NG = K / FP4_GROUP;
    int8_t *xq = (int8_t *)aligned_alloc(32, (size_t)((M * K + 31) / 32 * 32));
    float *xd = (float *)malloc(sizeof(float) * (size_t)(M * NG));
    for (long m = 0; m < M; ++m) fp4_quant_x(x + m * K, K, xq + m * K, xd + m * NG);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)FP4_I8));
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long n = 0; n < N; ++n) {
        const uint8_t *wp = w + n * (K / 2);
        const uint8_t *sp = s + n * NG;
        for (long m0 = 0; m0 < M; m0 += Q8_MB) {
            const int mb = (int)(M - m0 < Q8_MB ? M - m0 : Q8_MB);
            __m256 acc[Q8_MB];
            for (int i = 0; i < Q8_MB; ++i) acc[i] = _mm256_setzero_ps();
            for (long g = 0; g < NG; ++g) {
                const __m128i b0 = _mm_loadu_si128((const __m128i *)(wp + g * 16));
                const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(b0, 4), m15), _mm_and_si128(b0, m15)));
                const __m256i aw = _mm256_sign_epi8(w0, w0);
                const float sc = ue8m0(sp[g]);
                for (int i = 0; i < mb; ++i) {
                    const long m = m0 + i;
                    const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + m * K + g * FP4_GROUP));
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w0)), ones);
                    acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sc * xd[m * NG + g]), acc[i]);
                }
            }
            for (int i = 0; i < mb; ++i) y[(m0 + i) * N + n] = hsum256(acc[i]);
        }
    }
    free(xq);
    free(xd);
}

/* ------------------------------------------------------------------ CB3
 * tools/cb3_sm70.py's format: per row an 8-entry codebook of FP4 codes, and per weight a 3-bit
 * index, 2 low bits in the lo plane (4 per byte, element 4b+j at bits 2j of byte b) and the high
 * bit in the hi plane (8 per byte, element 8c+j at bit j). The kernel takes 4 groups (128
 * weights: 32 lo bytes, 16 hi bytes) per step: register j holds bits 2j of all 32 lo bytes, so
 * byte 8g+b of it is element 32g+4b+j, and the activations are quantised in that order
 * (cb3_quant_x). Every 4-byte lane then belongs to one group, the four registers' int16 partial
 * sums add before the one madd, and a group's scale is applied once, to a pair of int32 lanes. */
#define CB3_BLK 128
#ifndef MOE_PARTS
#define MOE_PARTS 4 /* NUMA nodes the arena's rows are split over (fp4_cpu_bind_rows) */
#endif
#define CB3_PF 4096 /* lo-plane prefetch distance in bytes */

static void cb3_quant_x(const float *x, long K, int8_t *xq, float *xd) {
    for (long g = 0; g < K / FP4_GROUP; ++g) {
        const float *xg = x + g * FP4_GROUP;
        float amax = 0.0f;
        for (int j = 0; j < FP4_GROUP; ++j) amax = fmaxf(amax, fabsf(xg[j]));
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        xd[2 * g] = xd[2 * g + 1] = d * 0.5f; /* one per int32 lane pair of the group */
        int8_t *blk = xq + (g / 4) * CB3_BLK + (g % 4) * 8;
        for (int j = 0; j < 4; ++j)
            for (int b = 0; b < 8; ++b) blk[j * 32 + b] = (int8_t)lrintf(xg[4 * b + j] * id);
    }
}

/* One expert matrix plane set. FP4: a = codes. CB3: a = lo, b = hi, cb. `ps` = 0 for the slot-major
 * layout [slots, N, row]; otherwise the node-major one [MOE_PARTS, ps slots, N / MOE_PARTS, row]
 * (one contiguous region per NUMA node, see fp4_cpu_bind_rows). */
struct qmat { const uint8_t *a, *b, *cb, *s; long ps; };

static inline long qrow_index(const struct qmat *m, long e, long N, long n) {
    if (!m->ps) return e * N + n;
    const long np = N / MOE_PARTS;
    return ((n / np) * m->ps + e) * np + n % np;
}

/* One weight row against up to Q8_MB quantised activation rows (pointers into a row-major buffer).
 * The inner loop of fp4_gemm_q8, shared with the fused MoE below. */
static inline void row_q8(const uint8_t *wp, const uint8_t *sp, long NG, const int8_t *const *xq,
                          const float *const *xd, int mb, float *out) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)FP4_I8));
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[Q8_MB];
    for (int i = 0; i < Q8_MB; ++i) acc[i] = _mm256_setzero_ps();
    for (long g = 0; g < NG; ++g) {
        const __m128i b0 = _mm_loadu_si128((const __m128i *)(wp + g * 16));
        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(b0, 4), m15), _mm_and_si128(b0, m15)));
        const __m256i aw = _mm256_sign_epi8(w0, w0);
        const float sc = ue8m0(sp[g]);
        for (int i = 0; i < mb; ++i) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq[i] + g * FP4_GROUP));
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w0)), ones);
            acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sc * xd[i][g]), acc[i]);
        }
    }
    for (int i = 0; i < mb; ++i) out[i] = hsum256(acc[i]);
}

static inline void row_cb3(const uint8_t *lo, const uint8_t *hi, const uint8_t *cb, const uint8_t *sp,
                           long NG, const int8_t *const *xq, const float *const *xd, int mb, float *out) {
    int8_t l8[16] = {0};
    for (int i = 0; i < 8; ++i) l8[i] = FP4_I8[cb[i] & 15];
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)l8));
    const __m256i m3 = _mm256_set1_epi8(3);
    /* byte 8g+b of register j reads hi byte 4g+(b>>1), bit 4(b&1)+j */
    const __m256i hi_idx = _mm256_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
                                            8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const __m256i bit0 = _mm256_set1_epi16(0x1001);
    const __m256i four = _mm256_set1_epi8(4);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[Q8_MB];
    for (int i = 0; i < Q8_MB; ++i) acc[i] = _mm256_setzero_ps();
    for (long g = 0; g < NG; g += 4) {
        /* three planes per row are more streams than the L2 prefetcher follows at full rate */
        _mm_prefetch((const char *)(lo + g * 8 + CB3_PF), _MM_HINT_T0);
        _mm_prefetch((const char *)(hi + g * 4 + CB3_PF / 2), _MM_HINT_T0);
        const __m256i lv = _mm256_loadu_si256((const __m256i *)(lo + g * 8));
        const __m256i hs = _mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(hi + g * 4))), hi_idx);
        __m256i w[4], aw[4];
        for (int j = 0; j < 4; ++j) {
            const __m256i bit = _mm256_slli_epi16(bit0, j);
            const __m256i h4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hs, bit), bit), four);
            const __m256i l2 = _mm256_and_si256(_mm256_srli_epi16(lv, 2 * j), m3);
            w[j] = _mm256_shuffle_epi8(lut, _mm256_or_si256(l2, h4));
            aw[j] = _mm256_sign_epi8(w[j], w[j]);
        }
        int32_t s4;
        memcpy(&s4, sp + g, 4);
        const __m128i s8 = _mm_cvtsi32_si128(s4);
        const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_unpacklo_epi8(s8, s8)), 23));
        for (int i = 0; i < mb; ++i) {
            const int8_t *xb = xq[i] + g * FP4_GROUP;
            __m256i p = _mm256_maddubs_epi16(aw[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)xb), w[0]));
            for (int j = 1; j < 4; ++j)
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(
                    aw[j], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xb + 32 * j)), w[j])));
            acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)),
                                     _mm256_mul_ps(sc, _mm256_loadu_ps(xd[i] + 2 * g)), acc[i]);
        }
    }
    for (int i = 0; i < mb; ++i) out[i] = hsum256(acc[i]);
}

/* Row n of matrix m (expert e, N rows of K) against mb activation rows. */
static inline void qrow(int cb3, const struct qmat *m, long e, long N, long K, long n,
                        const int8_t *const *xq, const float *const *xd, int mb, float *out) {
    const long NG = K / FP4_GROUP, r = qrow_index(m, e, N, n);
    if (cb3)
        row_cb3(m->a + r * (K / 4), m->b + r * (K / 8), m->cb + r * 8, m->s + r * NG, NG, xq, xd, mb, out);
    else
        row_q8(m->a + r * (K / 2), m->s + r * NG, NG, xq, xd, mb, out);
}

/* A whole layer's RAM-tier experts in one call and one OpenMP region.
 *
 * pairs: slot[i], token[i], weight[i] for n_pairs (token, expert) routes, equal slots adjacent (a
 * token routed twice to one expert appears twice; h is linear in the weight). Arena tensors are
 * per slot [I, D] for gate/up and [D, I] for down, in either format. x [T, D] fp32 in, out [T, D]
 * fp32 accumulated (+=). Per expert: gate/up rows over the threads, SwiGLU and the int8 rows of
 * h, then the down rows -- three barriers and no thread start-up per matrix. */
static void moe_cpu(int cb3, const struct qmat *m1, const struct qmat *m3, const struct qmat *m2,
                    const int64_t *slot, const int64_t *token, const float *weight, long n_pairs,
                    const float *x, float *out, long T, long D, long I, float limit) {
    void (*quant)(const float *, long, int8_t *, float *) = cb3 ? cb3_quant_x : fp4_quant_x;
    const long NGD = D / FP4_GROUP, NGI = I / FP4_GROUP;
    long max_m = 1;
    for (long a = 0, b; a < n_pairs; a = b) {
        for (b = a + 1; b < n_pairs && slot[b] == slot[a]; ++b) {}
        if (b - a > max_m) max_m = b - a;
    }
    int8_t *xq = (int8_t *)malloc((size_t)(T * D));
    float *xd = (float *)malloc(sizeof(float) * (size_t)(T * 2 * NGD));
    float *gu = (float *)malloc(sizeof(float) * (size_t)(max_m * 2 * I));
    float *hf = (float *)malloc(sizeof(float) * (size_t)(max_m * I));
    int8_t *hq = (int8_t *)malloc((size_t)(max_m * I));
    float *hd = (float *)malloc(sizeof(float) * (size_t)(max_m * 2 * NGI));
    char *used = (char *)calloc((size_t)T, 1);
    for (long i = 0; i < n_pairs; ++i) used[token[i]] = 1;
    for (long t = 0; t < T; ++t)
        if (used[t]) quant(x + t * D, D, xq + t * D, xd + t * 2 * NGD);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        pin_self(omp_get_thread_num());
#endif
        for (long a = 0, b; a < n_pairs; a = b) {
            for (b = a + 1; b < n_pairs && slot[b] == slot[a]; ++b) {}
            const long e = slot[a], m = b - a;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long r = 0; r < 2 * I; ++r) {
                /* part q of the static split takes row quarter q of w1 and of w3, the rows
                 * fp4_cpu_bind_rows puts on node q */
                const long per = 2 * I / MOE_PARTS, q = r / per, o = r % per;
                const int up = o >= per / 2;
                const long n = q * (per / 2) + (up ? o - per / 2 : o);
                for (long m0 = 0; m0 < m; m0 += Q8_MB) {
                    const int mb = (int)(m - m0 < Q8_MB ? m - m0 : Q8_MB);
                    const int8_t *xr[Q8_MB];
                    const float *dr[Q8_MB];
                    float res[Q8_MB];
                    for (int i = 0; i < mb; ++i) {
                        xr[i] = xq + token[a + m0 + i] * D;
                        dr[i] = xd + token[a + m0 + i] * 2 * NGD;
                    }
                    qrow(cb3, up ? m3 : m1, e, I, D, n, xr, dr, mb, res);
                    for (int i = 0; i < mb; ++i) gu[(m0 + i) * 2 * I + up * I + n] = res[i];
                }
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long i = 0; i < m; ++i) {
                const float *g = gu + i * 2 * I, *u = g + I;
                float *h = hf + i * I;
                for (long k = 0; k < I; ++k) {
                    float gg = g[k], uu = u[k];
                    if (limit > 0.0f) {
                        if (gg > limit) gg = limit;
                        if (uu > limit) uu = limit;
                        if (uu < -limit) uu = -limit;
                    }
                    h[k] = gg / (1.0f + expf(-gg)) * uu * weight[a + i];
                }
                quant(h, I, hq + i * I, hd + i * 2 * NGI);
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long n = 0; n < D; ++n) {
                for (long m0 = 0; m0 < m; m0 += Q8_MB) {
                    const int mb = (int)(m - m0 < Q8_MB ? m - m0 : Q8_MB);
                    const int8_t *xr[Q8_MB];
                    const float *dr[Q8_MB];
                    float res[Q8_MB];
                    for (int i = 0; i < mb; ++i) {
                        xr[i] = hq + (m0 + i) * I;
                        dr[i] = hd + (m0 + i) * 2 * NGI;
                    }
                    qrow(cb3, m2, e, D, I, n, xr, dr, mb, res);
                    for (int i = 0; i < mb; ++i) out[token[a + m0 + i] * D + n] += res[i];
                }
            }
        }
    }
    free(xq); free(xd); free(gu); free(hf); free(hq); free(hd); free(used);
}

/* The fused MoE over an FP4 arena: mats = w1, s1, w3, s3, w2, s2; `part_slots` as struct qmat's `ps`. */
void fp4_moe_cpu_q8(const uint8_t *const *mats, long part_slots, const int64_t *slot, const int64_t *token,
                          const float *weight, long n_pairs, const float *x, float *out, long T, long D,
                          long I, float limit) {
    const long ps = part_slots;
    const struct qmat m1 = {mats[0], NULL, NULL, mats[1], ps}, m3 = {mats[2], NULL, NULL, mats[3], ps},
                      m2 = {mats[4], NULL, NULL, mats[5], ps};
    moe_cpu(0, &m1, &m3, &m2, slot, token, weight, n_pairs, x, out, T, D, I, limit);
}

/* The same over a CB3 arena: per matrix lo, hi, cb, s as tools/cb3_sm70.py's CB3Arena.fields(). */
void fp4_moe_cpu_cb3(const uint8_t *const *mats, long part_slots, const int64_t *slot, const int64_t *token,
                     const float *weight, long n_pairs, const float *x, float *out, long T, long D,
                     long I, float limit) {
    const long ps = part_slots;
    const struct qmat m1 = {mats[0], mats[1], mats[2], mats[3], ps}, m3 = {mats[4], mats[5], mats[6], mats[7], ps},
                      m2 = {mats[8], mats[9], mats[10], mats[11], ps};
    moe_cpu(1, &m1, &m3, &m2, slot, token, weight, n_pairs, x, out, T, D, I, limit);
}

void fp4_gemv(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    const __m256 mag8 = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256i m7 = _mm256_set1_epi32(7);
    const __m256i m8 = _mm256_set1_epi32(8);
    const __m256i m15 = _mm256_set1_epi32(0x0F);
    const long NG = K / FP4_GROUP;

    /* Rows are independent and a row is one contiguous 2304-5120 byte read, so splitting N over
     * threads splits the bytes with no false sharing and no reduction. This is the whole reason
     * the RAM tier is worth having on a 12-16 core host: one core cannot pull 190 GB of experts
     * out of DDR4 on its own. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long n = 0; n < N; ++n) {
        const uint8_t *wp = w + n * (K / 2);
        const uint8_t *sp = s + n * NG;
        /* Four independent accumulators: the group partial is summed at the end of the group,
         * and independent chains keep the FMA pipeline busy while the next group's weights
         * load. */
        float acc = 0.0f;
        for (long g = 0; g < NG; ++g) {
            const float *xg = x + g * FP4_GROUP;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (long j = 0; j < FP4_GROUP; j += 16) {
                /* 8 packed bytes == 16 K elements: byte i carries K elements 2i (low) and 2i+1. */
                __m256i bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(wp + (g * FP4_GROUP + j) / 2)));
                __m256i lo = _mm256_and_si256(bytes, m15);              /* even K codes */
                __m256i hi = _mm256_and_si256(_mm256_srli_epi32(bytes, 4), m15); /* odd K codes */
                __m256 vlo = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(mag8, _mm256_and_si256(lo, m7)),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(lo, m8), 28)));
                __m256 vhi = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(mag8, _mm256_and_si256(hi, m7)),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(hi, m8), 28)));
                __m256 xa = _mm256_loadu_ps(xg + j);
                __m256 xb = _mm256_loadu_ps(xg + j + 8);
                a0 = _mm256_fmadd_ps(deint_even(xa, xb), vlo, a0);
                a1 = _mm256_fmadd_ps(deint_odd(xa, xb), vhi, a1);
            }
            const uint32_t sb = ((uint32_t)sp[g]) << 23;
            float scale;
            memcpy(&scale, &sb, sizeof(scale));
            acc += hsum256(_mm256_add_ps(a0, a1)) * scale;
        }
        y[n] = acc;
    }
}

#else /* portable build: the tests still run, just slowly */

void fp4_gemv(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    fp4_gemv_ref(w, s, x, y, N, K);
}

void fp4_gemv_q8(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K) {
    fp4_gemv_q8_ref(w, s, x, y, N, K);
}

void fp4_gemm_q8(const uint8_t *w, const uint8_t *s, const float *x, float *y, long N, long K, long M) {
    fp4_gemm_q8_ref(w, s, x, y, N, K, M);
}

#endif /* __AVX2__ */

/* ------------------------------------------------------------------ fused SwiGLU epilogue
 * gate = min(g, limit); up = clamp(u, -limit, limit); h = silu(gate) * up * routing_weight
 * Mirrors engine/model.py::Expert.forward and v41_ref, so the CPU tier produces the same
 * numbers as the GPU tier rather than merely similar ones. */
void fp4_swiglu(const float *gate, const float *up, float *h, long n, float limit, float weight) {
    for (long i = 0; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        if (limit > 0.0f) {
            if (g > limit) g = limit;
            if (u > limit) u = limit;
            if (u < -limit) u = -limit;
        }
        const float silu = g / (1.0f + expf(-g));
        h[i] = silu * u * weight;
    }
}
