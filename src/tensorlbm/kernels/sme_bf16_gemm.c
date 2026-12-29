/*
 * Optional SME BF16 GEMM micro-kernel: row-major C[M,N] = A[M,K] @ X[K,N].
 *
 * A and X contain bf16 bit patterns.  C is FP32.  The fast path uses the
 * unpacked B16B16 outer-product form (BFMOPA with .H source vectors): bf16
 * tensors are already stored as contiguous 16-bit values, so this form avoids
 * a second packing pass for the right-hand panel.  Each instruction updates a
 * 16 x 16 FP32 ZA tile at a 512-bit streaming vector length.  The A panel is
 * packed once; complete N tiles use SME, while the short final column band
 * uses portable scalar accumulation.  M tails are zero-padded and copied back.
 */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
static int omp_get_num_threads(void) { return 1; }
#endif

#if defined(__aarch64__)
#define SME_BF16_AARCH64 1
#else
#define SME_BF16_AARCH64 0
#endif

#define SME_BF16_TILE 16

static float bf16_to_float(uint16_t bits) {
    uint32_t raw = ((uint32_t)bits) << 16;
    float value;
    memcpy(&value, &raw, sizeof(value));
    return value;
}

#if SME_BF16_AARCH64

static void sme_bf16_band(
    const uint16_t *packed_a,
    const uint16_t *X,
    float *C,
    long K,
    long packed_stride,
    long x_stride,
    long c_stride,
    long n0,
    long n1
) {
    const uint16_t *a = packed_a;
    const uint16_t *x = X + n0;
    float *c = C + n0;
    const long rs = packed_stride * (long)sizeof(uint16_t);
    const long xs = x_stride * (long)sizeof(uint16_t);
    const long ns = c_stride * (long)sizeof(float);
    const long tiles = (n1 - n0) / SME_BF16_TILE;
    const uint16_t *a2;
    const uint16_t *x2;
    float *c2;
    long cnt;
    long tcnt;

    if (tiles <= 0) return;

    __asm__ volatile(
        ".arch_extension sme\n"
        "smstart\n"
        "ptrue p0.h, vl16\n"
        "ptrue p1.h, vl16\n"
        "ptrue p2.s\n"
        "mov %[tcnt], %[tiles]\n"
        "1:\n"
        "mov %[a2], %[a]\n"
        "mov %[x2], %[x]\n"
        "mov %[c2], %[c]\n"
        "zero {za0.s}\n"
        "mov %[cnt], %[k]\n"
        "2:\n"
        "ld1h {z0.h}, p1/z, [%[a2]]\n"
        "ld1h {z1.h}, p1/z, [%[x2]]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
        "add %[a2], %[a2], %[rs]\n"
        "add %[x2], %[x2], %[xs]\n"
        "subs %[cnt], %[cnt], #1\n"
        "b.ne 2b\n"
        "mov w12, #0\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #1\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #2\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #3\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #4\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #5\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #6\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #7\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #8\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #9\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #10\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #11\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #12\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #13\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #14\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #15\n"
        "mov z0.s, p2/m, za0h.s[w12, 0]\n"
        "st1w {z0.s}, p2, [%[c2]]\n"
        "add %[x], %[x], #32\n"
        "add %[c], %[c], #64\n"
        "subs %[tcnt], %[tcnt], #1\n"
        "b.ne 1b\n"
        "smstop\n"
        : [a2] "=&r"(a2),
          [x2] "=&r"(x2),
          [c2] "=&r"(c2),
          [cnt] "=&r"(cnt),
          [tcnt] "=&r"(tcnt)
        : [a] "r"(a),
          [x] "r"(x),
          [c] "r"(c),
          [k] "r"(K),
          [xs] "r"(xs),
          [ns] "r"(ns),
          [rs] "r"(rs),
          [tiles] "r"(tiles)
        : "z0", "z1", "p0", "p1", "p2", "w12", "cc", "memory"
    );
}

int sme_bf16_vector_lanes(void) {
    unsigned long lanes = 0;
    __asm__ volatile("cntw %0" : "=r"(lanes));
    return (int)lanes;
}

#else

int sme_bf16_vector_lanes(void) { return 0; }

#endif

int sme_bf16_gemm_info(void) { return SME_BF16_AARCH64 ? 1 : 0; }

int sme_bf16_gemm(
    const uint16_t *A,
    const uint16_t *X,
    float *C,
    int M,
    int K,
    long N,
    int threads
) {
    if (A == NULL || X == NULL || C == NULL || M < 1 || K < 1 || N < 1) return 1;
#if !SME_BF16_AARCH64
    (void)threads;
    return 2;
#else
    if (sme_bf16_vector_lanes() != SME_BF16_TILE) return 3;

    const long Mpad = ((long)M + SME_BF16_TILE - 1) & ~(long)(SME_BF16_TILE - 1);
    const long row_blocks = Mpad / SME_BF16_TILE;
    const long n_tiles = N / SME_BF16_TILE;
    const long n_full = n_tiles * SME_BF16_TILE;
    if ((size_t)K > SIZE_MAX / (size_t)Mpad / sizeof(uint16_t)) return 4;

    uint16_t *packed = NULL;
    if (posix_memalign((void **)&packed, 64, (size_t)K * (size_t)Mpad * sizeof(uint16_t)) != 0) {
        return 4;
    }
    int nt = threads > 0 ? threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
    if (nt > 1024) nt = 1024;

    #pragma omp parallel for schedule(static) num_threads(nt)
    for (long k = 0; k < K; ++k) {
        uint16_t *dst = packed + k * Mpad;
        const uint16_t *src = A + k;
        for (long m = 0; m < Mpad; ++m) {
            dst[m] = m < M ? src[(long)m * K] : 0;
        }
    }

    int alloc_failed = 0;
    if (n_tiles > 0) {
        long n_chunks = (nt + row_blocks - 1) / row_blocks;
        if (n_chunks < 1) n_chunks = 1;
        if (n_chunks > n_tiles) n_chunks = n_tiles;

        #pragma omp parallel for schedule(static) collapse(2) num_threads(nt)
        for (long rb = 0; rb < row_blocks; ++rb) {
            for (long nc = 0; nc < n_chunks; ++nc) {
                const long tile0 = n_tiles * nc / n_chunks;
                const long tile1 = n_tiles * (nc + 1) / n_chunks;
                const long n0 = tile0 * SME_BF16_TILE;
                const long n1 = tile1 * SME_BF16_TILE;
                const long rows = (M - rb * SME_BF16_TILE < SME_BF16_TILE)
                    ? (M - rb * SME_BF16_TILE)
                    : SME_BF16_TILE;
                const uint16_t *ap = packed + rb * SME_BF16_TILE;
                if (rows == SME_BF16_TILE) {
                    sme_bf16_band(ap, X, C + rb * SME_BF16_TILE * N, K, Mpad, N, N, n0, n1);
                } else {
                    const long width = n1 - n0;
                    float *scratch = NULL;
                    if (posix_memalign(
                            (void **)&scratch,
                            64,
                            (size_t)SME_BF16_TILE * (size_t)width * sizeof(float)
                        ) != 0) {
                        #pragma omp atomic write
                        alloc_failed = 1;
                        continue;
                    }
                    sme_bf16_band(ap, X + n0, scratch, K, Mpad, N, width, 0, width);
                    for (long r = 0; r < rows; ++r) {
                        memcpy(
                            C + (rb * SME_BF16_TILE + r) * N + n0,
                            scratch + r * width,
                            (size_t)width * sizeof(float)
                        );
                    }
                    free(scratch);
                }
            }
        }
    }

    if (n_full < N) {
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int m = 0; m < M; ++m) {
            for (long n = n_full; n < N; ++n) {
                float sum = 0.0f;
                const uint16_t *a = A + (long)m * K;
                for (int k = 0; k < K; ++k) {
                    sum += bf16_to_float(a[k]) * bf16_to_float(X[(long)k * N + n]);
                }
                C[(long)m * N + n] = sum;
            }
        }
    }

    free(packed);
    return alloc_failed ? 4 : 0;
#endif
}
